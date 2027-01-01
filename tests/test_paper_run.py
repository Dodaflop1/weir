"""The paper runner on replayed bars (``weir.run``; design 0034, phase 1).

* **The run is the backtest** (D3): random strategies, panel strategies and portfolios, and the golden programs of
  every broker feature (margin, capacity, account rules, entry orders, trade management, costs over time, splits),
  run from a frame. What the run directory says is read back here, not by Weir's reader, and compared bit for bit
  with ``strategy.backtest(data)``: every output column, the trades and the account. ``replay`` then checks the
  journal on both engines.
* **Order ids** (0031, §3.2): a known value from an independent formula; no two sends share an id; every fill carries
  the id of an order sent on the bar before; the hand cases of what keeps its base.
* **The executions** add up to the position, on every feature.
* **The Assembler on the bars' own arrival times**: the journal is the data less exactly the late rows.
* **§3.7**: late, repeated, revised, early, held and overlapping bars.
* **Files**: one run gives the same bytes twice, from a file and from a frame; floats survive; a killed run, a torn
  line and an edited file are each told apart from a difference.
* **Refusals**, the lock, the command line's exit codes, and no socket.
* **Planted bugs**, each caught and then reverted.
"""

import contextlib
import csv
import glob
import importlib
import io
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON = os.path.join(HERE, "..", "python")
sys.path.insert(0, PYTHON)
sys.path.insert(0, HERE)

import weir  # noqa: E402
from test_live_panel import panel_rows, strategy_cases  # noqa: E402
from test_orders import ohlc, random_strategy  # noqa: E402
from test_portfolio_live import live_cases, sections  # noqa: E402
from weir import (Bool, Capacity, Events, Orders, Price, Ratio, Time, Weights, limit, portfolio, signal, strategy,  # noqa: E402
                  units)
from weir.__main__ import main  # noqa: E402
from weir.run import CsvBars, DataError, Locked, ParityError, Refused, Runner, compare, order_id, replay  # noqa: E402
from weir.run import book as book_module  # noqa: E402
from weir.run import journal as journal_module  # noqa: E402
from weir.run import orders as orders_module  # noqa: E402
from weir.run import runner as runner_module  # noqa: E402

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
MIN = 60_000_000
BAR = dict(open=1.0, high=1.0, low=1.0, close=1.0)
T0 = 1_704_067_200_000_000  # 2024-01-01
FEATURES = ("margin", "capacity", "account_rules", "entry_orders", "trade_management", "cost_series", "percent_costs",
            "splits", "sizing", "trade_state", "scaling")


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def cells(path, version=None):
    """A run's file as dicts, read here with the csv module alone."""
    with open(path, encoding="utf-8", newline="") as f:
        if version is not None:
            assert f.readline() == version + "\n", path
        return list(csv.DictReader(f))


def day_files(run_dir, name, version=None):
    return [r for p in sorted(glob.glob(os.path.join(run_dir, name, "*.csv"))) for r in cells(p, version)]


def us(index) -> np.ndarray:
    return pd.DatetimeIndex(index).tz_localize(None).to_numpy().astype("datetime64[us]").astype(np.int64)


def bits(x) -> int:
    return -1 if math.isnan(x) else int(np.float64(x).view(np.uint64))


def utc(df):
    """The frame on UTC times (the generators' panels are naive)."""
    idx = df.index
    if isinstance(idx, pd.MultiIndex):
        t = pd.DatetimeIndex(idx.get_level_values(0))
        t = t if t.tz is not None else t.tz_localize("UTC")
        return df.set_axis(pd.MultiIndex.from_arrays([t, idx.get_level_values(1)], names=["timestamp", "instrument"]))
    return df if idx.tz is not None else df.tz_localize("UTC")


def with_delist(s, df):
    """The panel with the delisting flags its backtest derives: a run can't know an instrument's last bar."""
    if "_delist" in df:
        return df
    secs = panel_rows(s, df)[0] if isinstance(s, weir.Strategy) else sections(df)
    flag = {(t, i): float(row["_delist"]) for t, rows in secs for i, row in rows.items()}
    return df.assign(_delist=[flag[k] for k in df.index])


def random_cases():
    """(name, program, data): random strategies on one instrument."""
    out = [(f"random{seed}", random_strategy(seed), ohlc(T=400, seed=100 + seed, nan_rate=0.01 * (seed % 3)))
           for seed in range(10)]
    return [(name, s, utc(df)) for name, s, df in out]


def panel_cases():
    """Random panel strategies and portfolios, with listings, gaps and delistings."""
    out = [(f"panel{seed}", s, with_delist(s, df)) for seed, s, df in strategy_cases(range(8))]
    out += [(f"portfolio{seed}", s, with_delist(s, df)) for seed, s, df in live_cases(range(10))]
    return [(name, s, utc(df)) for name, s, df in out]


def feature_cases():
    """One or two programs of each broker feature."""
    out = []
    for name in FEATURES:
        g = importlib.import_module(f"{name}_golden_program")
        out.append((name, g.strategy(), g.frame()))
        if hasattr(g, "panel_strategy"):
            s = g.panel_strategy()
            out.append((f"{name} panel", s, with_delist(s, g.panel_frame())))
    g = importlib.import_module("splits_golden_program")
    out.append(("splits portfolio", g.pf, with_delist(g.pf, g.portfolio_frame())))
    return [(name, s, utc(df)) for name, s, df in out]


def unsynced():
    """No waiting for the disk after each write. For the tests over many programs, which read a run's files as this
    process sees them; ``Durable`` checks that every write is synced."""
    return mock.patch.object(journal_module.os, "fsync", lambda fd: None)


@strategy(size=units(10))
def cross(open: Price, high: Price, low: Price, close: Price) -> Orders:
    up = close > weir.rolling_mean(close, 3)
    return Orders(entry=weir.where(up, 1.0, 0.0), exit=close < weir.lag(close, 1), stop=weir.from_entry(-0.02))


def bars(n=200, seed=1):
    df = ohlc(T=n, seed=seed)[["open", "high", "low", "close"]]
    return df


class Runs(unittest.TestCase):
    """A temporary directory and a runner into it."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="weir-run-")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.n = 0

    def dir(self):
        self.n += 1
        return os.path.join(self.tmp, f"run{self.n}")

    def run_it(self, s, data, **kw):
        kw.setdefault("run_dir", self.dir())
        return quiet(lambda: Runner(s, bars=data if isinstance(data, CsvBars) else CsvBars(data), **kw).until_end())

    def events(self, run):
        return [e["event"] for e in run.events]


# --- the run is the backtest -------------------------------------------------------------
class RunIsBacktest(Runs):
    """What every program below must pass."""

    def check(self, name, s, df, engine):
        run = self.run_it(s, df, engine=engine)
        res = quiet(s.backtest, df, engine=engine)
        d = run.run_dir
        # every output column, bit for bit, by (time, instrument)
        b = res.bars
        multi = isinstance(b.index, pd.MultiIndex)
        t = us(b.index.get_level_values(0))
        inst = list(b.index.get_level_values(1)) if multi else [s.name] * len(b)
        got = {(int(r["t"]), r["instrument"]): r for r in day_files(d, "outputs")}
        self.assertEqual(len(got), len(b), name)
        for c in b.columns:
            col = b[c].to_numpy(dtype=float)
            bad = [i for i in range(len(b)) if bits(float(got[(int(t[i]), inst[i])][c])) != bits(col[i])]
            self.assertEqual(bad, [], f"{name} {engine} {c}")
        # the account at every step
        steps = [r for r in day_files(d, "steps") if r["kind"] == "step"]
        self.assertEqual([bits(float(r["equity"])) for r in steps], [bits(x) for x in res.equity.to_numpy()], name)
        self.assertEqual([bits(x) for x in run.equity.to_numpy()], [bits(x) for x in res.equity.to_numpy()], name)
        # the trades: the backtest's table, in any order
        led = run.ledger
        want = res.trades
        self.assertEqual(len(led), len(want), name)
        if len(want):
            keys = ["entry_time", "exit_time", "entry_price", "exit_price", "pnl"] + ["qty"] * ("qty" in want)
            who = list(want["instrument"]) if "instrument" in want else [s.name] * len(want)
            rows = lambda f, w: sorted((i, str(r["reason"]), *(us([r[k]])[0] if "time" in k else bits(r[k]) for k in keys))  # noqa: E731
                                       for i, (_, r) in zip(w, f.iterrows()))
            self.assertEqual(rows(led, led["instrument"]), rows(want, who), name)
        return d, len(want)

    @unsynced()
    def check_all(self, programs, trades):
        traded = 0
        for name, s, df in programs:
            for engine in ENGINES:
                with self.subTest(name=name, engine=engine):
                    d, n = self.check(name, s, df, engine)
                    traded += n
                    other = ENGINES[ENGINES.index(engine) - 1]  # the run checked the journal on its own engine
                    r = quiet(replay, d, s, engine=other)
                    self.assertEqual((r.uncommitted, r.unchecked), ([], None))
        self.assertGreater(traded, trades)


class RandomStrategies(RunIsBacktest):
    def test_on_both_engines(self):
        self.check_all(random_cases(), 200 * len(ENGINES) // 2)


class RandomPanels(RunIsBacktest):
    def test_on_both_engines(self):
        self.check_all(panel_cases(), 400 * len(ENGINES) // 2)


class BrokerFeatures(RunIsBacktest):
    def test_on_both_engines(self):
        self.check_all(feature_cases(), 400 * len(ENGINES) // 2)


class OneRun(RunIsBacktest):
    def test_a_time_input_and_calendar_fields(self):
        @strategy(size=units(1), bar="15min", borrow_pct=5.0)
        def clocked(when: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            day = weir.timeframe("1h", bar="15min")
            return Orders(entry=weir.where(weir.hour(when, "UTC") < 12.0, -1.0, 0.0), exit=close > day.last(close))

        for engine in ENGINES:
            self.assertGreater(self.check("clocked", clocked, bars(300), engine)[1], 5)

    def test_a_portfolio_on_bars_that_name_no_instrument(self):
        @portfolio(capital=1000.0)
        def half(open: Price, close: Price) -> Weights:
            return Weights(weir.where(close > weir.lag(close, 1), 0.5, 0.0))

        df = bars(80)
        run = self.run_it(half, df)
        self.assertEqual([bits(x) for x in run.equity], [bits(x) for x in half.backtest(df).equity])
        self.assertEqual({r["instrument"] for r in day_files(run.run_dir, "outputs")}, {"half"})
        replay(run.run_dir, half)

    def test_a_step_at_a_time(self):
        df = bars(50)
        run = Runner(cross, bars=CsvBars(df), run_dir=self.dir())
        live = cross.live()
        for (t, row) in df.iterrows():
            got = run.step()
            want = live.update(**row.to_dict())
            self.assertEqual((got.t, got.reason), (t, "bar"))
            self.assertEqual((got.step.intents, got.step.expected_fills), (want.intents, want.expected_fills))
        self.assertIsNone(run.step())
        run.close()
        run.close()  # a second close does nothing
        with self.assertRaisesRegex(ValueError, "closed"):
            run.step()
        self.assertEqual(replay(run.run_dir, cross).steps, 50)

    def test_ended_early_is_the_backtest_of_what_ran(self):
        df = bars(150)
        run = Runner(cross, bars=CsvBars(df), run_dir=self.dir())
        for _ in range(110):
            run.step()
        run.close()
        want = cross.backtest(df.iloc[:110])
        self.assertEqual([bits(x) for x in run.equity], [bits(x) for x in want.equity])
        self.assertEqual(replay(run.run_dir, cross).steps, 110)


# --- ids and executions -------------------------------------------------------------------
class OrdersAndFills(Runs):
    @classmethod
    def setUpClass(cls):
        cls.shared = tempfile.mkdtemp(prefix="weir-runs-")
        cls.addClassCleanup(shutil.rmtree, cls.shared, ignore_errors=True)
        # these very runs are checked against the backtest by RandomStrategies, RandomPanels and BrokerFeatures: here
        # only what they wrote is read
        nothing = {"steps": 0, "bars": 0, "trades": 0, "fills": 0}
        with unsynced(), mock.patch.multiple(runner_module.Check, backtest=lambda self: None,
                                             verify=lambda self, day, res: nothing):
            cls.runs = [(name, s, quiet(lambda s=s, df=df, i=i: Runner(s, bars=CsvBars(df), run_dir=os.path.join(
                cls.shared, str(i))).until_end())) for i, (name, s, df) in enumerate(random_cases() + panel_cases()
                                                                                    + feature_cases())]

    def test_the_formula(self):
        """FNV-1a 64 and Crockford's base 32, written again here."""
        def by_hand(text):
            h = 0xCBF29CE484222325
            for b in text.encode():
                h = (h ^ b) * 0x100000001B3 % 2 ** 64
            digits = ""
            for _ in range(13):
                h, r = divmod(h, 32)
                digits = "0123456789abcdefghjkmnpqrstvwxyz"[r] + digits
            return "w" + digits

        for fp, t, inst, why, n in ((0, 0, "", "", 0), (2 ** 64 - 1, T0, "EUR_USD", "stop", 12), (7, T0, "é", "x", 1)):
            self.assertEqual(order_id(fp, t, inst, why, n), by_hand(f"{fp:016x}|{t}|{inst}|{why}") + f".{n}")
        self.assertEqual(order_id(1, 2, "A", "entry", 3), "wdzpje801q810f.3")
        # the parts can't run into each other
        self.assertNotEqual(order_id(1, 1, "1A", "x"), order_id(1, 11, "A", "x"))

    def orders_and_fills(self, run_dir):
        """[(t, instrument, orders, fills)] in time order, an entry per instrument and step."""
        out = {}
        for r in day_files(run_dir, "outputs"):
            out[(int(r["t"]), r["instrument"])] = ([], [])
        for r in day_files(run_dir, "steps"):
            if r["kind"] != "step":
                key = (int(r["t"]), r["instrument"])
                out.setdefault(key, ([], []))[r["kind"] == "fill"].append(r)
        return [(t, i, *v) for (t, i), v in sorted(out.items())]

    def test_every_send_has_its_own_id_and_every_fill_an_order(self):
        """The rule of 0031, §3.2, read from the files alone."""
        reasons, at_once = set(), 0
        for name, s, run in self.runs:
            sent, before = set(), {}
            for t, inst, orders, fills in self.orders_and_fills(run.run_dir):
                ids = [o["id"] for o in orders]
                self.assertFalse(sent & set(ids), name)
                self.assertEqual(len(set(ids)), len(ids), name)
                sent |= set(ids)
                last = before.get(inst, [])
                for f in fills:
                    reasons.add(f["reason"])
                    if f["reason"] in ("close", "flat_time"):
                        self.assertEqual(f["id"], order_id(run.fingerprint, t, inst, f["reason"]), name)
                    elif f["reason"] in ("delist", "liquidation"):
                        continue
                    elif f["id"] not in last:  # a stop, target or account level hit on its entry's own bar
                        # or a leg of 0 units until the bar's add made it larger (0036, phase 5)
                        before_it = [g["reason"] for g in fills[:fills.index(f)]]
                        added = f["reason"] == "target" and "leg" in json.loads(f["more"] or "{}") and "add" in before_it
                        self.assertIn(f["reason"], ("stop", "target", "account"), name)
                        self.assertTrue(added or "entry" in [g["reason"] for g in fills], name)
                        at_once += 1
                before[inst] = ids
        self.assertLessEqual({"entry", "exit", "stop", "target", "reverse", "rest", "close", "flat_time", "account",
                              "liquidation", "rebalance", "delist"}, reasons | {"exit"})
        self.assertGreater(at_once, 0)

    def one_order_per_base(self, name, run_dir):
        """A base id names one order: read from the files alone, every send and fill of it has one instrument, reason
        and side, its N counts that instrument's bars, and it belongs to one trade (an entry: to the time between two
        fills). Returns the bases seen."""
        whose, at, trade, first = {}, {}, {}, {}
        for t, inst, orders, fills in self.orders_and_fills(run_dir):
            i = at[inst] = at.get(inst, -1) + 1
            for k, r in [(i - 1, f) for f in fills] + [(i, o) for o in orders]:
                base, n = r["id"].split(".")
                why = "entry" if r["reason"] == "reverse" else r["reason"]
                if why in ("close", "flat_time", "delist"):
                    k = i
                if why == "account" and r["type"] == "stop":
                    why = "account level"
                elif why == "rest":  # 0021's rest is listed as an exit and filled as a rest
                    why = "exit"
                leg = json.loads(r["more"] or "{}").get("leg", "")  # each target of several is an order (0036, phase 5)
                order = (inst, f"{why}{leg}", trade.get(inst, 0))
                self.assertEqual(whose.setdefault(base, order), order, (name, t, r["id"]))
                self.assertEqual(first.setdefault(base, k - int(n)), k - int(n), (name, t, r["id"]))
                if r["kind"] == "fill" and r["reason"] == "entry":
                    trade[inst] = trade.get(inst, 0) + 1
        return whose

    def test_a_base_names_one_order(self):
        for name, s, run in self.runs:
            if isinstance(s, weir.Strategy):
                self.one_order_per_base(name, run.run_dir)

    def hand(self, go, out, **kw):
        """A strategy of resting entries on hand-written bars: what it lists and fills, and the bases checked."""
        size = kw.pop("sleeves", None)

        @strategy(size=units(1), sleeves=size)
        def hand(open: Price, high: Price, low: Price, close: Price, go: Ratio, at: Price, out: Bool,
                 off: Bool) -> Orders:
            return Orders(entry=go, entry_type=limit(at), exit=out, stop=weir.from_entry(-0.5), cancel=off)
        n = len(go)
        df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "go": go, "at": 99.5, "out": out, "off": 0.0},
                          index=pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC")).assign(**kw)
        if size:
            df = pd.concat([df.assign(instrument=x) for x in "AB"])
        run = self.run_it(hand, df)
        replay(run.run_dir, hand)  # the ids come out the same from the journal
        self.one_order_per_base("hand", run.run_dir)
        return run, self.orders_and_fills(run.run_dir)

    def test_an_exit_and_the_next_trades_exit(self):
        """An exit fills at the open, a resting entry fills inside that same bar, and the exit rule is still true:
        the new trade's exit is another order."""
        run, steps = self.hand([1.0] * 6, [1.0] * 6)
        exits = [o["id"] for _, _, orders, _ in steps for o in orders if o["reason"] == "exit"]
        self.assertGreaterEqual(len(exits), 3)
        self.assertEqual(len({e.split(".")[0] for e in exits}), len(exits))

    def test_an_entry_listed_again_after_a_gap(self):
        run, steps = self.hand([1.0, 0.0, 1.0, 1.0, -1.0, 1.0], [0.0] * 6, at=[90.0, 90.0, 90.0, 90.0, 120.0, 90.0],
                               off=[0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        ids = [[o["id"] for o in orders if o["reason"] == "entry"] for _, _, orders, _ in steps]
        bases = [i[0].split(".")[0] for i in ids if i]
        # listed, not listed, twice in a row, the other side (which fills), and in a trade
        self.assertEqual(bases, [order_id(run.fingerprint, T0 + i * MIN, "hand", "entry").split(".")[0]
                                 for i in (0, 2, 2, 4, 5)])

    def test_two_instruments_share_nothing(self):
        run, steps = self.hand([1.0] * 6, [0.0, 0.0, 1.0] * 2, sleeves=2)
        a, b = ({r["id"] for _, i, o, f in steps if i == inst for r in o + f} for inst in "AB")
        self.assertTrue(a and b)
        self.assertFalse(a & b)

    def test_an_account_flatten_and_the_next_trades_account_level(self):
        """Both have the reason `account`. A flatten decided on a bar and the level of a trade whose entry was decided
        on that same bar would have one anchor, so the level has a kind of its own in the id."""
        o = orders_module.StrategyOrders(1, "A")

        class S:
            values, expected_fills, unfilled, on_close = {"position": 1.0}, [], [], []
            intents = [{"type": "market", "side": -1, "reason": "account"},
                       {"type": "stop", "side": -1, "reason": "account", "price": 1.0, "qty": 1.0}]
        orders, _ = o.step(T0, S, BAR)
        self.assertNotEqual(orders[0]["id"], orders[1]["id"])

    def test_an_exit_after_an_entry_filled_on_its_bar(self):
        """No broker lists an entry and an exit together today; if one did, the new trade's exit is its own order."""
        def bar(position, intents=(), fills=()):
            return type("S", (), dict(values={"position": position}, intents=list(intents), unfilled=[], on_close=[],
                                      expected_fills=list(fills)))
        out = {"type": "market", "side": -1, "reason": "exit"}
        o = orders_module.StrategyOrders(1, "A")
        a = o.step(T0, bar(1.0, [out]), BAR)[0][0]["id"]
        b = o.step(T0 + MIN, bar(1.0, [out], [{"kind": "exit", "price": 1.0}, {"kind": "entry", "price": 1.0,
                                                                              "qty": 1.0}]), BAR)
        self.assertEqual(b[1][0]["id"], a)
        self.assertNotEqual(b[0][0]["id"].split(".")[0], a.split(".")[0])

    def test_the_parts_of_a_key_cannot_be_read_two_ways(self):
        """The first two parts are digits and the last a fixed word, so an instrument may even contain the separator."""
        seen = {}
        for t in (1, 11):
            for inst in ("A", "1|A", "A|entry", "A|stop", "|", "||"):
                for why in ("entry", "stop", "account", "account_level"):
                    seen.setdefault(order_id(5, t, inst, why), []).append((t, inst, why))
        self.assertTrue(all(len(v) == 1 for v in seen.values()), seen)

    def test_what_keeps_its_base(self):
        """A resting entry that moves keeps its base, a new side is a new order; a stop is anchored to its entry's
        decision; N counts the bars."""
        @strategy(size=units(1))
        def rest(open: Price, high: Price, low: Price, close: Price, go: Ratio, at: Price) -> Orders:
            return Orders(entry=go, entry_type=limit(at), stop=weir.from_entry(-0.5))

        n = 7
        df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
                           "go": [1.0, 1.0, -1.0, 1.0, 1.0, 0.0, 0.0], "at": [90.0, 91.0, 120.0, 90.0, 99.5, 90.0, 90.0]},
                          index=pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC"))
        run = self.run_it(rest, df)
        fp = run.fingerprint
        oid = lambda i, why, k: order_id(fp, T0 + i * MIN, "rest", why, k)  # noqa: E731
        got = [([o["id"] for o in o_], [f["id"] for f in f_]) for _, _, o_, f_ in self.orders_and_fills(run.run_dir)]
        self.assertEqual(got, [([oid(0, "entry", 0)], []), ([oid(0, "entry", 1)], []), ([oid(2, "entry", 0)], []),
                               ([oid(3, "entry", 0)], []), ([oid(3, "entry", 1)], []),
                               ([oid(3, "stop", 2)], [oid(3, "entry", 1)]), ([oid(3, "stop", 3)], [])])

    def test_a_bust_portfolio_keeps_selling_under_one_base(self):
        """The liquidation is listed until it fills, for an instrument with no bar too, each time with its own id."""
        @portfolio(capital=100.0, max_gross=5.0, name="bust")
        def bust(open: Price, close: Price) -> Weights:
            return Weights(2.4 * weir.where(close > 0.0, 1.0, 1.0))

        t = [T0 + i * MIN for i in range(6)]
        rows = [(t[i], inst, 100.0 if i < 2 else 40.0) for i in range(6) for inst in ("A", "B")
                if not (inst == "B" and i in (3, 4))]
        df = pd.DataFrame(rows, columns=["t", "instrument", "open"]).assign(close=lambda d: d["open"])
        run = self.run_it(bust, df)
        sells = [r for r in day_files(run.run_dir, "steps") if r["kind"] == "order" and r["reason"] == "liquidation"]
        b = [r["id"] for r in sells if r["instrument"] == "B"]
        self.assertEqual(b, [order_id(run.fingerprint, t[2], "B", "liquidation", k) for k in range(3)])
        fill = [r["id"] for r in day_files(run.run_dir, "steps") if r["kind"] == "fill" and r["reason"] == "liquidation"
                and r["instrument"] == "B"]
        self.assertEqual(fill, b[-1:])
        replay(run.run_dir, bust)

    def test_the_executions_add_up_to_the_position(self):
        """``fills.csv``: signed quantities, and the splits between, give the model's position after every bar."""
        for name, s, run in self.runs:
            fills = cells(os.path.join(run.run_dir, "fills.csv"), "# weir-fills 1")
            self.assertEqual(len({f["exec_id"] for f in fills}), len(fills), name)
            by = {}
            for f in fills:
                self.assertEqual((f["kind"], f["book"]), ("fill", "paper"))
                self.assertNotIn("e", f["qty"].lower())
                q = float(f["qty"]) * (1 if f["side"] == "buy" else -1)
                by.setdefault((us([f["time"].rstrip("Z")])[0], f["instrument"]), []).append(q)
            split = {(int(r["t"]), r["instrument"]): float(r.get("_split", 1.0))
                     for r in day_files(run.run_dir, "bars", "# weir-bars 1")}
            col = "units" if not isinstance(s, weir.Strategy) else "position"
            held, exact = {}, isinstance(s, weir.Strategy)
            for r in day_files(run.run_dir, "outputs"):
                key = (int(r["t"]), r["instrument"])
                q = held.get(key[1], 0.0)
                q = q * split[key]
                for x in by.pop(key, []):
                    q += x
                want = float(r[col])
                if exact:
                    self.assertEqual(q, want, (name, key))
                elif split[key] == 1.0:  # a portfolio's split pays cash in lieu of a part of a lot
                    self.assertAlmostEqual(q, want, delta=1e-9 * max(1.0, abs(want)), msg=str((name, key)))
                held[key[1]] = want
            self.assertEqual(by, {}, name)


# --- the Assembler on the bars' arrival times ----------------------------------------------
def arriving(df, seed, late_p, bar_us):
    """The panel with an ``arrived`` column: each bar up to 0.3 of a bar after its end, some held back for longer."""
    rng = np.random.default_rng(seed)
    lag = (0.3 * bar_us * rng.random(len(df))).astype(np.int64)
    held = rng.random(len(df)) < late_p
    lag = lag + np.where(held, ((0.5 + 2.5 * rng.random(len(df))) * bar_us).astype(np.int64), 0)
    return df.assign(arrived=us(df.index.get_level_values(0)) + bar_us + lag)


def spacing(df) -> int:
    return int(np.diff(np.unique(us(df.index.get_level_values(0)))).min()) if df.index.levshape[0] > 1 else MIN


class Arrivals(Runs):
    def corpus(self):
        out = [(s, utc(df)) for _, s, df in strategy_cases(range(6))]
        return out + [(s, utc(df)) for _, s, df in live_cases(range(6))]

    def test_the_journal_is_the_data_less_the_late_bars(self):
        late_seen = 0
        for k, (s, df) in enumerate(self.corpus()):
            step = spacing(df)
            data = arriving(df, k, 0.08, step)
            for engine in ENGINES:
                run = self.run_it(s, data, bar=f"{step}us", deadline=f"{step * 4 // 5}us", engine=engine)
                journal = {(int(r["t"]), r["instrument"]): r for r in day_files(run.run_dir, "bars", "# weir-bars 1")}
                closes = cells(os.path.join(run.run_dir, "closes.csv"))
                late = {(int(r["t"]), r["instrument"]) for r in closes if r["kind"] == "late"}
                self.assertEqual(len(late), sum(r["kind"] == "late" for r in closes))
                full = dict(zip(zip(us(df.index.get_level_values(0)).tolist(), df.index.get_level_values(1)),
                                df[[c for c in df.columns if c in run.inputs]].to_dict("records")))
                self.assertEqual(set(journal), set(full) - late)
                self.assertFalse(late - set(full))
                for key, row in journal.items():
                    for c, x in full[key].items():
                        self.assertEqual(bits(float(row[c])), bits(float(x)))
                self.assertLessEqual({r["reason"] for r in closes if r["kind"] == "close"},
                                     {"complete", "watermark", "deadline", "flush"})
                late_seen += len(late)
                self.assertEqual(replay(run.run_dir, s, engine=ENGINES[0]).bars, len(journal))
        self.assertGreater(late_seen, 20)

    def test_on_time_arrivals_change_nothing(self):
        for k, (s, df) in enumerate(self.corpus()):
            step = spacing(df)
            a = self.run_it(s, arriving(df, k, 0.0, step), bar=f"{step}us")
            b = self.run_it(s, df, bar=f"{step}us")
            for name in ("bars", "steps", "outputs"):
                self.assertEqual(day_files(a.run_dir, name, None if name != "bars" else "# weir-bars 1"),
                                 day_files(b.run_dir, name, None if name != "bars" else "# weir-bars 1"))

    def test_a_deadline_closes_at_the_deadline(self):
        s = strategy(size=units(1), sleeves=2, name="two")(cross.fn)
        row = dict(open=1.0, high=1.0, low=1.0, close=1.0)
        df = pd.DataFrame([dict(t=T0, instrument="A", arrived=T0 + MIN, **row),
                           dict(t=T0, instrument="B", arrived=T0 + MIN + 6_000_000, **row),
                           dict(t=T0 + MIN, instrument="A", arrived=T0 + 2 * MIN, **row),
                           dict(t=T0 + MIN, instrument="B", arrived=T0 + 2 * MIN + 4_999_999, **row)])
        with self.assertWarnsRegex(weir.WeirWarning, "W0903"):
            run = Runner(s, bars=CsvBars(df), run_dir=self.dir(), bar="1min", deadline="5s").until_end()
        got = [(int(r["t"]) - T0, r["kind"], r["reason"], int(r["at"]) - T0, r["missing"])
               for r in cells(os.path.join(run.run_dir, "closes.csv"))]
        self.assertEqual(got, [(0, "close", "deadline", MIN + 5_000_000, '["B"]'), (0, "late", "", MIN + 6_000_000, ""),
                               (MIN, "close", "complete", 2 * MIN + 4_999_999, "")])


# --- §3.7: bars that come wrong ------------------------------------------------------------
class WrongBars(Runs):
    def frame(self, rows):
        """Rows of (start in minutes, arrival in seconds after that bar's end, close)."""
        return pd.DataFrame([dict(t=T0 + int(m * MIN), arrived=T0 + int(m * MIN) + MIN + int(late * 1e6), open=c, high=c,
                                  low=c, close=c) for m, late, c in rows])

    def journal(self, run):
        return [((int(r["t"]) - T0) / MIN, float(r["close"])) for r in day_files(run.run_dir, "bars", "# weir-bars 1")]

    def test_late_repeated_and_revised(self):
        rows = [(0, 0, 10.0), (1, 70, 11.0), (2, 0, 12.0), (2, 1, 12.0), (3, 0, 13.0), (3, 2, 13.5), (4, 0, 14.0)]
        with self.assertWarnsRegex(weir.WeirWarning, "W0903"):
            run = Runner(cross, bars=CsvBars(self.frame(rows)), run_dir=self.dir(), bar="1min").until_end()
        self.assertEqual(self.journal(run), [(0, 10.0), (2, 12.0), (3, 13.0), (4, 14.0)])
        self.assertEqual(self.events(run), ["start", "repeated", "revised", "stop"])
        self.assertEqual(cells(os.path.join(run.run_dir, "days.csv"))[0]["late"], "1")
        replay(run.run_dir, cross)

    def test_a_bar_a_little_early_waits_for_its_end(self):
        run = self.run_it(cross, self.frame([(0, 0, 10.0), (1, -1.5, 11.0), (2, 0, 12.0), (3, -0.3, 13.0)]), bar="1min")
        self.assertEqual(self.journal(run), [(0, 10.0), (1, 11.0), (2, 12.0), (3, 13.0)])
        self.assertEqual(self.events(run), ["start", "stop"])
        # held until its end: a stop at the data's end is at the last bar's end
        self.assertEqual(int(run.events[-1]["at"]), T0 + 4 * MIN)

    def test_a_bar_from_before_its_end_is_refused(self):
        run = Runner(cross, bars=CsvBars(self.frame([(0, 0, 10.0), (1, -10, 11.0), (2, 0, 12.0)])), run_dir=self.dir(),
                     bar="1min")
        with self.assertRaisesRegex(DataError, "before its end"):
            run.until_end()
        self.assertEqual(self.journal(run), [(0, 10.0)])
        self.assertEqual(self.events(run), ["start", "early", "stop"])
        self.assertEqual(replay(run.run_dir, cross).bars, 1)

    def test_overlapping_bars_are_refused(self):
        df = self.frame([(0, 0, 10.0), (0.5, 0, 11.0)])
        with self.assertRaisesRegex(DataError, "closer than"):
            self.run_it(cross, df, bar="1min")
        self.run_it(cross, df)  # nothing said how long a bar is
        days = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0},
                            index=pd.date_range("2024-03-08", periods=5, freq="1D", tz="America/New_York"))
        self.assertEqual(len(self.run_it(cross, days, bar="1D").equity), 5)  # one of these days has 23 hours

    def test_a_missing_bar_stays_missing(self):
        df = bars(60).drop(bars(60).index[[20, 21, 40]])
        run = self.run_it(cross, df, bar="15min")
        self.assertEqual(len(self.journal(run)), 57)
        self.assertEqual([bits(x) for x in run.equity], [bits(x) for x in cross.backtest(df).equity])

    def test_a_bar_the_model_refuses(self):
        """It is in the journal, written before the model saw it; the run stops, and readers leave it out."""
        cent = Price(tick=0.01)

        def rules(open, high, low, close):
            return Orders(entry=weir.where(close > open, 1.0, 0.0), exit=close < open)
        rules.__annotations__ = {**dict.fromkeys(("open", "high", "low", "close"), cent), "return": Orders}
        ticked = weir.Strategy(rules, "ticked", size=units(1))
        df = pd.DataFrame({c: [1.0, 1.01, 1.02, 1.005, 1.03] for c in ("open", "high", "low", "close")},
                          index=pd.date_range("2024-01-01", periods=5, freq="1min", tz="UTC"))
        run = Runner(ticked, bars=CsvBars(df), run_dir=self.dir())
        with self.assertRaisesRegex(DataError, "refused the bar at 2024-01-01T00:03"):
            run.until_end()
        self.assertEqual(len(self.journal(run)), 4)
        self.assertEqual(self.events(run), ["start", "refused", "stop"])
        r = replay(run.run_dir, ticked)
        self.assertEqual((r.bars, [t for t, _ in r.refused]), (3, ["2024-01-01T00:03:00.000000Z"]))
        self.assertIn("left out: the bar at 2024-01-01T00:03:00.000000Z, which the run recorded as refused", str(r))
        # the record can't be changed, nor another bar named
        path = os.path.join(run.run_dir, "events.csv")
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read()
        for edit in (text.replace(",refused,", ",odd,"),
                     text.replace(f",refused,{T0 + 3 * MIN}", f",refused,{T0 + 9 * MIN}")):
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(edit)
            with self.assertRaisesRegex(DataError, "events.csv was changed"):
                replay(run.run_dir, ticked)

    def test_a_bar_of_a_delisted_instrument(self):
        s = strategy(size=units(1), sleeves=2, name="gone")(cross.fn)
        df = pd.DataFrame([dict(t=T0 + i * MIN, instrument=x, open=1.0, high=1.0, low=1.0, close=1.0,
                                _delist=float(x == "B" and i == 1)) for i in range(4) for x in "AB"])
        run = Runner(s, bars=CsvBars(df), run_dir=self.dir())
        with self.assertRaisesRegex(DataError, "after its last one"):
            run.until_end()
        replay(run.run_dir, s)


# --- the source ----------------------------------------------------------------------------
class Source(Runs):
    def test_a_file_gives_the_same_bytes_as_a_frame(self):
        """And one run gives the same directory twice: nothing in it depends on when it ran."""
        df = bars(120)
        path = os.path.join(self.tmp, "bars.csv")
        df.to_csv(path, index_label="t")
        dirs = [self.run_it(cross, x, bar="15min").run_dir for x in (df, df, path)]
        names = [sorted(os.path.relpath(p, d) for p in glob.glob(os.path.join(d, "**"), recursive=True)
                        if os.path.isfile(p)) for d in dirs]
        self.assertEqual(names[0], names[1])
        self.assertEqual(names[0], names[2])
        self.assertIn(os.path.join("steps", "2024-01-01.csv"), names[0])
        for n in names[0]:
            data = []
            for d in dirs:
                with open(os.path.join(d, n), "rb") as f:
                    data.append(f.read())
            if n == "run.toml":  # it names the file, and nothing else is different
                self.assertIn(b'path = "../bars.csv"\n', data[2])
                data[2] = data[2].replace(b'path = "../bars.csv"\n', b"")
            self.assertEqual(data[0], data[1], n)
            self.assertEqual(data[0], data[2], n)
            self.assertNotIn(b"\r", data[0], n)

    def test_numbers_are_read_exactly(self):
        """Shortest decimals that pandas' default parser gets wrong in the last bit."""
        rng = np.random.default_rng(0)
        x = 0.1 + rng.random(3000)
        df = pd.DataFrame({c: x for c in ("open", "high", "low", "close")},
                          index=pd.date_range("2024-01-01", periods=len(x), freq="1min", tz="UTC"))
        path = os.path.join(self.tmp, "x.csv")
        df.to_csv(path, index_label="time")
        source = CsvBars(path)
        self.assertEqual([bits(v) for v in source.columns([("open", False)])["open"]], [bits(v) for v in x])
        run = self.run_it(cross, path)
        self.assertEqual([bits(float(r["open"])) for r in day_files(run.run_dir, "bars", "# weir-bars 1")],
                         [bits(v) for v in x])

    def test_times(self):
        want = [T0, T0 + MIN]
        for col in (["2024-01-01", "2024-01-01 00:01"], ["2024-01-01T00:00:00Z", "2024-01-01T00:01:00Z"],
                    ["2023-12-31T19:00:00-05:00", "2024-01-01T01:01:00+01:00"], want):
            self.assertEqual(CsvBars(pd.DataFrame({"time": col, "x": 1.0})).t.tolist(), want)
        path = os.path.join(self.tmp, "t.csv")
        with open(path, "w") as f:
            f.write(f"when,x\n{T0},1\n{T0 + MIN},2\n")
        self.assertEqual(CsvBars(path, time="when").t.tolist(), want)
        with self.assertRaisesRegex(DataError, "no time column"):
            CsvBars(path)
        with self.assertRaisesRegex(DataError, "times can't be read"):
            CsvBars(pd.DataFrame({"time": ["soon"]}))

    def test_an_instrument_called_na_is_an_instrument(self):
        path = os.path.join(self.tmp, "na.csv")
        with open(path, "w") as f:
            f.write("t,instrument,x\n2024-01-01,NA,1\n2024-01-01,nan,NA\n")
        s = CsvBars(path)
        self.assertEqual(s.instruments, ["NA", "nan"])
        self.assertTrue(math.isnan(s.columns([("x", False)])["x"][1]))

    def test_what_it_refuses(self):
        df = bars(5)
        for bad, why in ((df.drop(columns="low"), "no column `low`"),
                         (df.assign(low="cheap"), "isn't a number"),
                         (pd.concat([df, df.iloc[:1]]), "repeats the bar"),
                         (df.assign(instrument=[1, 2, 3, 4, 5]), "must be a name"),
                         (df.iloc[:0].assign(instrument=[]), "no bars")):
            d = self.dir()
            with self.assertRaisesRegex(DataError, why):
                Runner(cross, bars=CsvBars(bad), run_dir=d)
            self.assertFalse(os.path.exists(d), "a run refused at the start leaves nothing")
        with self.assertRaises(TypeError):
            CsvBars([1, 2])

    def test_one_instrument_of_several(self):
        a, b = bars(40, 1), bars(40, 2)
        both = pd.concat([a.assign(instrument="A"), b.assign(instrument="B")])
        with self.assertRaisesRegex(Refused, "sleeves=2"):
            self.run_it(cross, both)
        run = self.run_it(cross, both, universe=["B"])
        self.assertEqual([bits(x) for x in run.equity], [bits(x) for x in cross.backtest(b).equity])
        self.assertEqual({r["instrument"] for r in day_files(run.run_dir, "outputs")}, {"B"})
        replay(run.run_dir, cross)
        with self.assertRaisesRegex(DataError, "no instrument 'C'"):
            self.run_it(cross, both, universe=["C"])


# --- refusals --------------------------------------------------------------------------------
class Refusals(Runs):
    def refused(self, s, why, df=None, **kw):
        d = self.dir()
        with self.assertRaisesRegex(Refused, why):
            Runner(s, bars=CsvBars(bars(5) if df is None else df), run_dir=d, **kw)
        self.assertFalse(os.path.exists(d))

    def test_programs(self):
        @signal
        def plain(close: Price) -> Ratio:
            return close / weir.lag(close, 1)

        @strategy(size=units(1))
        def news(t: Time, open: Price, high: Price, low: Price, close: Price,
                 ev: Events(x=Ratio, bar="15min")) -> Orders:
            return Orders(entry=weir.where(ev.x > 0.0, 1.0, 0.0))

        self.refused(plain, "is a signal")
        self.refused(news, "reads events")
        self.refused(strategy(size=units(1), capacity=Capacity(0.1, open_from="fill_bar"), name="late")(volume_rules),
                     "fill_bar", bars(5).assign(volume=1.0))
        for kw in ({"fills": "close"}, {"absent": "last_close"}):
            @portfolio(**kw)
            def pf(open: Price, close: Price) -> Weights:
                return Weights(weir.where(close > 0.0, 0.5, 0.0))
            self.refused(pf, "live")
        with self.assertRaises(TypeError):
            Runner(lambda: 0, bars=CsvBars(bars(5)), run_dir=self.dir())

    def test_futures(self):
        import futures_golden_program as g
        self.refused(g.legs(), "futures chain")

    def test_a_bar_length_the_program_disagrees_with(self):
        @strategy(size=units(1), bar="15min", borrow_pct=1.0)
        def lent(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=weir.where(close > open, 1.0, 0.0))
        self.refused(lent, "declares bars of 15min", bar="1min")
        self.assertEqual(self.run_it(lent, bars(5)).bar_us, 15 * MIN)  # and says it when the run doesn't

    def test_directories(self):
        run = self.run_it(cross, bars(5))
        before = day_files(run.run_dir, "steps")
        with self.assertRaisesRegex(Refused, "ran another program"):
            Runner(strategy(size=units(11), name="cross")(cross.fn), bars=CsvBars(bars(5)), run_dir=run.run_dir)
        self.assertEqual(day_files(run.run_dir, "steps"), before)
        other = self.dir()
        os.makedirs(other)
        with open(os.path.join(other, "thesis.txt"), "w") as f:
            f.write("x")
        with self.assertRaisesRegex(Refused, "thesis.txt"):
            Runner(cross, bars=CsvBars(bars(5)), run_dir=other)
        self.assertEqual(os.listdir(other), ["thesis.txt"])
        with self.assertRaisesRegex(Refused, "not a run directory"):
            replay(other, cross)
        with open(os.path.join(run.run_dir, ".gitignore")) as f:
            self.assertEqual(f.read(), "*\n")

    def test_the_lock(self):
        run = Runner(cross, bars=CsvBars(bars(5)), run_dir=self.dir())
        run.step()
        with self.assertRaises(Locked):
            Runner(cross, bars=CsvBars(bars(5)), run_dir=run.run_dir)
        with self.assertRaises(Locked):
            replay(run.run_dir, cross)
        run.close()
        replay(run.run_dir, cross)

    def test_another_program(self):
        run = self.run_it(cross, bars(5))
        other = strategy(size=units(11), name="cross")(cross.fn)
        with self.assertRaisesRegex(Refused, "another program"):
            replay(run.run_dir, other)
        with self.assertRaisesRegex(ValueError, "pass the strategy"):
            replay(run.run_dir)

    def test_other_brokers_and_options(self):
        with self.assertRaisesRegex(TypeError, "only broker"):
            Runner(cross, bars=CsvBars(bars(5)), run_dir=self.dir(), broker=object())
        with self.assertRaisesRegex(TypeError, "deadline"):
            Runner(cross, bars=CsvBars(bars(5)), run_dir=self.dir(), deadline="1s")


def volume_rules(open: Price, high: Price, low: Price, close: Price, volume: weir.Volume) -> Orders:
    return Orders(entry=weir.where(close > open, 1.0, 0.0))


class Durable(Runs):
    def test_every_write_is_on_disk_before_the_next_step_of_the_loop(self):
        """§3.1: the bars before the model runs, and the step's rows before the next bar."""
        real, pending = journal_module.os.fsync, {}

        class Watched:
            def __init__(self, f):
                self.f = f

            def write(self, text):
                pending[self.f.fileno()] = self.f.name
                return self.f.write(text)

            def __getattr__(self, name):
                return getattr(self.f, name)

        def fsync(fd):
            pending.pop(fd, None)
            return real(fd)
        put, update, seen = journal_module._File._put, Runner._update, []

        def watched_put(file, text):
            if not isinstance(file.f, Watched):
                file.f = Watched(file.f)
            return put(file, text)

        def watched_update(run, t, rows):
            seen.append(dict(pending))
            return update(run, t, rows)
        with mock.patch.object(journal_module.os, "fsync", fsync), mock.patch.object(Runner, "_update", watched_update), \
                mock.patch.object(journal_module._File, "_put", watched_put):
            self.run_it(cross, bars(120))
        self.assertEqual((len(seen), [x for x in seen if x], pending), (120, [], {}))


# --- the files after a crash, a tear or an edit ----------------------------------------------
class Files(Runs):
    def killed(self, steps):
        """A run abandoned after ``steps`` steps, as a kill leaves it: nothing committed since the last day."""
        run = Runner(cross, bars=CsvBars(bars(200)), run_dir=self.dir())
        for _ in range(steps):
            run.step()
        run._abandon()
        return run

    def test_a_killed_run_replays_up_to_its_last_bar(self):
        for steps in (1, 2, 50, 96, 97, 130):  # 96 bars a day
            run = self.killed(steps)
            r = replay(run.run_dir, cross)
            self.assertEqual((r.steps, r.uncommitted), (steps, ["2024-01-01" if steps <= 96 else "2024-01-02"]))
            self.assertIsNone(r.unchecked)  # its last bar was written whole

    def test_half_a_step_and_half_a_line(self):
        run = self.killed(130)
        for name, cut in (("steps", 9), ("outputs", 40)):
            path = os.path.join(run.run_dir, name, "2024-01-02.csv")
            with open(path, "rb+") as f:
                f.truncate(os.path.getsize(path) - cut)
        self.assertEqual(replay(run.run_dir, cross).steps, 129)
        os.remove(os.path.join(run.run_dir, "steps", "2024-01-02.csv"))
        with self.assertRaisesRegex(DataError, "missing"):
            replay(run.run_dir, cross)

    def edit(self, path, old, new, count=1):
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read()
        self.assertIn(old, text)
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text.replace(old, new, count))

    def test_an_edited_day_is_not_a_difference(self):
        run = self.run_it(cross, bars(120))
        path = os.path.join(run.run_dir, "bars", "2024-01-01.csv")
        self.edit(path, "\n1704067200000000,cross,", "\n1704067200000001,cross,")
        with self.assertRaisesRegex(DataError, "changed after its day was finished"):
            replay(run.run_dir, cross)

    def test_a_difference_is_named(self):
        run = self.killed(60)
        path = os.path.join(run.run_dir, "outputs", "2024-01-01.csv")
        with open(path, encoding="utf-8") as f:
            line = f.read().splitlines()[30]
        cash = line.split(",")[4]
        self.edit(path, line, line.replace(cash, repr(math.nextafter(float(cash), math.inf)), 1))
        with self.assertRaisesRegex(ParityError, r"outputs of 2024-01-01 at 2024-01-01T07:15:00.000000Z, cross: `cash` is"):
            replay(run.run_dir, cross)

    def test_trades_and_fills_are_checked_too(self):
        for name in ("trades.csv", "fills.csv"):
            run = self.run_it(cross, bars(120))
            path = os.path.join(run.run_dir, name)
            with open(path, encoding="utf-8") as f:
                last = f.read().splitlines()[-1]
            self.edit(path, last + "\n", "")
            with self.assertRaisesRegex(ParityError, name.split(".")[0]):
                replay(run.run_dir, cross)
            run = self.run_it(cross, bars(120))
            with open(os.path.join(run.run_dir, name), "a", encoding="utf-8", newline="") as f:
                f.write(last.replace("2024-01-02", "2024-01-09") + "\n")
            with self.assertRaisesRegex(ParityError, "after the run's last bar"):
                replay(run.run_dir, cross)

    def test_the_manifest(self):
        import tomllib
        run = self.run_it(cross, bars(5), bar="15min")
        path = os.path.join(run.run_dir, "run.toml")
        with open(path, "rb") as f:
            m = tomllib.load(f)
        self.assertEqual(m["program"], {"name": "cross", "kind": "strategy", "fingerprint": f"{run.fingerprint:016x}"})
        self.assertEqual((m["run"]["bar_us"], m["run"]["engine"], m["broker"]["name"]), (15 * MIN, weir.engine(), "paper"))
        self.edit(path, "format = 2", "format = 3")
        with self.assertRaisesRegex(Refused, "format 3"):
            replay(run.run_dir, cross)
        self.edit(path, "format = 3", "format = ")
        with self.assertRaisesRegex(DataError, "damaged"):
            replay(run.run_dir, cross)
        for text in ('a "quoted" \\ name\n', "é\t\x7f\x00"):
            os.remove(path)
            journal_module.write_manifest(path, {"x": {"y": text, "z": [text, 1, True]}})
            with open(path, "rb") as f:
                self.assertEqual(tomllib.load(f), {"x": {"y": text, "z": [text, 1, True]}})

    def test_against_other_data(self):
        df = bars(50)
        run = self.run_it(cross, df.drop(df.index[10]))
        same = compare(run.run_dir, df.drop(df.index[10]))
        self.assertEqual((same.bars, same.revised, same.missing, same.extra), (49, [], [], []))
        again = df.copy()
        again.iloc[20, 3] += 0.5
        c = compare(run.run_dir, again.drop(df.index[30]))
        self.assertEqual((c.bars, len(c.revised), len(c.missing), len(c.extra)), (48, 1, 1, 1))
        self.assertEqual(c.revised[0][:3], ("2024-01-01T05:00:00.000000Z", "cross", "close"))
        self.assertEqual((float(c.revised[0][3]), float(c.revised[0][4])), (df.iloc[20, 3], again.iloc[20, 3]))
        self.assertIn("1 values differ, 1 bars the run never used, 1 bars the data doesn't have", str(c))


# --- the command line ---------------------------------------------------------------------------
STRATEGY = """
    from weir import Orders, Price, from_entry, lag, rolling_mean, strategy, units, where

    @strategy(size=units(10))
    def cross(open: Price, high: Price, low: Price, close: Price) -> Orders:
        up = close > rolling_mean(close, 3)
        return Orders(entry=where(up, 1.0, 0.0), exit=close < lag(close, 1), stop=from_entry(-0.02))
"""


class CommandLine(Runs):
    def setUp(self):
        super().setUp()
        self.file = os.path.join(self.tmp, "mine.py")
        with open(self.file, "w", encoding="utf-8") as f:
            f.write(textwrap.dedent(STRATEGY))
        self.bars = os.path.join(self.tmp, "bars.csv")
        bars(150).to_csv(self.bars, index_label="t")

    def weir(self, *args):
        """(exit code, stdout, stderr)"""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = quiet(main, list(args))
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()

    def test_run_and_replay(self):
        d = self.dir()
        code, out, err = self.weir("run", self.file, "--paper", "--bars", self.bars, "--run", d, "--bar", "15min")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("cross: 150 steps", out)
        res = cross.backtest(bars(150))
        self.assertIn(f"{len(res.trades)} closed trades, equity {res.equity.iloc[-1]:,.2f}", out)
        for args in ((), ("--engine", "python"), ("--strategy", self.file + ":cross")):
            code, out, err = self.weir("replay", d, *args)
            self.assertEqual((code, err), (0, ""))
            self.assertIn("150 steps", out)
        code, out, _ = self.weir("replay", d, "--against", self.bars)
        self.assertEqual(code, 0)
        self.assertIn("150 bars compared: 0 values differ", out)
        code, out, err = self.weir("run", self.file, "--bars", self.bars, "--run", d)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("cross: 150 steps (0 new)", out)
        code, _, err = self.weir("run", self.file, "--bars", self.bars, "--run", d, "--bar", "5min")
        self.assertEqual(code, 5)
        self.assertIn("holds a run with other settings: `bar` was", err)

    def test_as_a_process(self):
        d = self.dir()
        env = {**os.environ, "PYTHONPATH": PYTHON}
        r = subprocess.run([sys.executable, "-m", "weir", "run", self.file, "--bars", self.bars, "--run", d], env=env,
                           capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stderr), (0, ""), r.stdout)
        r = subprocess.run([sys.executable, "-m", "weir", "replay", d], env=env, capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stderr), (0, ""), r.stdout)

    def test_exit_codes(self):
        d = self.dir()
        ok = ("--bars", self.bars, "--run", d)
        self.assertEqual(self.weir("run", self.file, "--bars", self.bars)[0], 4)  # argparse's own errors too
        self.assertEqual(self.weir("run", self.file, *ok, "--bar", "soon")[0], 4)
        self.assertEqual(self.weir("run", self.file + ":nope", *ok)[0], 4)
        self.assertEqual(self.weir("run", os.path.join(self.tmp, "no.py"), *ok)[0], 4)
        self.assertEqual(self.weir("run", self.file, "--bars", "no.csv", "--run", d)[0], 4)
        self.assertEqual(self.weir("replay", self.tmp)[0], 5)
        self.assertFalse(os.path.exists(d))
        bad = os.path.join(self.tmp, "bad.csv")
        with open(bad, "w") as f:
            f.write("t,open\n1,2\n")
        self.assertEqual(self.weir("run", self.file, "--bars", bad, "--run", d)[0], 3)
        self.assertEqual(self.weir("run", self.file, *ok)[0], 0)
        lock = journal_module.Lock(d)
        self.assertEqual(self.weir("replay", d)[0], 6)
        lock.release()
        with open(self.file, "a") as f:
            f.write("\n\nother = strategy(size=units(1), name='other')(cross.fn)\n")
        code, _, err = self.weir("run", self.file, "--bars", self.bars, "--run", self.dir())
        self.assertEqual(code, 4)
        self.assertIn("several (cross, other)", err)
        self.assertEqual(self.weir("replay", d)[0], 0)  # the run says which
        with open(self.file, "w") as f:
            f.write(textwrap.dedent(STRATEGY).replace("units(10)", "units(11)"))
        self.assertEqual(self.weir("replay", d)[0], 5)
        with open(self.file, "w") as f:
            f.write(textwrap.dedent(STRATEGY).replace("lag(close, 1)", "lag(close, -1)"))
        self.assertEqual(self.weir("run", self.file, "--bars", self.bars, "--run", self.dir())[0], 4)

    def test_a_wrong_command_line_is_never_said_to_be_a_bug_in_weir(self):
        """Exit code 4, in whichever way it is wrong: 2 says that a run differs from its backtest."""
        d = self.dir()
        run = ["run", self.file, "--bars", self.bars, "--run", d, "--bar", "15min"]
        self.assertEqual(self.weir(*run)[0], 0)
        for args, said in ((run + ["--untli-end"], "unrecognized arguments: --untli-end"),
                           (run + ["--deadlin=5s", "more.csv"], "unrecognized arguments: more.csv"),
                           (["--untli-end", *run], "unrecognized arguments: --untli-end"),
                           (["--bars", self.bars, "run", self.file], "invalid choice"),
                           (run + ["--universe"], "expected one argument"), (run + ["--engine", "java"], "invalid choice"),
                           (run + ["--ba", "5min"], "ambiguous option"), (run + ["--paper=1"], "explicit argument"),
                           (run + ["--tz", "Mars/X"], "Mars/X"), (run[:5] + [d + "-new"] + run[6:] + ["--warmup", "no.csv"], "no.csv"),
                           (["rnu", *run[1:]], "invalid choice: 'rnu'"), ([], "required"),
                           (["replay"], "required"), (["replay", d, "--engin", "rust", "--quick"], "arguments: --quick"),
                           (["replay", d, d], "unrecognized"), (["replay", d + "x"], "there is no run directory"),
                           (["replay", d, "--against", "no.csv"], "no.csv"), (["replay", d, "--strategy", "no.py"], "no.py")):
            with self.subTest(args=args):
                code, _, err = self.weir(*args)
                self.assertEqual(code, 4, err)
                self.assertIn(said, err)
        for args in (["check"], ["check", self.file, "--quick"], ["explain"], ["explain", "W0101", "W0102"]):
            self.assertEqual(self.weir(*args)[0], 2)  # these have no other meaning for it
        for args in (["run", "--help"], ["replay", "-h"], ["--help"]):
            self.assertEqual(self.weir(*args)[0], 0)

    def test_a_difference_exits_with_2(self):
        d = self.dir()
        self.assertEqual(self.weir("run", self.file, "--bars", self.bars, "--run", d)[0], 0)
        path = os.path.join(d, "fills.csv")
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read()
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text.replace(",buy,10.0,", ",buy,11.0,", 1))
        code, _, err = self.weir("replay", d)
        self.assertEqual(code, 2)
        self.assertIn("`qty` is 11.0 in the run and 10.0 in the backtest", err)


# --- no network ------------------------------------------------------------------------------------
class NoNetwork(Runs):
    def test_nothing_connects(self):
        def refuse(*args, **kwargs):
            raise AssertionError("the runner opened a socket")
        with mock.patch.object(socket.socket, "connect", refuse), mock.patch.object(socket, "create_connection", refuse):
            replay(self.run_it(cross, bars(100)).run_dir, cross)

    def test_no_network_client_is_imported(self):
        code = ("import sys, weir, pandas; before = set(sys.modules); import weir.run, weir.run.cli; "
                "print(sorted(m for m in set(sys.modules) - before if m.split('.')[0] in "
                "('socket', 'ssl', 'http', 'urllib', 'asyncio', 'requests', 'websocket', 'websockets', 'aiohttp', 'httpx')))")
        r = subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": PYTHON}, capture_output=True,
                           text=True)
        self.assertEqual(r.stdout.strip(), "[]", r.stderr)


# --- planted bugs -----------------------------------------------------------------------------------
class PlantedBugs(Runs):
    """Each bug is planted, must be caught, and is reverted when the patch ends."""

    def caught(self, exc, s=cross, data=None, **kw):
        with self.assertRaises(exc) as e:
            self.run_it(s, bars(200) if data is None else data, **kw)
        return str(e.exception)

    def test_the_bar_journalled_after_the_model(self):
        """The order of effects on disk, read when the model runs."""
        def order(run_dir):
            seen = []
            real = weir.orders.LiveStrategy.update

            def update(live, **named):
                rows = day_files(run_dir, "bars", "# weir-bars 1")
                seen.append(len(rows) and float(rows[-1]["close"]) == named["close"])
                return real(live, **named)
            with mock.patch.object(weir.orders.LiveStrategy, "update", update):
                self.run_it(cross, bars(20), run_dir=run_dir)
            return all(seen) and len(seen) == 20

        def late_journal(self, t, rows):
            write, put = self._update, self._journal
            if put.day is None:
                put.open_day(journal_module.day_of(t))
            bars_file, queue = put.bars, []
            with mock.patch.object(bars_file, "write", queue.append):
                self._update = lambda t_, r_: (write(t_, r_), type(bars_file).write(bars_file, queue.pop()))[0]
                try:
                    return real_closed(self, t, rows)
                finally:
                    del self._update

        real_closed = Runner._closed
        self.assertTrue(order(self.dir()))
        with mock.patch.object(Runner, "_closed", late_journal):
            self.assertFalse(order(self.dir()))

    def test_a_missing_bar_forward_filled(self):
        """In the model but not in the journal."""
        df = bars(60)
        gap = df.drop(df.index[[20, 25, 30, 35, 40]])
        real = Runner._update

        def fill(self, t, rows):
            last = getattr(self, "_planted", t)
            self._planted = t
            if t - last > 15 * MIN:
                real(self, last + 15 * MIN, rows)
            return real(self, t, rows)
        with mock.patch.object(Runner, "_update", fill):
            self.assertIn("outputs of 2024-01-01 at", self.caught(ParityError, data=gap))
        self.run_it(cross, gap)

    def test_a_bar_stepped_on_before_its_end(self):
        df = bars(20).assign(arrived=lambda d: us(d.index) + 15 * MIN)
        df.loc[df.index[10], "arrived"] -= 60_000_000
        self.caught(DataError, data=df, bar="15min")
        with mock.patch.object(Runner, "_arrive", lambda self, b: self._take(b, b.arrived_us)):
            self.assertEqual(len(self.run_it(cross, df, bar="15min").equity), 20)  # what the refusal stops

    def test_a_late_bar_let_into_the_model(self):
        s, df = strategy_cases(range(1))[0][1:]
        df = utc(df)
        data = arriving(df, 3, 0.1, spacing(df))
        kw = dict(bar=f"{spacing(df)}us")
        quiet(self.run_it, s, data, **kw)

        def always_on_time(self, us_):
            return False
        with mock.patch.object(weir.live.Assembler, "_is_late", always_on_time), self.assertRaises((DataError, ParityError)):
            self.run_it(s, data, **kw)

    def test_floats_written_short(self):
        with mock.patch.object(runner_module, "number", lambda x: "" if x is None else f"{x:.12g}"):
            self.caught(ParityError)

    def test_a_fill_at_another_price(self):
        real = weir.live.LivePortfolio.update

        def worse(live, t, rows):
            step = real(live, t, rows)
            step.expected_fills = {i: weir.live.Fill(f.qty, f.price * (1 + 2 ** -52), f.cost, f.reason)
                                   for i, f in step.expected_fills.items()}
            return step
        s, df = live_cases(range(1))[0][1:]
        with mock.patch.object(weir.live.LivePortfolio, "update", worse):
            self.assertIn("`price` is", self.caught(ParityError, s, utc(df)))

    def test_an_order_left_out(self):
        real = weir.orders._step

        def update(live, **named):
            step = real_update(live, **named)
            step.intents = [i for i in step.intents if i["reason"] != "stop"]
            return step
        real_update = weir.orders.LiveStrategy.update
        with mock.patch.object(weir.orders.LiveStrategy, "update", update):
            self.assertIn("steps", self.caught(ParityError))
        self.assertIs(weir.orders._step, real)

    def test_a_trade_lost_in_a_reversal(self):
        """Wrong in the run and in the check alike, so only the backtest's own trade table tells."""
        real = book_module.StrategyTrades.step

        def forget(self, t, v, split):
            rows = real(self, t, v, split)
            if rows:
                self.bars = []
            return rows
        with mock.patch.object(book_module.StrategyTrades, "step", forget):
            self.assertIn("the backtest's trade table", self.caught(ParityError, reversing, bars(300)))
        self.run_it(reversing, bars(300))

    def test_an_id_without_its_bar_count(self):
        real = orders_module.order_id
        with mock.patch.object(orders_module, "order_id", lambda fp, t, i, why, n=0: real(fp, t, i, why, 0)):
            run = self.run_it(cross, bars(100))
            ids = [r["id"] for r in day_files(run.run_dir, "steps") if r["kind"] == "order"]
            self.assertLess(len(set(ids)), len(ids))
        run = self.run_it(cross, bars(100))
        ids = [r["id"] for r in day_files(run.run_dir, "steps") if r["kind"] == "order"]
        self.assertEqual(len(set(ids)), len(ids))

    def test_nothing_is_written_after_a_difference(self):
        real = Runner._as_booked

        def off(self, step):
            steps, equity, cash = real(self, step)
            return steps, equity + 1.0, cash
        d = self.dir()
        with mock.patch.object(Runner, "_as_booked", off):
            self.caught(ParityError, run_dir=d)
        self.assertEqual(cells(os.path.join(d, "days.csv")), [])
        self.assertEqual([r["event"] for r in cells(os.path.join(d, "events.csv"))], ["start", "parity"])
        self.assertEqual(len(glob.glob(os.path.join(d, "bars", "*"))), 1)
        journal_module.Lock(d).release()  # and the lock is free


@strategy(size=units(3))
def reversing(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=weir.where(close > weir.lag(close, 1), 1.0, -1.0), when_in_position="reverse")


if __name__ == "__main__":
    unittest.main()
