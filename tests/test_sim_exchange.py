"""A run at a broker, against the simulated exchange (``weir.run``; design 0034, phase 3, §3.1, §3.3, §3.5 and §6).

* **Faults off**: the exchange's own matcher fills every order as the model does, on random strategies of every entry
  type, on sleeves and on portfolios: exact quantities and prices, no divergence. The run is still the backtest.
* **Faults on**: partial fills, rejects, cancels, latency, reports told twice, late and again, lost connections. The
  model's files don't change by a byte; the record's book is the exchange's; no order is placed twice.
* **Kills**: the runner dies at every call it makes of the exchange, and at every write, and goes on.
* **Brackets**: linked, reduce-only, of the book's size after each piece, gone with the position.
* **The sync rule**, **sending again** and **the bar clock**, by hand.
* **Planted bugs**, each caught and then reverted.
"""

import contextlib
import json
import os
import random
import shutil
import sys
import unittest
from collections import Counter
from decimal import Decimal
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from test_paper_run import ENGINES, Runs, bits, quiet, unsynced  # noqa: E402
from venue_cases import (BAR, QUARTER, base, book_of, by_order, events_of, fills_of, panel_bars, steps_of,  # noqa: E402
                         venue_portfolio, venue_strategy)
import weir  # noqa: E402
from weir import Bool, Orders, Price, Ratio, strategy, units, where  # noqa: E402
from weir.run import (BrokerError, Capabilities, CsvBars, DataError, Execution, Faults, Halted, Order, OrderUpdate,  # noqa: E402
                      Refused, Runner, SimCrash, SimExchange, replay)
from weir.run import desk as desk_module  # noqa: E402
from weir.run import runner as runner_module  # noqa: E402
from weir.run.orders import order_id  # noqa: E402

D = Decimal
T0 = 1_704_067_200_000_000  # 2024-01-01


@strategy(size=units(100), capital=100_000.0)
def told(open: Price, high: Price, low: Price, close: Price, go: Ratio, out: Bool, sl: Price, tp: Price) -> Orders:
    """Does what its bars say: enters at ``go``'s next open, leaves after ``out``, with a stop and a target."""
    return Orders(entry=go, exit=out, stop=sl, target=tp)


@strategy(size=units(100), capital=100_000.0)
def guarded(open: Price, high: Price, low: Price, close: Price, go: Ratio, out: Bool, sl: Price, tp: Price) -> Orders:
    """``told`` with a stop alone: a blank stop or target leaves both out."""
    return Orders(entry=go, exit=out, stop=sl)


@strategy(size=units(100), capital=100_000.0)
def flips(open: Price, high: Price, low: Price, close: Price, go: Ratio, out: Bool, sl: Price, tp: Price) -> Orders:
    return Orders(entry=go, exit=out, stop=sl, target=tp, when_in_position="reverse")


def told_bars(n, go=None, out=(), sl=None, tp=None, prices=None, start="2024-01-01"):
    """``n`` bars around 100 for ``told``. ``go`` is ``{bar: side}``, ``prices`` ``{bar: (open, high, low, close)}``;
    ``sl`` and ``tp`` one level, or ``{from bar: level}``."""
    index = pd.date_range(start, periods=n, freq=BAR, tz="UTC", name="t")
    df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0}, index=index)
    for i, p in (prices or {}).items():
        df.iloc[i, :4] = p
    df["go"] = [float((go or {}).get(i, 0.0)) for i in range(n)]
    df["out"] = [float(i in out) for i in range(n)]
    for name, level in (("sl", sl), ("tp", tp)):
        steps = level if isinstance(level, dict) else {0: np.nan if level is None else level}
        df[name] = [steps[max(k for k in steps if k <= i)] for i in range(n)]
    return df.assign(instrument="A")


class Pieces(SimExchange):
    """An exchange that fills the orders of a kind in given pieces, and refuses or ends the ones it is told to.
    ``pieces``: {reason: [quantities]}, ``wait``: the points of the path between two; ``refuse``: reasons, each
    refused once."""

    def __init__(self, *args, pieces=None, wait=1, refuse=(), end=(), **kw):
        self.pieces, self.wait, self.refuse, self.end = dict(pieces or {}), wait, list(refuse), list(end)
        super().__init__(*args, **kw)

    def _pieces(self, o):
        return [D(x) for x in self.pieces.pop(o.order.reason, ())]

    def _pause(self):
        return self.wait

    def _on_arrive(self, o):
        if o.order.reason in self.refuse:
            self.refuse.remove(o.order.reason)
            self._end(o, "reject", "planted")
            return
        if o.order.reason in self.end:
            self.end.remove(o.order.reason)
            o.ends = True
        super()._on_arrive(o)


class AtTheExchange(Runs):
    def begin(self, s, sim, d=None, **kw):
        kw.setdefault("bar", BAR)
        return quiet(lambda: Runner(s, bars=sim, broker=sim, run_dir=self.dir() if d is None else d, **kw))

    def go(self, s, sim, d=None, **kw):
        run = self.begin(s, sim, d, **kw)
        return quiet(run.until_end)

    def through(self, s, sim, d=None, **kw):
        """``go``, and on after each halt: a venue that refuses a stop halts the run."""
        d, more = self.dir() if d is None else d, {}
        while True:
            try:
                return self.go(s, sim, d, **kw, **more)
            except Refused as e:
                self.assertIn("is halted", str(e))
            except Halted as e:
                self.assertIn("unprotected", str(e))
            more = {"clear_halt": True}

    def assertOneBook(self, run_dir, sim, msg=None):
        """The record's executions, each once, are the exchange's, and so is their sum."""
        made = [x for x in sim._reports if isinstance(x, Execution)]
        self.assertEqual(Counter((r["exec_id"], r["order_id"], r["qty"], r["price"]) for r in fills_of(run_dir)),
                         Counter((x.exec_id, x.order_id, x.qty, x.price) for x in made), msg)
        self.assertEqual(book_of(run_dir), {i: q for i, q in sim._units.items() if q}, msg)
        self.assertEqual(len({o.id for o in sim.received}), len(sim.received), msg)

    def model(self, d) -> dict:
        """The files that hold the model's side of a run."""
        out = {}
        for name in ("bars", "steps", "outputs"):
            for day in sorted(os.listdir(os.path.join(d, name))):
                with open(os.path.join(d, name, day), "rb") as f:
                    out[name, day] = f.read()
        with open(os.path.join(d, "trades.csv"), "rb") as f:
            out["trades"] = f.read()
        return out


def cases(seeds, n=300):
    """(seed, program, bars): one instrument, sleeves on three, and portfolios on four."""
    out = []
    for seed in seeds:
        if seed % 5 == 4:
            out.append((seed, venue_portfolio(seed), panel_bars(n // 2, "ABCD", seed)))
        elif seed % 3 == 0:
            out.append((seed, venue_strategy(seed, sleeves=3), panel_bars(n, "ABC", seed)))
        else:
            out.append((seed, venue_strategy(seed), panel_bars(n, "A", seed)))
    return out


def slip(s) -> float:
    return s.costs.slippage


# --- faults off ----------------------------------------------------------------------------
class FaultsOff(AtTheExchange):
    @unsynced()
    def test_the_exchange_fills_as_the_model_does(self):
        orders = 0
        for seed, s, df in cases(range(30)):
            for amend in (True, False):
                with self.subTest(seed=seed, amend=amend):
                    sim = SimExchange(df, bar=BAR, slippage=slip(s), capabilities=Capabilities(amend=amend))
                    run = self.go(s, sim, engine=ENGINES[seed % len(ENGINES)])
                    d = run.run_dir
                    want, got = by_order(steps_of(d, "fill")), by_order(fills_of(d))
                    self.assertEqual(got, want)
                    self.assertEqual(events_of(d, "apart", "duplicate", "not_sent", "notice", "unexpected"), [])
                    self.assertEqual(fills_of(d, "reject"), [])
                    self.assertOneBook(d, sim)
                    orders += len(got)
        self.assertGreater(orders, 3000)

    @unsynced()
    def test_the_run_is_the_backtest(self):
        for seed, s, df in cases((1, 3, 4, 11)):
            for engine in ENGINES:
                with self.subTest(seed=seed, engine=engine):
                    sim = SimExchange(df, bar=BAR, slippage=slip(s))
                    run = self.go(s, sim, engine=engine)
                    panel = df.set_index("instrument", append=True) if df["instrument"].nunique() > 1 or seed % 5 == 4 \
                        else df.drop(columns="instrument")
                    res = quiet(s.backtest, panel, engine=engine)
                    self.assertEqual([bits(x) for x in run.equity], [bits(x) for x in res.equity])
                    # the same strategy on paper writes the same files, but for the executions
                    paper = self.run_it(s, df, engine=engine, bar=BAR)
                    self.assertEqual(self.model(run.run_dir), self.model(paper.run_dir))
                    r = quiet(replay, run.run_dir, s, engine=ENGINES[ENGINES.index(engine) - 1])
                    self.assertEqual((r.steps, r.uncommitted), (len(run.equity), []))

    def test_the_record(self):
        sim = SimExchange(told_bars(8, {1: 1}, out=[4], sl=90.0, tp=120.0), bar=BAR, commission_pct=0.1)
        run = self.go(told, sim)
        fp = run.fingerprint
        rows = fills_of(run.run_dir)
        entry, out = order_id(fp, T0 + QUARTER, "A", "entry"), order_id(fp, T0 + 4 * QUARTER, "A", "exit")
        self.assertEqual([(r["time"], r["order_id"], r["side"], r["qty"], r["price"], r["commission"], r["order_type"],
                           r["book"]) for r in rows],
                         [("2024-01-01T00:30:00.000000Z", entry, "buy", "100.0", "100.0", "10.0", "market", "sim"),
                          ("2024-01-01T01:15:00.000000Z", out, "sell", "100.0", "100.0", "10.0", "market", "sim")])
        sent = [json.loads(e["detail"]) for e in events_of(run.run_dir, "sent")]
        self.assertEqual([x["reason"] for x in sent], ["entry", "stop", "target", "exit"])
        self.assertEqual([x.get("reduce_only", False) for x in sent], [False, True, True, True])
        self.assertEqual([x.get("link") for x in sent], [None, base(entry), base(entry), None])
        self.assertEqual({r["kind"] for r in fills_of(run.run_dir, None)}, {"fill", "cancel"})
        with open(os.path.join(run.run_dir, "run.toml"), encoding="utf-8") as f:
            text = f.read()
        self.assertIn('[broker]\nname = "sim"\nsend_cutoff_us = 30000000\non_divergence = "stand_aside"\n', text)

    def test_a_stop_that_stays_is_sent_once(self):
        """50 bars with one stop: one order. One whose level moves is amended, or sent under that bar's suffix."""
        for amend in (True, False):
            sim = SimExchange(told_bars(60, {1: 1}, sl=90.0), bar=BAR, capabilities=Capabilities(amend=amend))
            run = self.go(guarded, sim)
            stops = [o for o in sim.received if o.reason == "stop"]
            self.assertEqual([o.id.partition(".")[2] for o in stops], ["1"])
            self.assertEqual(events_of(run.run_dir, "cancel", "amended"), [])

            @strategy(size=units(1))
            def moving(open: Price, high: Price, low: Price, close: Price, go: Ratio, out: Bool, sl: Price,
                       tp: Price) -> Orders:
                return Orders(entry=go, stop=weir.trail(5.0))
            up = {i: (100.0 + i, 101.0 + i, 99.5 + i, 100.0 + i) for i in range(10)}
            sim = SimExchange(told_bars(10, {1: 1}, prices=up), bar=BAR, capabilities=Capabilities(amend=amend))
            run = self.go(moving, sim)
            stops = [o.id.partition(".")[2] for o in sim.received if o.reason == "stop"]
            self.assertEqual(stops, ["1"] if amend else [str(k) for k in range(1, 9)])
            self.assertEqual(len(events_of(run.run_dir, "amended")), 7 if amend else 0)
            self.assertEqual({len(sim._orders)}, {1})


# --- faults on --------------------------------------------------------------------------------
def some_faults(rng) -> dict:
    out = {name: p for name, p in dict(partial=0.4, reject=0.06, cancel=0.06, duplicate=0.4, reorder=0.2,
                                       disconnect=0.02).items() if rng.random() < 0.6}
    if rng.random() < 0.4:
        out["latency"] = rng.choice(["1s", "2min"])
    if rng.random() < 0.3:
        out["report_latency"] = "5s"
    return out


class FaultsOn(AtTheExchange):
    @unsynced()
    def test_the_model_never_reads_the_broker(self):
        """Whatever the exchange does, the model's files are those of a run on paper, byte for byte, and every planted
        fault is in the record."""
        planted = Counter()
        for seed, s, df in cases(range(24), 200):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                sim = SimExchange(df, bar=BAR, faults=Faults(seed=seed, **some_faults(rng)),
                                  capabilities=Capabilities(amend=rng.random() < 0.5))
                run = self.through(s, sim)
                d = run.run_dir
                self.assertEqual(self.model(d), self.model(self.run_it(s, df, bar=BAR).run_dir))
                self.assertOneBook(d, sim)
                said = " ".join(e["detail"] for e in events_of(d, "still_working"))  # whose end was yet to come
                refused = [x for x in sim._reports if isinstance(x, OrderUpdate) and x.order_id not in said]
                self.assertEqual(sorted((r["kind"], r["order_id"]) for r in fills_of(d, None) if r["kind"] != "fill"),
                                 sorted((x.kind, x.order_id) for x in refused))
                if sim.planted["duplicate"] > 5:
                    self.assertTrue(events_of(d, "duplicate"))
                planted.update(sim.planted)
                quiet(replay, d, s)
        for name in ("partial", "reject", "cancel", "duplicate", "reorder", "disconnect"):
            self.assertGreater(planted[name], 5, name)

    @unsynced()
    def test_what_always_holds(self):
        """After every fill: no more than the strategy's size, and a reduce-only order opened or flipped nothing.
        After every step: a stop of the whole book for each position the model protects, and none without one."""
        real_fill, real_settle, looked = SimExchange._fill, desk_module.Desk.settle, [0]
        for seed in range(1, 40):
            if seed % 5 == 4:
                continue
            rng, names = random.Random(seed), "ABC" if seed % 3 == 0 else "A"
            s = venue_strategy(seed, sleeves=3 if len(names) > 1 else None)
            sim = SimExchange(panel_bars(100, names, seed), bar=BAR, faults=Faults(seed=seed, **some_faults(rng)),
                              capabilities=Capabilities(amend=rng.random() < 0.5))

            def fill(self_, o, raw):
                before = self_._units.get(o.order.instrument, 0)
                real_fill(self_, o, raw)
                after = self_._units.get(o.order.instrument, 0)
                self.assertLessEqual(abs(after), s.size.value, (seed, o.order))
                if o.order.reduce_only:
                    self.assertTrue(abs(after) <= abs(before) and after * before >= 0, (seed, o.order))

            def settle(desk):
                real_settle(desk)
                if desk.again or desk.behind or not sim.connected:
                    return
                for x in desk.instruments.values():
                    stops = [w for w in desk._mine(x) if w.order.reason == "stop" and not w.cancelling]
                    if x.flat(x.book):
                        self.assertEqual(stops, [], seed)
                    elif any(o["reason"] == "stop" for o in x.wants) and x.book * x.model > 0 and not (
                            x.refused or x.dropped):
                        self.assertEqual([w.left for w in stops], [abs(x.book)], seed)
                        looked[0] += 1
            with mock.patch.object(SimExchange, "_fill", fill), mock.patch.object(desk_module.Desk, "settle", settle):
                self.through(s, sim)
        self.assertGreater(looked[0], 300)

    def test_a_report_told_twice_counts_once(self):
        """Told again at once, out of order, after a lost connection and after a restart: once in the record, and
        counted. No sync order follows."""
        s, df = venue_strategy(0, sleeves=3), panel_bars(200, "ABC", 0)
        sim = SimExchange(df, bar=BAR, slippage=slip(s), faults=Faults(seed=3, duplicate=1.0, disconnect=0.03))
        run = self.begin(s, sim)
        for _ in range(100):
            quiet(run.step)
        run.close()
        run = self.go(s, sim, run.run_dir)
        d = run.run_dir
        self.assertOneBook(d, sim)
        self.assertGreater(len(events_of(d, "duplicate")), 20)
        self.assertEqual([o for o in sim.received if o.reason == "sync"], [])
        self.assertEqual(by_order(fills_of(d)), by_order(steps_of(d, "fill")))

    def test_an_execution_with_other_values_halts(self):
        sim = SimExchange(told_bars(10, {1: 1}), bar=BAR)
        run = self.begin(told, sim)
        for _ in range(4):
            run.step()
        x = next(x for x in sim._reports if isinstance(x, Execution))
        sim._out.append(Execution(x.order_id, x.exec_id, x.instrument, x.time_us, x.side, "99", x.price))
        with self.assertRaisesRegex(Halted, "executions: the venue reported x1 again with other values"):
            quiet(run.until_end)
        self.assertEqual(len(fills_of(run.run_dir)), 1)

    def test_an_execution_of_no_order(self):
        """Somebody else's trade on the account: recorded, told, and not in the run's book."""
        sim = SimExchange(told_bars(6), bar=BAR)
        run = self.begin(told, sim)
        run.step()
        sim._out.append(Execution("mine", "z1", "A", sim.now, "buy", "5", "100"))
        quiet(run.until_end)
        self.assertEqual(len(events_of(run.run_dir, "unexpected")), 1)
        self.assertEqual([r["order_id"] for r in fills_of(run.run_dir)], ["mine"])
        self.assertEqual(book_of(run.run_dir), {})

    def test_bars_that_misbehave(self):
        """Late, repeated, missing and revised bars do at the exchange what they do in a file."""
        s, df = venue_strategy(3, sleeves=3), panel_bars(200, "ABC", 3)
        for name, event in (("repeat", "repeated"), ("revised", "revised")):
            sim = SimExchange(df, bar=BAR, faults=Faults(seed=1, **{name: 0.1}))
            run = self.go(s, sim)
            self.assertEqual(len(events_of(run.run_dir, event)), sim.planted[name])
            self.assertEqual(self.model(run.run_dir), self.model(self.run_it(s, df, bar=BAR).run_dir))
        for name in ("missing", "late"):
            sim = SimExchange(df, bar=BAR, faults=Faults(seed=1, **{name: 0.1}))
            run = self.go(s, sim, calendar="24/7", deadline="5s")
            d = run.run_dir
            self.assertGreater(sim.planted[name], 20)
            self.assertOneBook(d, sim)
            gone = {(i, sim._bars[i][k][0]) for (i, k), what in sim._plans.items() if what == name
                    if name == "missing" or k + 1 < len(sim._bars[i])}
            kept = df[[(i, int(t.value // 1000)) not in gone for t, i in zip(df.index, df["instrument"])]]
            self.assertEqual(self.model(d)["trades"], self.model(self.run_it(s, kept, bar=BAR).run_dir)["trades"])
            quiet(replay, d, s)


# --- kills -----------------------------------------------------------------------------------------
class Kills(AtTheExchange):
    def crashes(self, s, make, engine=None):
        """Kill the runner at every call it makes of the exchange, one after another, each time going on after it."""
        want = self.go(s, make(), engine=engine)
        kills, calls = 0, make()
        self.go(s, calls, engine=engine)
        for k in range(2, calls._calls + 1):
            sim, d = make(), self.dir()
            sim.faults = Faults(**{**vars(sim.faults), "crash": k})
            with contextlib.suppress(SimCrash):
                self.go(s, sim, d, engine=engine)
                self.fail(f"no call {k}")
            kills += 1
            run = self.go(s, sim, d)
            yield k, run, want, sim
            shutil.rmtree(d)
        self.assertGreater(kills, 20)

    @unsynced()
    def test_at_every_call(self):
        """With no time lost, the run that died ends as the one that didn't: the same orders filled, the same files."""
        for seed, s, df in [(1, venue_strategy(1), panel_bars(30, "A", 1)), (2, venue_strategy(12, sleeves=2),
                                                                             panel_bars(24, "AB", 12)),
                            (3, venue_portfolio(3), panel_bars(14, "AB", 3))]:
            for k, run, want, sim in self.crashes(s, lambda: SimExchange(df, bar=BAR, slippage=slip(s))):
                with self.subTest(seed=seed, call=k):
                    d = run.run_dir
                    self.assertEqual(self.model(d), self.model(want.run_dir))
                    self.assertEqual(by_order(fills_of(d)), by_order(fills_of(want.run_dir)))
                    self.assertOneBook(d, sim)
                    with open(os.path.join(d, "state.json")) as a, open(os.path.join(want.run_dir, "state.json")) as b:
                        self.assertEqual(a.read(), b.read())

    @unsynced()
    def test_at_every_write(self):
        from test_paper_run_restarts import Killed, killed_at
        s, df = venue_strategy(1), panel_bars(26, "A", 1)
        want = self.dir()
        with killed_at(0, 0) as seen:
            self.go(s, SimExchange(df, bar=BAR, slippage=slip(s)), want)
        self.assertGreater(seen[0], 80)
        for n in range(1, seen[0] + 1):
            for part in (0.0, 0.5, 1.0):
                sim, d = SimExchange(df, bar=BAR, slippage=slip(s)), self.dir()
                with killed_at(n, part), self.assertRaises(Killed):
                    self.go(s, sim, d)
                self.go(s, sim, d)
                with self.subTest(write=n, part=part):
                    self.assertEqual(self.model(d), self.model(want))
                    self.assertOneBook(d, sim)
                    self.assertEqual(by_order(fills_of(d)), by_order(fills_of(want)))
                shutil.rmtree(d)

    @unsynced()
    def test_often_with_faults_and_time_lost(self):
        """Killed at random, down for a minute to three hours, on an exchange with every fault."""
        kills = Counter()
        for seed, s, df in cases(range(16), 160):
            rng = random.Random(seed)
            faults = {"seed": seed, **(some_faults(rng) if seed % 2 else {})}
            sim, d, n = SimExchange(df, bar=BAR, faults=Faults(**faults)), self.dir(), 0
            while True:
                sim.faults = Faults(**faults, crash=sim._calls + rng.randint(1, 150) if n < 15 else None)
                try:
                    self.through(s, sim, d)
                    break
                except SimCrash:
                    n += 1
                if rng.random() < 0.3:
                    sim.pass_time(rng.choice(["1min", "20min", "3h"]))
            kills["all"] += n
            with self.subTest(seed=seed):
                self.assertOneBook(d, sim)
                self.assertEqual(self.model(d), self.model(self.run_it(s, df, bar=BAR).run_dir))
                quiet(replay, d, s)
        self.assertGreater(kills["all"], 80)

    def test_a_damaged_snapshot(self):
        s, df = venue_strategy(1), panel_bars(60, "A", 1)
        want = self.go(s, SimExchange(df, bar=BAR, slippage=slip(s)))
        sim = SimExchange(df, bar=BAR, slippage=slip(s))
        run = self.begin(s, sim)
        for _ in range(40):
            quiet(run.step)
        run.close()
        with open(os.path.join(run.run_dir, "state.json"), "w") as f:
            f.write("nonsense")
        self.go(s, sim, run.run_dir)
        self.assertEqual(self.model(run.run_dir), self.model(want.run_dir))
        self.assertEqual(by_order(fills_of(run.run_dir)), by_order(fills_of(want.run_dir)))


# --- brackets --------------------------------------------------------------------------------------
class Brackets(AtTheExchange):
    def protections(self, sim) -> dict:
        return {o.order.reason: o.left for o in sim._orders.values() if o.order.reduce_only}

    def watched(self, run, sim):
        """Run to the end, and after every look of the loop check what protects the position."""
        real, seen = desk_module.Desk.take, []

        def take(desk, events):
            real(desk, events)
            seen.append((sim.now, dict(sim._units), self.protections(sim)))
        with mock.patch.object(desk_module.Desk, "take", take):
            quiet(run.until_end)
        return seen

    def test_the_stop_follows_the_book(self):
        """60 at the open, 40 three bars later: the stop covers 60, then 100 before the next bar."""
        for amend in (True, False):
            sim = Pieces(told_bars(12, {1: 1}, sl=90.0, tp=120.0), bar=BAR, pieces={"entry": [60]}, wait=10,
                         capabilities=Capabilities(amend=amend))
            run = self.begin(told, sim)
            seen = self.watched(run, sim)
            for now, units_, orders in seen:
                held = units_.get("A", 0)
                if held and now >= T0 + 3 * QUARTER:  # the model's stop acts from the bar after the fill's
                    self.assertEqual(orders, {"stop": held, "target": held}, (amend, now))
            self.assertEqual({u.get("A", 0) for _, u, _ in seen}, {60, 100})
            at = next(now for now, u, _ in seen if u.get("A") == 100)
            self.assertNotEqual((at - T0) % QUARTER, 0)  # inside a bar
            self.assertEqual(events_of(run.run_dir, "apart"), [])
            ids = [o.id.partition(".")[2] for o in sim.received if o.reason == "stop"]
            self.assertEqual(ids, ["1"] if amend else ["1", "2"])  # sent under the id of the bar it is resized in

    def test_a_stop_and_a_target_never_both_fill(self):
        """Bars that touch both, with the runner killed right after: one fills, the other is gone, nothing opens."""
        wild = {i: (100.0, 130.0, 80.0, 100.0) for i in range(4, 30)}
        for k in range(20, 60):
            sim = SimExchange(told_bars(30, {1: 1, 10: -1, 20: 1}, sl=95.0, tp=105.0, prices=wild), bar=BAR,
                              faults=Faults(crash=k))
            d = self.dir()
            with contextlib.suppress(SimCrash):
                self.go(told, sim, d)
            sim.pass_time("2h")
            self.assertLessEqual(abs(sim._units.get("A", 0)), 100)
            self.go(told, sim, d)
            by = Counter()
            for x in sim._reports:
                if isinstance(x, Execution):
                    by[next(o for o in sim.received if o.id == x.order_id).link] += 1
            self.assertTrue(all(n == 1 for link, n in by.items() if link), (k, by))
            self.assertOneBook(d, sim)

    def test_a_flat_book_has_nothing_resting(self):
        for seed, s, df in cases(range(12), 150):
            if seed % 5 == 4:
                continue
            sim = SimExchange(df, bar=BAR, faults=Faults(seed=seed, partial=0.5))
            run = self.begin(s, sim)
            for now, held, orders in self.watched(run, sim):
                for o in sim._orders.values():
                    if o.order.reduce_only:
                        self.assertTrue(sim._units.get(o.order.instrument), (seed, now))

    def test_a_protective_order_the_exchange_ends_is_placed_again(self):
        sim = Pieces(told_bars(10, {1: 1}, sl=90.0), bar=BAR, end=["stop"])
        run = self.go(guarded, sim)
        self.assertEqual([o.id.partition(".")[2] for o in sim.received if o.reason == "stop"], ["1", "1.1"])
        self.assertEqual(self.protections(sim), {"stop": 100})
        self.assertEqual(events_of(run.run_dir, "apart"), [])

    def test_a_stop_the_exchange_refuses(self):
        """The run halts and closes the position. Cleared, it goes on once both are flat."""
        sim = Pieces(told_bars(14, {1: 1, 8: 1}, sl=90.0, out=[5]), bar=BAR, refuse=["stop"])
        run = self.through(guarded, sim)
        self.assertEqual([o.reason for o in sim.received], ["entry", "stop", "sync", "stop", "entry", "stop"])
        self.assertEqual(len(events_of(run.run_dir, "halt")), 1)
        self.assertEqual([e["event"] for e in events_of(run.run_dir, "apart", "joined")], ["joined", "apart", "joined"])


# --- the sync rule ----------------------------------------------------------------------------------
class TheSyncRule(AtTheExchange):
    def reasons(self, sim):
        return [o.reason for o in sim.received]

    def test_nothing_is_entered_late(self):
        """The run starts while the model holds: the instrument waits until it is flat."""
        warm = told_bars(5, {1: 1})
        sim = SimExchange(told_bars(16, {7: 1}, out=[4, 10], start="2024-01-01 01:15"), bar=BAR)
        run = self.go(told, sim, warmup=warm)
        self.assertEqual(self.reasons(sim), ["entry", "exit"])
        self.assertEqual(sim.received[0].id, order_id(run.fingerprint, T0 + (5 + 7) * QUARTER, "A", "entry"))

    def test_the_model_must_be_flat_with_nothing_pending(self):
        """An entry decided on the very first bar isn't the run's to send."""
        sim = SimExchange(told_bars(8, {0: 1}, out=[4]), bar=BAR)
        run = self.go(told, sim)
        self.assertEqual(self.reasons(sim), [])
        self.assertEqual(len(run.ledger), 1)

    def test_a_refused_entry(self):
        """The model holds, the book doesn't: nothing is chased. Both flat, it joins again."""
        sim = Pieces(told_bars(16, {1: 1, 8: 1}, out=[4, 11], sl=90.0), bar=BAR, refuse=["entry"])
        run = self.go(guarded, sim)
        self.assertEqual(self.reasons(sim), ["entry", "entry", "stop", "exit"])
        self.assertEqual([e["event"] for e in events_of(run.run_dir, "apart", "joined")], ["joined", "apart", "joined"])
        self.assertEqual(sim._units["A"], 0)

    def test_a_refused_exit(self):
        """The book is closed by a reduce-only order of the runner's own."""
        sim = Pieces(told_bars(12, {1: 1}, out=[4]), bar=BAR, refuse=["exit"])
        run = self.go(told, sim)
        self.assertEqual(self.reasons(sim), ["entry", "exit", "sync"])
        o = sim.received[-1]
        self.assertEqual((o.side, o.qty, o.type, o.reduce_only), ("sell", "100.0", "market", True))
        self.assertEqual(o.id, order_id(run.fingerprint, T0 + 4 * QUARTER, "A", "sync"))
        self.assertEqual(sim._units["A"], 0)

    def test_an_exit_closes_the_book(self):
        """60 of 100 were bought: 60 are sold, and what was still to buy is cancelled."""
        sim = Pieces(told_bars(12, {1: 1}, out=[4]), bar=BAR, pieces={"entry": [60]}, wait=1000)
        run = self.go(told, sim)
        self.assertEqual([(o.reason, o.qty) for o in sim.received], [("entry", "100.0"), ("exit", "60")])
        self.assertEqual((sim._units["A"], len(sim._orders)), (0, 0))
        self.assertEqual(events_of(run.run_dir, "apart"), [])

    def test_a_stop_only_the_exchange_saw(self):
        """A stop filled at a price the bars never showed: the model holds on, and nothing is bought back."""
        sim = SimExchange(told_bars(14, {1: 1}, out=[8], sl=90.0), bar=BAR)
        run = self.begin(guarded, sim)
        for _ in range(5):
            run.step()
        o = next(o for o in sim._orders.values() if o.order.reason == "stop")
        sim._price["A"], sim._trading = 89.0, {"A"}
        sim._fill(o, 89.0)
        quiet(run.until_end)
        self.assertEqual(self.reasons(sim), ["entry", "stop"])
        self.assertEqual(len(events_of(run.run_dir, "apart")), 1)

    def test_a_reversal(self):
        """One order closes the book, for what it holds, and one opens the other side."""
        sim = Pieces(told_bars(10, {1: 1, 4: -1}), bar=BAR, pieces={"entry": [60]}, wait=1000)
        self.go(flips, sim)
        self.assertEqual([(o.reason, o.side, o.qty) for o in sim.received],
                         [("entry", "buy", "100.0"), ("entry", "sell", "60"), ("entry", "sell", "100.0")])
        self.assertEqual(sim._units["A"], -100)

    def test_a_refused_reversal(self):
        """The book is long and the model short: the long is closed, and nothing is opened."""
        sim = Pieces(told_bars(12, {1: 1, 4: -1}), bar=BAR)
        sim.refuse = []
        run = self.begin(flips, sim)
        for _ in range(4):
            run.step()
        sim.refuse = ["entry"]
        quiet(run.until_end)
        self.assertEqual(self.reasons(sim), ["entry", "entry", "entry", "sync"])
        self.assertEqual(sim._units["A"], 0)

    def test_on_divergence_halt(self):
        sim = Pieces(told_bars(16, {1: 1}, out=[4]), bar=BAR, refuse=["exit"])
        with self.assertRaisesRegex(Halted, "divergence: A: the model holds 100.0 and the book 100"):
            self.go(told, sim, on_divergence="halt")
        self.assertEqual(self.reasons(sim), ["entry", "exit"])

    def test_a_dedicated_account(self):
        """Something else is on the account: the book isn't what the exchange holds."""
        for dedicated in (True, False):
            sim = SimExchange(told_bars(12, {5: 1}), bar=BAR)
            run = self.begin(told, sim, dedicated=dedicated)
            run.step(), run.step()
            sim._units["A"], sim._price["A"] = D(7), 100.0
            with self.assertRaisesRegex(Halted, "holds 7 of A and this run's book 0") if dedicated else \
                    contextlib.nullcontext():
                quiet(run.until_end)
            self.assertEqual(self.reasons(sim), [] if dedicated else ["entry"])

    def test_a_portfolio_joins_at_a_rebalance(self):
        """After a refused order the next rebalance sends the model's target less the book."""
        for seed in (3, 8):
            s, df = venue_portfolio(seed), panel_bars(120, "ABC", seed)
            sim = Pieces(df, bar=BAR, refuse=["rebalance"] * 5, slippage=0.1)
            run = self.go(s, sim)
            d = run.run_dir
            self.assertGreater(len(events_of(d, "apart")), 0)
            last = {r["instrument"]: float(r["units"]) for r in self.last_units(d)}
            for inst, q in last.items():
                if not events_of(d, "apart", "joined")[-1]["event"] == "apart":
                    self.assertAlmostEqual(float(sim._units.get(inst, 0)), q, places=6)

    def last_units(self, d):
        from venue_cases import cells
        days = sorted(os.listdir(os.path.join(d, "outputs")))
        rows = cells(os.path.join(d, "outputs", days[-1]))
        return [r for r in rows if r["t"] == rows[-1]["t"]]


# --- sending again after a restart ------------------------------------------------------------------
class SendingAgain(AtTheExchange):
    def killed_before(self, reason, downtime, df, **kw):
        """Kill the runner as it sends the first order of ``reason``, wait, and go on."""
        sim = SimExchange(df, bar=BAR)
        real, state = SimExchange.submit, [True]

        def submit(self_, order):
            if order.reason == reason and state[0]:
                state[0] = False
                raise SimCrash
            return real(self_, order)
        d, s = self.dir(), told if df["sl"].isna().all() else guarded
        with mock.patch.object(SimExchange, "submit", submit):
            with self.assertRaises(SimCrash):
                self.go(s, sim, d, **kw)
            if downtime:
                sim.pass_time(downtime)
            self.go(s, sim, d)
        return d, sim

    def test_a_market_order_within_its_time(self):
        for downtime in (None, "10s"):
            d, sim = self.killed_before("entry", downtime, told_bars(10, {2: 1}, out=[6]))
            self.assertEqual([(o.reason, o.id.count(".")) for o in sim.received], [("entry", 1), ("exit", 1)])
            self.assertEqual(events_of(d, "not_sent", "apart"), [])

    def test_a_market_order_after_its_time(self):
        d, sim = self.killed_before("entry", "5min", told_bars(10, {2: 1}, out=[6]))
        self.assertEqual(sim.received, [])
        d, sim = self.killed_before("exit", "5min", told_bars(10, {2: 1}, out=[6]))
        self.assertEqual([o.reason for o in sim.received], ["entry", "sync"])
        self.assertEqual(sim._units["A"], 0)

    def test_the_cutoff_is_a_setting(self):
        d, sim = self.killed_before("entry", "5min", told_bars(10, {2: 1}, out=[6]), send_cutoff="6min")
        self.assertEqual([o.reason for o in sim.received], ["entry", "exit"])

    def test_a_stop_at_any_delay(self):
        for downtime in ("5min", "2h"):
            d, sim = self.killed_before("stop", downtime, told_bars(20, {2: 1}, sl=90.0))
            self.assertEqual([o.reason for o in sim.received], ["entry", "stop"])
            self.assertEqual({o.order.reason: o.left for o in sim._orders.values()}, {"stop": 100})

    def test_orders_of_missed_bars_are_not_sent(self):
        """The model enters and leaves while the runner is down."""
        sim = SimExchange(told_bars(20, {4: 1, 14: 1}, out=[7, 17]), bar=BAR)
        run = self.begin(told, sim)
        run.step(), run.step()
        run.close()
        sim.pass_time("2h")
        run = self.go(told, sim, run.run_dir)
        self.assertEqual(len(run.ledger), 2)
        self.assertEqual([o.reason for o in sim.received], ["entry", "exit"])
        self.assertEqual(len(run.equity), 20)


# --- the clocks --------------------------------------------------------------------------------------
class Clocks(AtTheExchange):
    def test_a_clock_a_little_off(self):
        s, df = venue_strategy(3, sleeves=3), panel_bars(100, "ABC", 3)
        want = self.model(self.run_it(s, df, bar=BAR).run_dir)
        for ms in (-300, 300):
            sim = SimExchange(df, bar=BAR, slippage=slip(s), faults=Faults(clock_skew_ms=ms))
            run = self.go(s, sim)
            self.assertEqual(self.model(run.run_dir), want, ms)
            self.assertEqual(events_of(run.run_dir, "early", "repeated", "apart"), [])

    def test_a_clock_too_far_off(self):
        sim = SimExchange(told_bars(10), bar=BAR, faults=Faults(clock_skew_ms=2500))
        d = self.dir()
        with self.assertRaisesRegex(BrokerError, r"2\.500 s apart"):
            self.go(told, sim, d)
        self.assertFalse(os.path.exists(os.path.join(d, "run.toml")))
        self.go(told, sim, d, clock_tolerance="3s")

    def test_a_bar_before_its_end(self):
        """A source that tells a bar 10 s early is broken."""
        class Early(SimExchange):
            def clock(self):
                return self.now - 10_000_000

            def time(self):
                return self.now - 10_000_000
        sim = Early(told_bars(10), bar=BAR)
        with self.assertRaisesRegex(DataError, "before its end"):
            self.go(told, sim)


# --- planted bugs --------------------------------------------------------------------------------------
class PlantedBugs(AtTheExchange):
    """Each change of the code is one the tests above would miss only if they didn't look: it must fail one."""

    def caught(self, patch, *tests):
        """At least one of ``tests`` (``(class, name)``) fails with ``patch`` on."""
        with patch:
            result = unittest.TestResult()
            for cls, name in tests:
                cls(name).run(result)
        self.assertTrue(result.failures or result.errors, "not caught")

    def desk(self, name, wrap):
        real = getattr(desk_module.Desk, name)
        return mock.patch.object(desk_module.Desk, name, wrap(real))

    def test_a_chased_entry(self):
        def wrap(real):
            def wanted(self, x):
                late = Order(order_id(self.fp, x.t, x.name, "entry"), x.name, "buy", "100", reason="entry")
                return [late] if x.model > 0 and not x.book else real(self, x)
            return wanted
        self.caught(self.desk("_wanted", wrap), (TheSyncRule, "test_nothing_is_entered_late"))
        self.caught(self.desk("_wanted", wrap), (TheSyncRule, "test_a_refused_entry"))

    def test_an_exit_of_the_models_size(self):
        def wrap(real):
            def wanted(self, x):
                return [desk_module.replace(o, qty="100.0") if o.reason in ("exit", "stop") else o
                        for o in real(self, x)]
            return wanted
        self.caught(self.desk("_wanted", wrap), (TheSyncRule, "test_an_exit_closes_the_book"))
        self.caught(self.desk("_wanted", wrap), (Brackets, "test_the_stop_follows_the_book"))

    def test_an_execution_counted_twice(self):
        def wrap(real):
            def execution(self, e, rows, touched, again):
                self.executions.pop(e.exec_id, None)
                return real(self, e, rows, touched, again)
            return execution
        self.caught(self.desk("_execution", wrap), (FaultsOn, "test_a_report_told_twice_counts_once"))

    def test_unlinked_or_not_reduce_only(self):
        for change in ({"link": None}, {"reduce_only": False}):
            def wrap(real, change=change):
                return lambda self, x: [desk_module.replace(o, **change) if o.reason in ("stop", "target") else o
                                        for o in real(self, x)]
            self.caught(self.desk("_wanted", wrap), (FaultsOff, "test_the_record"),
                        (Brackets, "test_a_stop_and_a_target_never_both_fill"))

    def test_a_stop_left_at_its_old_size(self):
        def wrap(real):
            return lambda self, x, between=False: None if between else real(self, x, between)
        self.caught(self.desk("_arrange", wrap), (Brackets, "test_the_stop_follows_the_book"))

    def test_orders_compared_by_full_id(self):
        def wrap(real):
            def arrange(self, x, between=False):
                for w in self._mine(x) if not between else ():
                    if w.order.id not in [o["id"] for o in x.wants]:
                        self._cancel(w)
                return real(self, x, between)
            return arrange
        self.caught(self.desk("_arrange", wrap), (FaultsOff, "test_a_stop_that_stays_is_sent_once"))

    def test_a_market_order_after_its_cutoff(self):
        self.caught(self.desk("_in_time", lambda real: lambda self, x: True),
                    (SendingAgain, "test_a_market_order_after_its_time"))

    def test_a_new_id_after_a_restart(self):
        def wrap(real):
            return lambda self, o: real(self, o) if o.id not in self.sent else f"{o.id}.{len(self.sent) + 1}"
        self.caught(self.desk("_next_id", wrap), (SendingAgain, "test_a_market_order_within_its_time"))

    def test_an_execution_fed_to_the_model(self):
        real = runner_module.Runner._update

        def update(self, t, rows):
            step = real(self, t, rows)
            if self.single and any(x.book for x in self._desk.instruments.values()):
                step.values["position"] += 1.0
            return step
        self.caught(mock.patch.object(runner_module.Runner, "_update", update),
                    (FaultsOff, "test_the_run_is_the_backtest"))

    def test_a_quantity_rounded_by_the_exchange(self):
        real = SimExchange.submit
        self.caught(mock.patch.object(SimExchange, "submit", lambda self, o: real(self, desk_module.replace(
            o, qty=str(round(float(o.qty)))))), (FaultsOff, "test_the_record"))


if __name__ == "__main__":
    unittest.main()
