"""What once left a position without its stop, or an order past a limit, at a broker (``weir.run``; design 0034, §15).

Each test is a case that went wrong before it was fixed: a reversal that can't be sent, a stop that fills as the
position is turned, limits that count from nothing, an account that somebody else trades on, a halt that is asked for
twice, a runner that hangs as it starts, and orders left behind at a stop.
"""

import contextlib
import json
import os
import random
import sys
import time
import unittest
import warnings
from collections import Counter
from decimal import Decimal
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from test_paper_run import quiet  # noqa: E402
from test_run_limits import HaltCommand, Halts, falling  # noqa: E402
from test_sim_exchange import T0, Pieces, cases, flips, guarded, some_faults, told, told_bars  # noqa: E402
from venue_cases import BAR, QUARTER, book_of, by_order, events_of, fills_of, panel_bars, steps_of  # noqa: E402
import weir  # noqa: E402
from weir import Orders, Price, strategy, units  # noqa: E402
from weir.run import (Capabilities, Execution, Faults, Halted, Limits, Notice, OrderUpdate, Refused, Runner, SimCrash,  # noqa: E402
                      SimExchange, halt, replay)
from weir.account_rules import AccountRules, DailyLoss, MaxDrawdown  # noqa: E402
from weir.run import checks  # noqa: E402
from weir.run import desk as desk_module, halting, journal, runner as runner_module  # noqa: E402

SEEDS = (*range(50), 70, 210, 6074, 6655, 1086, 1137, 1150, 1193, 1278)  # the last ones each found a fault of their own
LOW = {6: (100.0, 101.0, 60.0, 70.0)}  # the bar after the reversal's step falls through a stop at 95


@strategy(size=units(100), capital=100_000.0)
def turned(open: Price, high: Price, low: Price, close: Price, go: weir.Ratio, sl: Price) -> Orders:
    """Takes the other side when its bars say so, with a stop alone."""
    return Orders(entry=go, stop=sl, when_in_position="reverse")


@strategy(size=units(100), capital=100_000.0, sleeves=2)
def pair(open: Price, high: Price, low: Price, close: Price, go: weir.Ratio, out: weir.Bool, sl: Price) -> Orders:
    return Orders(entry=go, exit=out, stop=sl)


def two_bars(n=14, out=(), a=None, sl=90.0):
    """A is bought after bar 1. B costs 200, and is to be bought after bar 6."""
    b = {i: (200.0, 201.0, 199.0, 200.0) for i in range(n)}
    return pd.concat([told_bars(n, a or {1: 1}, out=out, sl=sl), told_bars(n, {6: 1}, sl=150.0, prices=b).assign(
        instrument="B")]).sort_index(kind="stable")


class Blind(SimExchange):
    """The account's equity can't be read from ``at`` on, for ``bars`` bars."""
    at, bars, said = 0, 10**6, "nan"

    def account(self):
        if T0 + self.at * QUARTER <= self.now < T0 + (self.at + self.bars) * QUARTER:
            if self.said is None:
                raise ConnectionError("no route")
            return weir.run.Account(self.said, "0")
        return super().account()


class Rough(Blind):
    """It halts an instrument now and then, so that nothing fills in it, and may take no stop then. It ends stops:
    they expire, and seldom are gone without a word. ``rough``: how much of that there is, from 0 to 1."""
    rough = 0.0

    def plan(self, rng, n):
        self.shut = {i: [(a, a + rng.uniform(0.1, 3)) for a in range(n) if rng.random() < 0.06 * self.rough]
                     for i in self.instruments}
        self.refuses = rng.random() < 0.5
        for i in self.instruments:
            for k in range(n):
                if rng.random() < 0.08 * self.rough:
                    self._at(T0 + int((k + rng.random()) * QUARTER), 3, ("gone", i, rng.random() < 0.2))

    def closed(self, inst):
        at = (self.now - T0) / QUARTER
        return any(a <= at < b for a, b in self.shut[inst])

    def _match(self, inst, to):
        if not self.closed(inst):
            super()._match(inst, to)

    def _on_arrive(self, o):
        if o.order.type == "stop" and o.order.reduce_only and self.refuses and self.closed(o.order.instrument):
            self.planted["halted"] += 1
            return self._end(o, "reject", "halted")
        return super()._on_arrive(o)

    def _on_gone(self, inst, quietly):
        for i in [i for i, o in self._orders.items() if o.order.type == "stop" and o.order.reduce_only
                  and o.order.instrument == inst]:
            o = self._orders.pop(i)
            self.planted["lost" if quietly else "expired"] += 1
            if not quietly:
                self._end(o, "expire")

    def cover(self, inst):
        """What the stops at the venue, or on their way there, close of its position."""
        held = self._units.get(inst, Decimal(0))
        there = [*self._orders.values(), *(w[1] for *_, w in self._queue if w[0] == "arrive")]
        return sum((o.left for o in there if o.order.instrument == inst and o.order.type == "stop" and
                    o.order.reduce_only and o.sign * held < 0), Decimal(0))


class Safety(Halts):
    def bare(self, run, sim, until=None):
        """Run on, and give the times at which the exchange held a position with nothing to close it."""
        real, out = SimExchange._match, []

        def match(sim_, inst, to):
            real(sim_, inst, to)
            held = sim_._units.get(inst, 0)
            if held and not any(o.order.reduce_only for o in sim_._orders.values()):
                out.append(sim_.now)
        with mock.patch.object(SimExchange, "_match", match):
            quiet(run.until_end)
        return out


class Reversals(Safety):
    def test_the_equity_cannot_be_read(self):
        """Only the half of the reversal that closes is sent. The stop stays until that has filled."""
        for said in ("nan", None):
            sim = Blind(told_bars(14, {1: 1, 5: -1}, sl={0: 95.0, 5: 110.0}, prices=LOW), bar=BAR)
            sim.at, sim.said = 6, said  # as the step of bar 5 is taken
            run = self.begin(turned, sim, limits=Limits(max_loss=0.5))
            for _ in range(5):
                quiet(run.step)
            self.assertEqual(self.bare(run, sim), [])
            sold = [x for x in sim.executed if x.side == "sell"]
            self.assertEqual(sum(Decimal(x.qty) for x in sold), 100)
            self.assertGreaterEqual(float(sold[0].price), 95.0)
            self.assertEqual(sim._units["A"], 0)
            self.assertEqual([o.reduce_only for o in sim.received if o.side == "sell"], [True, True])

    def test_a_restart_after_its_time(self):
        """Killed as it sends the reversal, back two minutes later: the long is closed, and was never without a stop."""
        for died in ("submit",):
            sim, d = SimExchange(told_bars(14, {1: 1, 5: -1}, sl={0: 95.0, 5: 110.0}, prices=LOW), bar=BAR), self.dir()
            real, state = SimExchange._call, [0]

            def call(self_, name, *args, **kw):
                state[0] += name == died and self_.now == T0 + 6 * QUARTER
                if state[0] == 1:
                    state[0] = 2
                    raise SimCrash
                return real(self_, name, *args, **kw)
            with mock.patch.object(SimExchange, "_call", call), self.assertRaises(SimCrash):
                self.go(turned, sim, d)
            sim.pass_time("2min")
            self.go(turned, sim, d)
            self.assertEqual(sim._units["A"], 0)
            self.assertEqual([o.reason for o in sim.received], ["entry", "stop", "sync"])
            self.assertGreaterEqual(float(sim.executed[-1].price), 95.0)
            self.assertLess(sim.executed[-1].time_us, T0 + 6.2 * QUARTER)  # at once, not a bar later

    def test_one_closes_and_one_opens(self):
        """The orders take five seconds, or eleven minutes, and the next bar may open below the stop, which then fills
        first. Never without a stop while it is long, and never more than 100 short."""
        for latency in ("0s", "5s", "11min"):
            for gap in (True, False):
                prices = {6: (90.0, 91.0, 89.0, 90.0)} if gap else {}
                sim = SimExchange(told_bars(14, {1: 1, 5: -1}, sl={0: 95.0, 5: 110.0}, prices=prices), bar=BAR)
                run, seen = self.begin(turned, sim), []
                for _ in range(5):
                    quiet(run.step)
                sim._latency = weir.durations.parse(latency, zero=True)
                real = SimExchange._fill

                def fill(self_, o, raw):
                    real(self_, o, raw)
                    seen.append(self_._units["A"])
                with mock.patch.object(SimExchange, "_fill", fill):
                    self.assertEqual([t for t in self.bare(run, sim) if sim._units["A"] > 0], [])
                self.assertEqual([x for x in seen if x < 0][-1], -100, (latency, gap))
                self.assertTrue({0, -100} >= set(seen), seen)
                close, open_ = [o for o in sim.received if o.reason == "entry"][1:]
                self.assertEqual((close.reduce_only, open_.reduce_only, Decimal(close.qty), Decimal(open_.qty)), (
                    True, False, 100, 100))
                self.assertEqual(open_.id, close.id + ".1")
                self.assertEqual(events_of(run.run_dir, "apart"), [])

    def test_the_half_that_closes_is_refused(self):
        """What opened the other side then makes the book flat, and nothing is chased; or both are refused, and the
        long is closed with its stop still there."""
        for both in (False, True):
            sim = Pieces(told_bars(14, {1: 1, 5: -1}, sl={0: 95.0, 5: 110.0}), bar=BAR)
            run = self.begin(turned, sim)
            for _ in range(5):
                quiet(run.step)
            sim.refuse = ["entry"] * (1 + both)
            self.assertEqual([t for t in self.bare(run, sim) if sim._units["A"] > 0], [])
            self.assertEqual(sim._units["A"], 0)

    def test_no_more_than_the_strategys_size(self):
        """Random reversing strategies with slow orders: never more than the size, on either side."""
        both = 0
        for seed in range(12):
            rng = random.Random(seed)
            go = {i: rng.choice((-1, 1)) for i in range(1, 60) if rng.random() < 0.4}
            prices = {i: (100.0, 100.0 + rng.random() * 8, 100.0 - rng.random() * 8, 100.0) for i in range(60)}
            sim = SimExchange(told_bars(60, go, sl=np.nan, prices=prices), bar=BAR, faults=Faults(
                seed=seed, latency=rng.choice(["3s", "20s", "11min"]), partial=0.3, reorder=0.2))

            @strategy(size=units(100), capital=100_000.0)
            def turns(open: Price, high: Price, low: Price, close: Price, go: weir.Ratio) -> Orders:
                return Orders(entry=go, stop=weir.from_entry(-0.04), when_in_position="reverse")
            real = SimExchange._fill

            def fill(self_, o, raw):
                real(self_, o, raw)
                self.assertLessEqual(abs(self_._units["A"]), 100, (seed, o.order))
            with mock.patch.object(SimExchange, "_fill", fill):
                self.go(turns, sim)
            both += sum(o.reason == "entry" and o.reduce_only for o in sim.received)
        self.assertGreater(both, 20)

    def test_after_a_halt_is_cleared(self):
        """What a reversal opens reached the limit: that isn't sent, then or afterwards. The position it ends is closed,
        limit or not."""
        prices = {**LOW, 5: (100.0, 101.0, 99.0, 101.0)}  # the reversal is worth more than the first entry
        sim = SimExchange(told_bars(14, {1: 1, 5: -1}, sl={0: 95.0, 5: 110.0}, prices=prices), bar=BAR)
        d = self.dir()
        self.halted(turned, sim, "max_order", d, broker=sim, limits=Limits(max_order_notional=10_050))
        self.go(turned, sim, d, clear_halt=True)
        self.assertEqual([(o.reason, o.reduce_only) for o in sim.received], [
            ("entry", False), ("stop", True), ("entry", True)])
        self.assertEqual(sim._units["A"], 0)
        self.assertGreaterEqual(float(sim.executed[-1].price), 95.0)
        self.assertLess(sim.executed[-1].time_us, T0 + 6.2 * QUARTER)

    def test_an_exit_keeps_the_stop_until_it_fills(self):
        """The exit is refused two times over: the stop is still there."""
        sim = Pieces(told_bars(12, {1: 1}, out=[5], sl=95.0, prices=LOW), bar=BAR, refuse=["exit", "sync"])
        run = self.begin(guarded, sim)
        self.assertEqual([t for t in self.bare(run, sim) if t > T0 + 3 * QUARTER], [])
        self.assertEqual((sim._units["A"], float(sim.executed[-1].price)), (0, 95.0))
        self.assertEqual(len(sim._orders), 0)


class OrderStates(Safety):
    """Design 0034, §15: what protects a position in each state of its orders."""

    def test_a_report_after_a_reconnect(self):
        """The entry fills, the connection is lost and back, and the venue lists the order no more. Its execution is
        told a little later. The run waits for it: no halt on its own account, and the stop is placed."""
        class Slow(SimExchange):
            """What it tells again after a new connection takes five seconds, too."""
            def _on_back(self):
                self.connected = True
                self._later([Notice("reconnected", self.now)])

            def connect(self, secrets, endpoint):
                super().connect(secrets, endpoint)
                self._later([])

            def _later(self, now):
                self._out = [x for x in self._out if not isinstance(x, (Execution, OrderUpdate))] + now
                for x in self._reports:
                    self._at(self.now + 5_000_000, 3, ("told", x))
        for how in ("reconnect", "restart"):
            sim, d = Slow(told_bars(14, {1: 1}, sl=90.0), bar=BAR, faults=Faults(report_latency="6s")), self.dir()
            run = self.begin(guarded, sim, d, dedicated=True)
            for _ in range(2):
                quiet(run.step)
            at = T0 + 2 * QUARTER
            if how == "restart":
                run._abandon()
                sim.pass_time("2s")
            else:
                sim._at(at + 1_000_000, 3, ("drop",))
                sim._at(at + 2_000_000, 3, ("back",))
            self.go(guarded, sim, d) if how == "restart" else quiet(run.until_end)
            self.assertEqual(events_of(d, "halt"), [])
            self.assertEqual([o.order.reason for o in sim._orders.values()], ["stop"])

    def test_an_order_that_opens_waits_for_the_one_before(self):
        """A resting entry is cancelled, for the equity can't be read or its price moved, and the cancel takes 11
        minutes. The next one isn't sent beside it."""
        @strategy(size=units(100))
        def rests(open: Price, high: Price, low: Price, close: Price, go: weir.Ratio, sl: Price) -> Orders:
            return Orders(entry=go, entry_type=weir.limit(sl), when_in_position="ignore", exit=go < 0.0)
        for why, low in (("equity", 96.0), ("price", 96.0), ("equity", 99.0), ("price", 99.0)):
            level = {0: 97.0, **({5: 96.9} if why == "price" else {})}
            df = told_bars(14, {i: 1 for i in range(2, 14)}, sl=level, prices={
                5 if why == "equity" else 6: (100.0, 100.0, low, 99.0)})
            sim = Blind(df, bar=BAR, capabilities=Capabilities(amend=False))
            sim.at, sim.bars = 5, 0.003 if why == "equity" else 0
            run = self.begin(rests, sim, limits=Limits(max_loss=0.5))
            for _ in range(4):
                quiet(run.step)
            sim._latency = 11 * 60_000_000
            most, real = [], SimExchange._fill

            def fill(self_, o, raw):
                real(self_, o, raw)
                most.append(self_._units["A"])
            with mock.patch.object(SimExchange, "_fill", fill):
                quiet(run.until_end)
            self.assertEqual(most, [100] if low == 96.0 else [], why)
            self.assertEqual(len(sim.received), 1 if low == 96.0 else 2)  # once the first is over

    def test_a_reversal_out_of_time_whose_close_is_refused(self):
        """The run was away as it was due, and the venue refuses the closing order: the stop is there all along."""
        sim = Pieces(told_bars(14, {1: 1, 5: -1}, sl={0: 95.0, 5: 110.0}, prices=LOW), bar=BAR, refuse=["sync"] * 9)
        d = self.dir()
        with mock.patch.object(desk_module.Desk, "_arrange", self.dies_at(6)), self.assertRaises(SimCrash):
            self.go(turned, sim, d)
        sim.pass_time("2min")
        self.go(turned, sim, d)
        self.assertEqual((sim._units["A"], float(sim.executed[-1].price)), (0, 95.0))

    @staticmethod
    def dies_at(bar):
        real = desk_module.Desk._arrange

        def arrange(desk, x, between=False):
            if desk.run._time() >= T0 + bar * QUARTER:
                raise SimCrash
            real(desk, x, between)
        return arrange

    def test_an_entry_that_fills_on_after_the_exit(self):
        """60 of 100 were bought and are sold; then the other 40 fill, before their cancel is there. They are sold too,
        within the bar, and by an order that can't open anything."""
        class Late(Pieces):
            def _on_arrive(self, o):
                super()._on_arrive(o)
                if o.order.reason == "exit":
                    self._at(self.now + 120_000_000, 3, ("more",))

            def _on_more(self):
                self._fill(next(o for o in self._orders.values() if o.order.reason == "entry"), 100.0)

            def cancel(self, order_id):
                if self.sent[order_id] == "entry":
                    self._at(self.now + 600_000_000, 3, ("cancel", order_id))
                else:
                    super().cancel(order_id)

            @property
            def sent(self):
                return {o.id: o.reason for o in self.received}
        sim = Late(told_bars(12, {1: 1}, out=[5], sl=90.0), bar=BAR, pieces={"entry": [60]}, wait=1000)
        self.go(guarded, sim)
        self.assertEqual([(x.side, Decimal(x.qty)) for x in sim.executed], [
            ("buy", 60), ("sell", 60), ("buy", 40), ("sell", 40)])
        self.assertLess(sim.executed[-1].time_us, T0 + 7 * QUARTER)
        self.assertEqual((sim._units["A"], sim._orders), (0, {}))

    def test_what_is_left_of_an_entry_is_never_raised(self):
        """Half of a resting entry fills, the connection is lost and back, and the venue lists what is left of it. The
        fill is told later. The entry isn't brought back to its size; nor is a stop that filled in part."""
        class Slow(SimExchange):
            def _on_back(self):
                self.connected = True
                self._out = [Notice("reconnected", self.now)]

            def _pieces(self, o):
                return [Decimal(50)] if o.order.reason == self.what else []

            def _pause(self):
                self._at(self.now + 1_000_000, 3, ("drop",))
                self._at(self.now + 2_000_000, 3, ("back",))
                return 2

        @strategy(size=units(100))
        def rests(open: Price, high: Price, low: Price, close: Price, go: weir.Ratio) -> Orders:
            return Orders(entry=go, entry_type=weir.limit(95.0), stop=weir.from_entry(-0.05))
        prices = {5: (100.0, 101.0, 94.0, 94.5), 6: (94.0, 94.5, 93.5, 94.0), 8: (94.0, 94.0, 85.0, 86.0)}
        for what in ("entry", "stop"):
            sim = Slow(told_bars(12, {2: 1}, prices=prices), bar=BAR, faults=Faults(report_latency="5s"))
            sim.what = what
            run, most, real = self.begin(rests, sim), [], SimExchange._fill

            def fill(self_, o, raw):
                real(self_, o, raw)
                most.append(self_._units["A"])
            with mock.patch.object(SimExchange, "_fill", fill):
                quiet(run.until_end)
            self.assertEqual(max(most), 100, what)
            self.assertEqual(most[-1], 0)
            ids = {o.id for o in sim.received if o.reason == what}  # a stop follows the entry's pieces
            self.assertEqual([e["detail"] for e in events_of(run.run_dir, "amended") if '"qty"' in e["detail"]
                              and json.loads(e["detail"])["id"] in ids], [])

    def test_a_venue_whose_positions_come_late(self):
        """Up to five seconds behind its own executions: no halt, also after a reconnect. Somebody else's trade halts
        the run within a step, and a venue that is further behind isn't within the contract."""
        go = {i: 1 if i % 4 == 1 else 0 for i in range(40)}
        for lag, fine in (("200ms", True), ("4900ms", True), ("20min", False)):
            sim = SimExchange(told_bars(40, go, out=[i for i in range(40) if i % 4 == 3], sl=90.0), bar=BAR,
                              faults=Faults(positions_lag=lag))
            run = self.begin(guarded, sim)
            for k in range(2, 40, 3):
                sim._at(T0 + k * QUARTER + 500_000, 3, ("drop",))
                sim._at(T0 + k * QUARTER + 1_000_000, 3, ("back",))
            with contextlib.nullcontext() if fine else self.assertRaisesRegex(Halted, "divergence"):
                quiet(run.until_end)
            if fine:
                self.assertEqual(events_of(run.run_dir, "halt", "differs", "apart"), [], lag)
        for bar in (4, 5, 6):  # just as the run's own order fills, and between
            sim = SimExchange(told_bars(40, {3: 1}, sl=90.0), bar=BAR, faults=Faults(positions_lag="3s"))
            run = self.begin(guarded, sim)
            for _ in range(bar):
                quiet(run.step)
            sim._price["A"] = 100.0
            sim._units["A"] = sim._units.get("A", Decimal(0)) + 30
            with self.assertRaisesRegex(Halted, "something else trades on it"):
                for _ in range(3):
                    quiet(run.step)

    def test_a_stop_that_was_only_written_down(self):
        """The runner dies between writing the stop down and sending it. A halt by hand, or one that the next start
        finishes, sends it; so with the order that closes, and the second half of a reversal."""
        for how in ("by hand", "a halt of its own", "goes on"):
            sim, d = SimExchange(told_bars(14, {1: 1}, sl=90.0), bar=BAR), self.dir()
            self.dies_sending(guarded, sim, d, "stop")
            self.assertEqual(sim._orders, {})
            if how == "by hand":
                self.assertIn("open: 100.0 of A", quiet(halt, d, broker=sim))
            elif how == "a halt of its own":
                halting.ask(d, False)
                with self.assertRaises(Halted):
                    self.go(guarded, sim, d)
            else:
                self.go(guarded, sim, d)
            self.assertEqual([(o.order.reason, o.order.id.count(".")) for o in sim._orders.values()], [("stop", 1)], how)
        for how in ("by hand", "goes on"):  # the order that closes
            sim, d = SimExchange(told_bars(14, {1: 1}, out=[5], sl=90.0), bar=BAR), self.dir()
            self.dies_sending(guarded, sim, d, "exit")
            if how == "by hand":
                quiet(halt, d, broker=sim)
                self.assertEqual([o.order.reason for o in sim._orders.values()], ["stop"])
                quiet(halt, d, flatten=True, broker=sim)
            else:
                self.go(guarded, sim, d)
            self.assertEqual((sim._units["A"], sim._orders), (0, {}))
        sim, d = SimExchange(told_bars(14, {1: 1, 5: -1}, sl={0: 95.0, 5: 110.0}), bar=BAR), self.dir()
        self.dies_sending(turned, sim, d, "entry", 3)
        self.go(turned, sim, d)
        self.assertEqual((sim._units["A"], events_of(d, "apart")), (-100, []))

    def test_a_closing_order_that_waits_excuses_nothing_for_long(self):
        """The instrument is halted at the venue as the strategy exits: the closing order waits, the old stop expires,
        and no new one is taken. After five seconds that is said, and the run halts."""
        class Closed(SimExchange):
            def _match(self, inst, to):
                if self.now < T0 + 6 * QUARTER:
                    super()._match(inst, to)

            def _on_arrive(self, o):
                if o.order.type == "stop" and self.now >= T0 + 6 * QUARTER:
                    return self._end(o, "reject", "halted")
                return super()._on_arrive(o)

            def _on_gone(self):
                for i in [i for i, o in self._orders.items() if o.order.type == "stop"]:
                    self._end(self._orders.pop(i), "expire")
        sim = Closed(told_bars(14, {1: 1}, out=[5], sl=90.0), bar=BAR)
        run = self.begin(guarded, sim)
        at = T0 + 6 * QUARTER + 60_000_000
        sim._at(at, 3, ("gone",))
        with warnings.catch_warnings(record=True) as told_, self.assertRaisesRegex(Halted, "unprotected"):
            warnings.simplefilter("always")
            run.until_end()
        self.assertTrue([w for w in told_ if "W0985: 100.0 of A is without its stop" in str(w.message)])
        (e,) = events_of(run.run_dir, "unprotected")
        self.assertLessEqual(at + 4_000_000, int(e["at"]))  # as the run last looked up
        self.assertLess(int(e["at"]), at + 7_000_000)

    def test_an_amendment_that_comes_before_its_order(self):
        """The stop for the first half of an entry takes two seconds, or eleven minutes, and the second half fills
        meanwhile. The venue does nothing with the amendment. The whole position has its stop all the same."""
        for latency in (2_000_000, 660_000_000):
            for at in (500_000, 60_000_000):
                sim = Pieces(told_bars(12, {1: 1}, sl=90.0), bar=BAR, pieces={"entry": [50]}, wait=1000)
                run = self.begin(guarded, sim)
                sim._on_more = lambda sim=sim: sim._fill(next(o for o in sim._orders.values() if o.order.reason == "entry"), 100.0)
                for _ in range(2):
                    quiet(run.step)
                sim._latency = latency
                sim._at(T0 + 3 * QUARTER + at, 3, ("more",))
                quiet(run.until_end)
                self.assertEqual(sim._units["A"], 100)
                self.assertEqual([(o.order.type, o.left) for o in sim._orders.values()], [("stop", 100)])
                self.assertEqual(events_of(run.run_dir, "unprotected", "halt"), [])

    def test_a_stop_that_filled_as_it_was_raised(self):
        """The second half of the entry fills, and then all of the stop for the first half, whose report takes three
        seconds more. The run raises that stop meanwhile. As the report comes, what is left gets a stop at once."""
        sim = Pieces(told_bars(12, {1: 1}, sl=90.0), bar=BAR, pieces={"entry": [50]}, wait=1000)

        def more():
            entry, stop = (next(o for o in sim._orders.values() if o.order.reason == w) for w in ("entry", "stop"))
            sim._fill(entry, 100.0)
            sim._report_latency = 3_000_000
            sim._fill(stop, 90.0)
            sim._report_latency = 0
        sim._on_more, at, real = more, T0 + 4.5 * QUARTER, SimExchange.submit
        sim._at(int(at), 3, ("more",))
        seen = []

        def submit(self_, order):
            seen.append((order.reason, float(order.qty), self_.now))
            real(self_, order)
        with mock.patch.object(SimExchange, "submit", submit):
            run = self.go(guarded, sim)
        self.assertEqual(seen[-1], ("stop", 50.0, at + 3_000_000))
        self.assertEqual((sim._units["A"], [o.left for o in sim._orders.values()]), (50, [50]))
        self.assertEqual(events_of(run.run_dir, "unprotected", "halt"), [])

    def test_a_position_over_before_its_stop_was_known(self):
        """The strategy exits at the first step after its entry filled, so it never gave a stop, and the closing order
        waits, for the venue is halted or slow. After five seconds that is said, once, and the run goes on. A strategy
        without stops, or an exit that fills in time, says nothing."""
        class Closed(SimExchange):
            until = 99

            def _match(self, inst, to):
                if not T0 + 3 * QUARTER <= self.now < T0 + self.until * QUARTER:
                    super()._match(inst, to)
        for s, until, latency, says in ((guarded, 99, 0, 1), (guarded, 6, 0, 1), (guarded, 0, 20_000_000, 1),
                                        (guarded, 0, 3_000_000, 0), (guarded, 0, 0, 0), (told, 99, 0, 0)):
            sim = Closed(told_bars(12, {1: 1}, out=[2], sl=90.0), bar=BAR)
            if s is told:
                @strategy(size=units(100), capital=100_000.0)
                def s(open: Price, high: Price, low: Price, close: Price, go: weir.Ratio, out: weir.Bool) -> Orders:
                    return Orders(entry=go, exit=out)
            sim.until, sim._latency = until, 0
            run = self.begin(s, sim)
            for _ in range(2):
                quiet(run.step)
            sim._latency = latency
            with warnings.catch_warnings(record=True) as told_:
                warnings.simplefilter("always")
                run.until_end()
            case = (until, latency)
            self.assertEqual(sum("W0985: 100.0 of A has no stop" in str(w.message) for w in told_), says, case)
            e = events_of(run.run_dir, "unprotected")
            self.assertEqual(len(e), says, case)
            if says:
                self.assertLess(int(e[0]["at"]), T0 + 3 * QUARTER + 7_000_000)
            self.assertEqual(sim._units["A"], 100 if until == 99 else 0)
            self.assertEqual(events_of(run.run_dir, "halt"), [])

    def test_a_refused_closing_order_is_tried_again(self):
        """It is no refused stop, also on a run's first trade: the run warns if the strategy gives stops, and closes the
        position at the next bar. Account rules are no stop."""
        def made(**kw):
            stop = kw.pop("stop", False)

            @strategy(size=units(100), capital=100_000.0, bar=BAR, **kw)
            def s(open: Price, high: Price, low: Price, close: Price, go: weir.Ratio, out: weir.Bool, sl: Price) -> Orders:
                return Orders(entry=go, exit=out, **({"stop": sl} if stop else {}))
            return s

        def rules(**kw):
            return {"account_rules": AccountRules("24/7", **kw)}
        few = rules(max_contracts=1000, max_trades_per_day=5)
        for kw, says in ((few, 0), ({"stop": True}, 1)):
            for waits in (False, True):
                sim = Pieces(told_bars(12, {1: 1}, out=[2], sl=90.0), bar=BAR, refuse=[] if waits else ["exit", "sync"])
                run = self.begin(made(**kw), sim)
                for _ in range(2):
                    quiet(run.step)
                sim._latency = 20_000_000 if waits else 0
                with warnings.catch_warnings(record=True) as told_:
                    warnings.simplefilter("always")
                    run.until_end()
                self.assertEqual(sum("W0985" in str(w.message) for w in told_), says, (kw, waits))
                self.assertEqual((sim._units["A"], events_of(run.run_dir, "halt")), (0, []))
                self.assertLess(sim.executed[-1].time_us, T0 + 5.1 * QUARTER)
                if says:
                    (e,) = events_of(run.run_dir, "unprotected")
                    self.assertIn("hasn't filled yet" if waits else "no order that closes it is at the venue", e["detail"])
        for kw, gives in (({}, False), (few, False), ({"stop": True}, True), ({"stop": True, **few}, True)):
            self.assertEqual(checks.gives_stops(made(**kw)), gives, kw)

    def test_no_stop_is_said_once_over_a_restart(self):
        class Closed(SimExchange):
            def _match(self, inst, to):
                if self.now < T0 + 3 * QUARTER:
                    super()._match(inst, to)
        sim = Closed(told_bars(12, {1: 1}, out=[2], sl=90.0), bar=BAR)
        run = self.begin(guarded, sim)
        for _ in range(5):
            quiet(run.step)
        run.close()
        self.assertEqual(len(events_of(run.run_dir, "unprotected")), 1)
        self.go(guarded, sim, run.run_dir)
        self.assertEqual(len(events_of(run.run_dir, "unprotected")), 1)
        self.assertEqual(sim._units["A"], 100)

    def test_a_refusal_of_a_position_that_is_over(self):
        """Reversals from the first trade on, in pieces, with reports three seconds late: the venue refuses an order as
        there is nothing left for it to reduce, and by the record the book is on the other side. Nothing is wrong, and
        the order that closes what there is now isn't held back for it."""
        refused, real, wrong = 0, desk_module.Desk._outcome, []

        def outcome(desk, e, *args):
            real(desk, e, *args)
            o = desk.sent[e.order_id]
            x = desk.of(o.instrument)
            if e.kind == "reject" and o.reduce_only and x.book * (1 if o.side == "buy" else -1) > 0:
                wrong.append(e.order_id.partition(".")[0] in x.refused)
        for seed in range(40):
            rng = random.Random(seed)
            sim = SimExchange(told_bars(14, {1: 1, 2: -1, 3: 1, 5: -1, 6: 1}, sl=np.nan), bar=BAR, faults=Faults(
                seed=seed, partial=0.9, report_latency="3s", latency=rng.choice(["0s", "3s", "20s"])))

            @strategy(size=units(100), capital=100_000.0)
            def turns(open: Price, high: Price, low: Price, close: Price, go: weir.Ratio) -> Orders:
                return Orders(entry=go, stop=weir.from_entry(-0.04), when_in_position="reverse")
            with mock.patch.object(desk_module.Desk, "_outcome", outcome):
                run = self.go(turns, sim)
            self.assertEqual(events_of(run.run_dir, "halt"), [], seed)
            refused += sum(isinstance(x, OrderUpdate) and "nothing to reduce" in x.note for x in sim._reports)
        self.assertGreater(refused, 0)
        self.assertEqual(set(wrong), {False})

    def crossing(self, how, s=None, refuse=(), pieces=(), **kw):
        """The entry of bar 1 takes a second, and the run is halted meanwhile: ``asked``, ``by hand`` after a stop, or
        killed in the halt (``k`` calls into it). Gives the exchange, the directory and the W0985s."""
        sim = Pieces(told_bars(14, {1: 1}, sl=90.0), bar=BAR, pieces={"entry": list(pieces)} if pieces else None, wait=1000,
                     faults=Faults(latency="1s"))
        run, d = self.begin(s or guarded, sim, **kw), None
        for _ in range(2):
            quiet(run.step)
        self.assertEqual(sim.executed, [])
        d, sim.refuse = run.run_dir, list(refuse)
        with warnings.catch_warnings(record=True) as told_:
            warnings.simplefilter("always")
            if how == "by hand":
                run.close()
                sim.pass_time("2s")
                halt(d, broker=sim)
            else:
                if how == "asked":
                    halting.ask(d, False)
                elif how == "doubt":
                    sim._at(sim.now + 500_000, 3, ("told", Execution("x.0", "x0", "A", sim.now, "buy", "1", "1")))
                    run._desk._note(weir.run.Order("x.0", "B", "buy", "5"))
                else:
                    sim.faults = desk_module.replace(sim.faults, crash=sim._calls + how)
                    halting.ask(d, False)
                with contextlib.suppress(Halted, SimCrash):
                    run.until_end()
        return sim, d, [str(w.message) for w in told_ if "W0985" in str(w.message)]

    def test_an_entry_that_fills_as_the_run_halts(self):
        """Its stop isn't known yet, so it is closed at once: also a part of it, the rest being cancelled, and by a halt
        by hand. Not where the run's own count is in doubt, nor for a strategy without stops. What the venue doesn't
        let it close is said, and tried again at the next start."""
        for how in ("asked", "by hand"):
            for pieces in ((), (60,)):
                sim, d, said = self.crossing(how, pieces=pieces)
                self.assertEqual((sim._units["A"], sim._orders), (0, {}), (how, pieces))
                self.assertEqual([x.qty for x in sim.executed], ["60", "60"] if pieces else ["100.0", "100.0"])
                self.assertEqual([o.reason for o in sim.received], ["entry", "sync"])
                self.assertTrue(sim.received[-1].reduce_only)
                self.assertEqual(said, [])
                self.assertEqual([e["instrument"] for e in events_of(d, "flatten")], ["A"])
                with self.assertRaisesRegex(Refused, "is halted"):
                    self.go(guarded, sim, d)

        @strategy(size=units(100), capital=100_000.0)
        def bare(open: Price, high: Price, low: Price, close: Price, go: weir.Ratio) -> Orders:
            return Orders(entry=go, exit=go < 0.0)
        for how in ("asked", "by hand"):
            sim, d, said = self.crossing(how, bare)
            self.assertEqual((sim._units["A"], said, events_of(d, "flatten")), (100, [], []))
        sim, d, said = self.crossing("doubt")
        self.assertEqual((sim._units["A"], events_of(d, "flatten")), (100, []))
        self.assertIn("executions", events_of(d, "halt")[0]["detail"])
        self.assertTrue(said)
        quiet(halt, d, broker=sim)  # it is in doubt until the run is cleared
        self.assertEqual(sim._units["A"], 100)
        for how in ("asked", "by hand"):
            sim, d, said = self.crossing(how, refuse=["sync"] * 30)
            self.assertEqual(sim._units["A"], 100)
            self.assertTrue(said)
            self.assertIn("STILL OPEN: 100.0 of A WITHOUT A STOP", said[-1])
            sim.refuse = []
            with self.assertRaisesRegex(Refused, "is halted"):
                self.go(guarded, sim, d)
            self.assertEqual(sim._units["A"], 0)

    def test_a_doubt_that_comes_up_in_a_halt_lasts(self):
        """The operator halts, the entry fills, and a report comes that can't be true. Nothing is closed, then or by the
        next halt, where the venue doesn't repeat that report; also where the halt by hand heard it. An order to
        flatten is carried out, and once the halt is cleared the doubt is over."""
        for first, bad in (("asked", {"qty": "nan"}), ("by hand", {"qty": "nan"}), ("asked", {"side": "sell"}),
                           ("asked", {"qty": "-100"}), ("by hand", {"price": "inf"})):
            for after in ("by hand", "start", "flatten", "clear"):
                sim = Pieces(told_bars(14, {1: 1}, sl=90.0), bar=BAR, faults=Faults(latency="1s"))
                run = self.begin(guarded, sim)
                for _ in range(2):
                    quiet(run.step)
                d, real = run.run_dir, SimExchange._fill

                def fill(sim_, o, raw):
                    real(sim_, o, raw)
                    sim_._out.append(desk_module.replace(sim_.executed[0], exec_id="x9", **bad))
                with mock.patch.object(SimExchange, "_fill", fill):
                    if first == "asked":
                        halting.ask(d, False)
                        with self.assertRaises(Halted):
                            quiet(run.until_end)
                    else:
                        with mock.patch.object(desk_module.Desk, "stand_down", lambda *a: None):
                            run.close()
                        quiet(halt, d, broker=sim)
                with self.subTest(first=first, bad=bad, after=after):
                    self.assertEqual(book_of(d), {"A": 100})
                    self.assertEqual((sim._units["A"], events_of(d, "flatten")), (100, []))
                    self.assertEqual(len(events_of(d, "doubt")), 1)
                    self.assertTrue(halting.doubtful(halting._events(d)))
                    if after == "start":
                        with self.assertRaisesRegex(Refused, "is halted"):
                            self.go(guarded, sim, d)
                    elif after == "clear":
                        quiet(lambda: self.begin(guarded, sim, d, clear_halt=True)).close()
                        self.assertFalse(halting.doubtful(halting._events(d)))
                    else:
                        quiet(halt, d, broker=sim, flatten=after == "flatten")
                    self.assertEqual(sim._units["A"], 0 if after == "flatten" else 100)

    def test_a_halt_by_hand_of_an_older_record(self):
        """Its manifest doesn't say whether the strategy gives stops: an entry that just filled is left, with W0985."""
        sim = SimExchange(told_bars(14, {1: 1}, sl=90.0), bar=BAR, faults=Faults(latency="1s"))
        run = self.begin(guarded, sim)
        for _ in range(2):
            quiet(run.step)
        run.close()
        sim.pass_time("2s")
        path = os.path.join(run.run_dir, "run.toml")
        with open(path, encoding="utf-8") as f:
            text = f.read()
        self.assertIn("stops = true\n", text)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text.replace("stops = true\n", ""))
        with warnings.catch_warnings(record=True) as told_:
            warnings.simplefilter("always")
            self.assertIn("open: 100.0 of A WITHOUT A STOP", halt(run.run_dir, broker=sim))
        self.assertEqual(sum("W0985" in str(w.message) for w in told_), 1)
        self.assertEqual(sim._units["A"], 100)

    def test_an_entry_that_filled_as_the_run_halted_is_told_later(self):
        """Killed anywhere in the halt, and then a start, a halt by hand, or a start that clears the halt: the position
        is closed, and the run goes on once both are flat. One the strategy holds without a stop is left alone."""
        for k in range(1, 40):
            for after in ("start", "by hand", "clear"):
                sim, d, _ = self.crossing(k)
                sim.faults = desk_module.replace(sim.faults, crash=None)
                sim.pass_time("5s")
                with self.subTest(k=k, after=after):
                    if after == "by hand":
                        quiet(halt, d, broker=sim)
                    elif after == "start":
                        with contextlib.suppress(Halted, Refused):
                            self.go(guarded, sim, d)
                    elif halting.halted(halting._events(d)) is None:
                        continue
                    else:
                        self.go(guarded, sim, d, clear_halt=True)
                        quiet(replay, d, guarded)
                    self.assertEqual(sim._units.get("A", 0), 0)
                    self.assertEqual([o.order.type for o in sim._orders.values()], [])
                    self.assertLessEqual(sum(Decimal(x.qty) for x in sim.executed if x.side == "sell"), 100)
        sim = Pieces(told_bars(14, {1: 1}, sl=90.0), bar=BAR, faults=Faults(latency="1s", report_latency="90s"))
        run = self.begin(guarded, sim)  # the report comes once the run goes on again
        for _ in range(2):
            quiet(run.step)
        halting.ask(run.run_dir, False)
        with self.assertRaisesRegex(Halted, "COULDN'T BE CANCELLED"):
            quiet(run.until_end)
        self.assertEqual((sim._units["A"], fills_of(run.run_dir)), (100, []))
        self.go(guarded, sim, run.run_dir, clear_halt=True)
        self.assertEqual((sim._units["A"], sim._orders), (0, {}))
        self.assertLess(sim.executed[-1].time_us, T0 + 2 * QUARTER + 100_000_000)
        for how in ("asked", "by hand"):
            sim = SimExchange(told_bars(14, {1: 1}), bar=BAR)
            run = self.begin(guarded, sim)
            for _ in range(5):
                quiet(run.step)
            if how == "asked":
                halting.ask(run.run_dir, False)
                with self.assertRaises(Halted):
                    quiet(run.until_end)
            else:
                run.close()
                quiet(halt, run.run_dir, broker=sim)
            self.assertEqual((sim._units["A"], events_of(run.run_dir, "flatten")), (100, []))

    def test_a_gap_after_a_repair_has_its_own_time(self):
        """A stop vanished and was placed again. Then that one fills, and its report takes three seconds: the position
        is flat at the venue, whose positions come late too, and nothing is wrong."""
        for after in (500_000, 2_000_000, 4_000_000, 7_000_000):
            sim = SimExchange(told_bars(12, {1: 1}, sl=90.0), bar=BAR, faults=Faults(positions_lag="4s"))
            run = self.begin(guarded, sim)
            for _ in range(4):
                quiet(run.step)

            def filled(sim=sim):
                sim._report_latency = 3_000_000
                sim._fill(next(o for o in sim._orders.values() if o.order.type == "stop"), 90.0)
                sim._at(sim.now + 1_000_000, 3, ("drop",))
                sim._at(sim.now + 1_100_000, 3, ("back",))
            sim._on_filled, at = filled, T0 + 5 * QUARTER
            sim._on_back = lambda sim=sim: (setattr(sim, "connected", True), sim._out.append(Notice("reconnected", sim.now)))
            sim._orders.clear()
            sim._at(at + 5_000_000 + after, 3, ("filled",))
            quiet(run.until_end)
            self.assertEqual(sim._units["A"], 0)
            self.assertEqual(events_of(run.run_dir, "halt", "unprotected"), [], after)

    def test_a_cancel_that_comes_before_its_order(self):
        """Orders take three seconds and cancels none, so one of an order on its way does nothing. It is sent again:
        no second stop rests, nor one without a position."""
        class Quick(SimExchange):
            def cancel(self, order_id):
                self._call("cancel")
                self._on_cancel(order_id)
        sim = Quick(told_bars(12, {1: 1, 6: -1}, sl={0: 95.0, 6: 110.0}), bar=BAR, capabilities=Capabilities(amend=False),
                    faults=Faults(latency="3s"))
        run = self.begin(guarded, sim)
        for _ in range(3):
            quiet(run.step)
        x, desk = run._desk.of("A"), run._desk
        (w,) = desk._mine(x)
        desk.watch_at = None  # nothing else makes it look
        desk._replace(x, w.base, w, desk_module.replace(w.order, id=w.order.id.partition(".")[0] + ".9", price="94"))
        rest = []
        real = SimExchange._on_price
        with mock.patch.object(SimExchange, "_on_price", lambda sim_, *a: (rest.append(len(sim_._orders)), real(sim_, *a))):
            quiet(run.step)
        self.assertEqual(rest[1], 1)

    def test_a_stop_the_venue_has_no_more(self):
        """It is gone, or shrunk, and nothing tells of it. The next step finds that, and five seconds later the stop is
        placed again; if it isn't taken, the run says so and halts. Beside other positions the run can't tell a stop
        that filled, so it only says so. A strategy without a stop has none to miss."""
        class Forgets(SimExchange):
            takes = True

            def submit(self, order):
                super().submit(order)
                if not self.takes:
                    self._orders.pop(order.id, None)
        for left, how in ((None, ""), (30, ""), (None, "never"), (None, "shared"), (30, "shared")):
            sim = Forgets(told_bars(12, {1: 1}, sl=90.0), bar=BAR)
            if how == "shared":
                sim._units["A"], sim._price["A"] = Decimal(500), 100.0
            run = self.begin(guarded, sim, dedicated=how != "shared")
            for _ in range(5):
                quiet(run.step)
            (i, o), = sim._orders.items()
            if left is None:
                del sim._orders[i]
            else:
                o.left = Decimal(left)
            sim.takes = how != "never"
            with warnings.catch_warnings(record=True) as told_, self.assertRaisesRegex(
                    Halted, "the venue doesn't list one") if how == "never" else contextlib.nullcontext():
                warnings.simplefilter("always")
                run.until_end()
            self.assertEqual(sum("W0985" in str(w.message) for w in told_), {"": 0}.get(how, 1), (left, how))
            stops = [o.left for o in sim._orders.values()]
            if how == "":
                self.assertEqual(stops, [100])
            elif how == "never":
                self.assertEqual(sim._units["A"], 0)
            else:
                self.assertEqual(stops, [] if left is None else [30])
                self.assertEqual(len(events_of(run.run_dir, "untold")), 1)
        sim = SimExchange(told_bars(12, {1: 1}), bar=BAR)
        run = self.go(guarded, sim)
        self.assertEqual((sim._units["A"], sim._orders, events_of(run.run_dir, "unprotected", "halt")), (100, {}, []))

    def test_a_portfolio_at_a_venue_that_is_late(self):
        """Positions that come late, slow orders in pieces, lost connections and a halted instrument: a portfolio has no
        stops, so it misses none, and nothing of its own halts it."""
        @weir.portfolio(capital=100_000.0, cash_buffer=0.0, long_only=False)
        def turns(t: weir.Time, open: Price, close: Price) -> weir.Weights:
            h = weir.hour(t, "UTC")
            return weir.Weights(weir.where(h % 3 < 1, 0.3, weir.where(h % 3 < 2, -0.2, 0.0)),
                                rebalance=weir.minute(t, "UTC") == 0)
        sent = 0
        for seed in range(12):
            rng = random.Random(seed)
            sim = Rough(panel_bars(60, ("A", "B"), 5 + seed), bar=BAR, faults=Faults(
                seed=seed, positions_lag=rng.choice(["200ms", "4900ms"]), latency=rng.choice(["0s", "3s"]),
                report_latency=rng.choice(["0s", "5s"]), partial=rng.choice([0, 0.4]), disconnect=rng.choice([0, 0.05])))
            sim.rough, sim.bars = rng.choice([0, 1]), 0
            sim.plan(rng, 60)
            run = self.begin(turns, sim)
            quiet(run.until_end)
            sent += len(sim.received)
            self.assertEqual(events_of(run.run_dir, "halt", "unprotected", "untold"), [], seed)
        self.assertGreater(sent, 100)

    def test_a_halt_with_a_stop_for_a_part(self):
        """The venue has a stop for 30 of 100. A halt places one for the whole, then takes that one back; if the venue
        refuses, it says so with W0985 and closes the position. By hand, too, with a reversal decided and not sent."""
        for how in ("by hand", "asked"):
            for refuse in ([], ["stop"] * 9):
                sim = Pieces(told_bars(14, {1: 1}, sl=90.0), bar=BAR)
                run = self.begin(guarded, sim)
                for _ in range(5):
                    quiet(run.step)
                (o,) = sim._orders.values()
                o.left, sim.refuse = Decimal(30), refuse
                with warnings.catch_warnings(record=True) as told_:
                    warnings.simplefilter("always")
                    if how == "asked":
                        halting.ask(run.run_dir, False)
                        with self.assertRaises(Halted):
                            run.until_end()
                    else:
                        run.close()
                        halt(run.run_dir, broker=sim)
                said = [str(w.message) for w in told_ if "W0985" in str(w.message)]
                if refuse:
                    self.assertTrue(said)
                    self.assertEqual(sim._units["A"], 0)
                else:
                    self.assertEqual(([x.left for x in sim._orders.values()], said), ([100], []))
        sim, d = SimExchange(told_bars(14, {1: 1, 5: -1}, sl={0: 95.0, 5: 110.0}), bar=BAR), self.dir()
        self.dies_sending(turned, sim, d, "entry", 2)
        next(iter(sim._orders.values())).left = Decimal(30)
        quiet(halt, d, broker=sim)
        self.assertEqual([(o.order.type, o.left) for o in sim._orders.values()], [("stop", 100)])

    def test_a_stop_that_ended_while_the_run_was_away(self):
        """The runner is dead, and the stop is gone at the venue: nothing tells of it, or only much later. Sent again
        under its id it does nothing there. A halt by hand, a halt the next start finishes, and a run that goes on
        place another."""
        for word in (False, True):
            for how in ("by hand", "a halt of its own", "goes on"):
                for amend in (False, True):
                    sim = SimExchange(told_bars(14, {1: 1}, sl=90.0), bar=BAR, capabilities=Capabilities(amend=amend))
                    d, real = self.dir(), SimExchange._call

                    def call(sim_, name, *args, **kw):
                        if sim_.now >= T0 + 4.3 * QUARTER:
                            raise SimCrash
                        return real(sim_, name, *args, **kw)
                    with mock.patch.object(SimExchange, "_call", call), self.assertRaises(SimCrash):
                        self.go(guarded, sim, d)
                    (i,) = sim._orders
                    if word:
                        sim._report_latency = 3 * QUARTER
                        sim._end(sim._orders[i], "expire")
                    del sim._orders[i]
                    at = sim.now
                    if how == "by hand":
                        said = quiet(halt, d, broker=sim)
                        self.assertIn("open: 100.0 of A", said)
                    elif how == "a halt of its own":
                        halting.ask(d, False)
                        with self.assertRaises(Halted):
                            self.go(guarded, sim, d)
                    else:
                        real_submit, seen = SimExchange.submit, []

                        def submit(sim_, order):
                            real_submit(sim_, order)
                            seen.append((order.reason, order.id in sim_._orders, sim_.now))
                        with mock.patch.object(SimExchange, "submit", submit):
                            self.go(guarded, sim, d)
                        first = next(t for reason, there, t in seen if there)
                        self.assertLessEqual(first, at + 7_000_000)
                        self.assertEqual(events_of(d, "halt", "unprotected"), [])
                    with self.subTest(word=word, how=how, amend=amend):
                        self.assertEqual([(o.order.type, o.left) for o in sim._orders.values()], [("stop", 100)])
                        self.assertEqual(sim._units["A"], 100)

    def dies_sending(self, s, sim, d, reason, nth=1):
        real, n = SimExchange.submit, [0]

        def submit(self_, order):
            n[0] += order.reason == reason
            if order.reason == reason and n[0] == nth:
                raise SimCrash
            real(self_, order)
        with mock.patch.object(SimExchange, "submit", submit), self.assertRaises(SimCrash):
            self.go(s, sim, d)

    def test_whatever_happens(self):
        """At every moment a position that had a stop has one at the venue, or an order that closes it is under way; and
        there is never more of it than the strategy's size. By the venue's own list it is never short of its stop, or of
        a part of it, for more than five seconds, or the run says so with W0985; so with one that is closed before its
        stop was known. With slow orders, pieces, refusals,
        lost connections, kills, ordinary stops, an equity that can't be read, halted instruments, stops that expire,
        positions that come late, one instrument or two, and an account of its own or not. A run that halts, because
        the venue doesn't take the stop, leaves no position, or says that it does; it goes on from there."""
        looks, seen, ends = 0, set(), Counter()
        for seed in SEEDS:
            rng = random.Random(seed)
            n = 60
            go = {i: rng.choice((-1, 1)) for i in range(1, n) if rng.random() < 0.35}
            prices = {i: (100.0, 100.0 + rng.random() * 7, 100.0 - rng.random() * 7, 100.0) for i in range(n)}
            turns, rests = rng.random() < 0.7, rng.random() < 0.5
            dedicated, rough = rng.random() < 0.7, rng.random() < 0.7
            two = random.Random(seed + 5000)  # its own numbers, so the older cases stay as they are
            names, wild = ("A", "B")[:two.choice((1, 2))], two.choice((0.0, 0.5, 1.0))
            stopless = random.Random(seed + 9000).random() < 0.15  # with account rules, none of which gives a stop
            rules = {"account_rules": AccountRules("24/7", max_contracts=1000, max_trades_per_day=50), "bar": BAR
                     } if stopless and len(names) == 1 else {}

            @strategy(size=units(100), capital=100_000.0, name=f"any{seed}", **rules,
                      **({"sleeves": 2} if len(names) > 1 else {}))
            def goes(open: Price, high: Price, low: Price, close: Price, go: weir.Ratio, out: weir.Bool) -> Orders:
                more = {"when_in_position": "reverse"} if turns else {}
                if rests and not turns:
                    more["entry_type"] = weir.limit(close * (1.0 - go * 0.01))
                if not stopless:
                    more["stop"] = weir.from_entry(-0.04)
                return Orders(entry=go, exit=out, **more)
            faults = dict(seed=seed, latency=rng.choice(["0s", "3s", "20s", "40s", "11min"]),
                          report_latency=rng.choice(["0s", "0s", "5s", "50s"]), partial=rng.choice([0, 0.4]),
                          reject=rng.choice([0, 0.1]) if rough else 0, cancel=rng.choice([0, 0.05]) if rough else 0,
                          disconnect=rng.choice([0, 0.05]), positions_lag=rng.choice(["0s", "200ms", "4s"]))
            df = told_bars(n, go, out=[i for i in range(n) if rng.random() < 0.1], prices=prices)
            if len(names) > 1:
                more = {i: two.choice((-1, 1)) for i in range(1, n) if two.random() < 0.35}
                df = pd.concat([df, told_bars(n, more, out=[i for i in range(n) if two.random() < 0.1], prices={
                    i: (100.0, 100.0 + two.random() * 7, 100.0 - two.random() * 7, 100.0) for i in range(n)}).assign(
                        instrument="B")]).sort_index(kind="stable")
            sim = Rough(df, bar=BAR, faults=Faults(**faults), capabilities=Capabilities(amend=rng.random() < 0.5))
            sim.rough = wild
            sim.plan(two, n)
            sim.at, sim.bars = rng.randrange(n), rng.choice([0, 0.003, 2])
            sim.said = rng.choice(["nan", None])
            d, real_look, real_fill, kills = self.dir(), desk_module.Desk.look, SimExchange._fill, rng.randrange(3)
            stops, clear = rng.randrange(3), {}

            def fill(self_, o, raw):
                before = self_._units.get(o.order.instrument, 0)
                real_fill(self_, o, raw)
                after = self_._units[o.order.instrument]
                self.assertLessEqual(abs(after), 100, (seed, o.order))
                if o.order.reason in ("sync", "stop", "exit"):
                    self.assertGreaterEqual(before * after, 0, (seed, o.order))

            third = random.Random(seed + 7000)
            bare, levelless = {}, {}  # instrument -> since when, and for the first the step then

            def covered(desk, x):
                """Whether the venue's stops cover what is held. The time counts from when the run could know: it was
                told, or a step came since."""
                held, side = sim._units.get(x.name, Decimal(0)), 1 if x.book > 0 else -1
                since = [e.time_us for e in sim.executed if e.instrument == x.name and e.time_us < x.end]
                before = x.then() * side > 0 and since  # it was there as the latest step came
                if stopless or not (before and x.guard is None and held * side > 0 and not x.flat(x.book) and any(
                        o.type == "market" and o.reduce_only for o in desk._wanted(x))):
                    levelless.pop(x.name, None)
                elif x.unknown != 0:  # it has no stop, as nobody knows its level, and that wasn't said
                    ends["no level"] += 1
                    at = levelless.setdefault(x.name, sim.now)
                    self.assertLessEqual(sim.now - at, 6_000_000, (seed, x, sim.now))
                lacks = not x.flat(x.book) and x.guard is not None and any(
                    o.type == "stop" for o in desk._wanted(x)) and min(abs(x.book), held * side) > sim.cover(x.name)
                if not lacks or set(desk._doubts(x)) & desk.told_of:  # beside others it can't tell, and said so
                    bare.pop(x.name, None)
                    return
                known, t = bare.get(x.name, (None, x.t))
                if known is None and (t != x.t or desk._there(x) < abs(x.book)):
                    known = sim.now
                bare[x.name] = known, t
                ends["bare"] += 1
                most = 11_000_000 if x.mended and desk._doubts(x) else 6_000_000  # the new one may have filled at once
                self.assertLessEqual(sim.now - (known or sim.now), most, (seed, x, sim.now))

            def look(desk):
                nonlocal looks
                real_look(desk)
                if desk.behind or desk.again or not sim.connected:
                    bare.clear()
                    levelless.clear()
                    return  # nothing can be sent
                for x in desk.instruments.values():
                    covered(desk, x)
                for x in desk.instruments.values():
                    had = x.guard is not None or any(o["type"] == "stop" and o["reason"] == "stop" for o in x.wants)
                    if x.flat(x.book) or not had:
                        continue
                    looks += 1
                    mine = [o for i, o in desk.open.items() if o.instrument == x.name and i not in desk.cancelled]
                    away = [o for o in mine if (o.side == "sell") == (x.book > 0)]
                    state = "stop" if any(o.type == "stop" for o in away) else "closing" if any(
                        o.type == "market" and o.reduce_only for o in away) else "refused" if (
                            x.naked or x.lacking is not None) else "no level" if (  # `covered` sees that it is said
                                x.guard is None and x.unknown is not None) else None
                    seen.add(state)
                    self.assertIsNotNone(state, (seed, desk.run._time(), x))
            def closed(said):
                """A halt leaves no position open whose stop nobody knows."""
                if not stopless and "connected" not in said:
                    self.assertNotRegex(said, r"(^|[^L] )open: [^;]*WITHOUT A STOP", seed)
                ends["unkept"] += sum("HAS NO STOP YET" in e["detail"] for e in events_of(d, "unprotected"))
            limits = Limits(max_loss=0.5)
            with mock.patch.object(SimExchange, "_fill", fill), mock.patch.object(desk_module.Desk, "look", look):
                while True:
                    sim.faults = Faults(**faults, crash=sim._calls + rng.randint(20, 200) if kills else None)
                    try:
                        bare.clear()  # a new run finds out for itself
                        levelless.clear()
                        run = self.begin(goes, sim, d, limits=limits, dedicated=dedicated, **clear)
                        clear = {}
                        if not stops:
                            quiet(run.until_end)
                            break
                        for _ in range(rng.randint(3, 25)):
                            quiet(run.step)
                        if third.random() < 0.6:  # until an entry is on its way, and then the operator halts
                            for _ in range(12):
                                if any(not o.reduce_only for o in run._desk.open.values()):
                                    halting.ask(d, False)
                                    ends["asked"] += 1
                                quiet(run.step)
                        run.close()
                        stops -= 1
                        ends["stop"] += 1
                        left = [i for i, o in sim._orders.items() if not o.order.reduce_only and o.order.type == "limit"]
                        said = " ".join(e["detail"] for e in events_of(d, "still_working"))
                        self.assertTrue(all(i in said for i in left), (seed, left, said))
                    except SimCrash:  # also between writing an order down and sending it
                        kills -= 1
                        if rng.random() < 0.5:
                            sim.pass_time(rng.choice(["20s", "2min", "40min"]))
                        if rng.random() < 0.4 and os.path.exists(os.path.join(d, "run.toml")) and events_of(d, "start"):
                            sim.faults, flatten = Faults(**faults), rng.random() < 0.5
                            said = quiet(halt, d, flatten=flatten, broker=sim)
                            closed(said)
                            clear = {"clear_halt": True}
                            ends["by hand"] += 1
                            if any(abs(q) > sim.cover(i) for i, q in sim._units.items()) and not faults["reject"]:
                                self.assertRegex(said, "A STOP|on its way closes|the book is flat|COULDN'T BE CANCELLED",
                                                     (seed, said))
                    except Refused as e:
                        self.assertIn("is halted", str(e), seed)
                        clear = {"clear_halt": True}
                    except Halted as e:
                        self.assertRegex(str(e), "unprotected|operator", seed)  # nobody else trades on it
                        self.assertTrue("operator" in str(e) or faults["reject"] or faults["cancel"] or wild, (seed, str(e)))  # it did nothing
                        ends["halt"] += 1
                        closed(str(e))
                        clear = {"clear_halt": True}
                        last = events_of(d, "halt", "flatten", "halted", "notice")
                        last = last[max(k for k, e in enumerate(last) if e["event"] == "halt"):]
                        what = {e["instrument"] for e in last if e["event"] == "flatten"}
                        if any(abs(q) > sim.cover(i) for i, q in sim._units.items()):
                            self.assertRegex(str(e), "A STOP|on its way closes|the book is flat|STILL OPEN|"
                                                     "COULDN'T BE CANCELLED", seed)  # it isn't over then
                        if any(q and i in what for i, q in sim._units.items()):
                            ends["open"] += 1
                            events = " ".join(x["detail"] for x in events_of(d, "halted", "notice", "differs"))
                            self.assertRegex(events, "STILL OPEN|THE VENUE HOLDS", seed)
                        if any(map(sim.closed, names)):  # nobody goes on while the venue is
                            sim.pass_time("40min")
            quiet(replay, d, goes)
            if stopless:
                self.assertEqual(events_of(d, "unprotected"), [], seed)
                ends["stopless"] += 1
            ends["healthy"] += not (faults["reject"] or faults["cancel"] or wild)
        self.assertGreater(looks, 1000)
        self.assertLessEqual({"stop", "closing"}, seen)
        self.assertGreater(min(ends["stop"], ends["halt"], ends["by hand"], ends["no level"], ends["stopless"], ends["healthy"],
                               ends["unkept"]), 3, ends)

    def test_whatever_happens_finds_faults(self):
        """Each of the rules, left out, is found."""
        desk, module = desk_module.Desk, sys.modules[__name__]

        def none_open(self_, x):
            return []

        def only_working(self_, x):
            return [w.order.id for w in self_._mine(x) if not w.order.reduce_only]
        for name, change in (("_kept", none_open), ("_pending", none_open), ("_pending", only_working),
                             ("_bared", lambda self_, x: ""), ("_short", lambda self_, x: False),
                             ("_levelless", lambda self_, x: None), ("_unkept", lambda self_, x: False)):
            test = OrderStates("test_a_reversal_out_of_time_whose_close_is_refused" if name == "_kept" else
                               "test_whatever_happens")
            with self.subTest(name), mock.patch.object(desk, name, change), mock.patch.object(
                    module, "SEEDS", range(50)):
                result = unittest.TestResult()
                test.run(result)
                self.assertTrue(result.failures or result.errors, "not caught")


@strategy(size=units(10), capital=100_000.0, capacity=weir.Capacity(0.1))
def capped(open: Price, high: Price, low: Price, close: Price, volume: weir.Volume, go: weir.Ratio) -> Orders:
    return Orders(entry=go, when_in_position="reverse", stop=weir.from_entry(-0.5))


def compared(seed):
    """A random program with a volume cap, an account rule or margin, its bars, and its features: ``(program, bars,
    {feature})``. ``certain``: nothing in it depends on what only the fill bar knows."""
    rng = random.Random(seed)
    what = rng.choice(["cap", "cap", "rule", "plain"])
    kind, bracket = rng.choice(["market", "market", "limit", "stop"]), rng.choice(["none", "stop", "target", "both"])
    if what == "cap" and rng.random() < 0.4:  # at the open only, within a volume that is known
        kind, bracket = "market", "none"
    turns, more, has, capital = kind == "market" and rng.random() < 0.6, {}, set(), 100_000.0
    if what == "cap":
        more["capacity"] = weir.Capacity(0.1)
    elif what == "rule":
        rule = rng.choice([dict(daily_loss=DailyLoss(25)), dict(daily_loss=DailyLoss(25, basis="realized")), dict(
            max_drawdown=MaxDrawdown(60)), dict(max_contracts=5), dict(max_trades_per_day=3), dict(target=40)])
        more.update(account_rules=AccountRules("24/7", **rule), bar=BAR)
        has |= {*rule, "realized"} if "realized" in repr(rule) else {*rule}
    if rng.random() < 0.3:
        more["margin"], capital = weir.Margin(0.5, 0.3, 1.0), rng.choice([350.0, 450.0, 520.0, 1500.0])
        has.add("margin")
    has |= {what, *(("turns",) if turns else ())}
    if "margin" not in has and not (what == "cap" and (kind != "market" or bracket != "none")):
        has.add("certain")

    @strategy(size=units(10), capital=capital, name=f"compared{seed}", **more)
    def s(open: Price, high: Price, low: Price, close: Price, volume: weir.Volume, go: weir.Ratio,
          out: weir.Bool) -> Orders:
        kw = {"when_in_position": "reverse"} if turns else {}
        if bracket in ("stop", "both"):
            kw["stop"] = weir.from_entry(-0.02)
        if bracket in ("target", "both"):
            kw["target"] = weir.from_entry(0.02)
        if kind == "limit":
            kw["entry_type"] = weir.limit(close * (1.0 - go * 0.004))
        elif kind == "stop":
            kw["entry_type"] = weir.stop(close * (1.0 + go * 0.004))
        return Orders(entry=go, exit=out, **kw)
    n, last, prices = 120, 100.0, {}
    for i in range(n):
        o = last * (1 + rng.gauss(0, 0.001))
        last = o * (1 + rng.gauss(0, 0.008))
        prices[i] = o, max(o, last) * (1 + abs(rng.gauss(0, 0.005))), min(o, last) * (1 - abs(rng.gauss(0, 0.005))), last
    df = told_bars(n, {i: rng.choice((-1, 1)) for i in range(3, n) if rng.random() < 0.3}, prices=prices,
                   out=[i for i in range(n) if rng.random() < 0.1])
    df["volume"] = [float(rng.choice((20, 45, 63, 90, 100, 150, 1000, 1000, 1000))) for _ in range(n)]
    return s, df, has


class NoFaults(Safety):
    """With every fault off, what the venue fills is the backtest's, order by order; or the program is refused; or a
    thing that only the fill bar knows made them differ, and the record says so."""

    def differ(self, d) -> list:
        want, got = by_order(steps_of(d, "fill")), by_order(fills_of(d))
        return [k for k in {*want, *got} if k not in want or k not in got or want[k][1:] != got[k][1:]
                or abs(want[k][0] - got[k][0]) > Decimal("1e-9")]

    def test_a_reversal_within_the_volume(self):
        """What closes and what opens share one cap: below the position held, equal to it, and above. Also when the run
        is killed at any call around it."""
        for volume, after in ((90, 1.0), (63, 3.7), (40, 6.0), (100, 0.0), (120, -2.0), (150, -5.0), (10_000, -10.0)):
            df = told_bars(10, {1: 1, 4: -1}).assign(volume=1000.0)
            df.iloc[4, df.columns.get_loc("volume")] = float(volume)
            whole = SimExchange(df, bar=BAR)
            run = self.go(capped, whole)
            self.assertEqual(self.differ(run.run_dir), [], volume)
            at = T0 + 6 * QUARTER
            held = sum(Decimal(x.qty) * (1 if x.side == "buy" else -1) for x in whole.executed if x.time_us < at)
            self.assertAlmostEqual(float(held), after, 9, volume)
            self.assertEqual(events_of(run.run_dir, "apart", "partial"), [])
            for k in range(1, whole._calls, 3):
                sim, d = SimExchange(df, bar=BAR, faults=Faults(crash=k)), self.dir()
                with contextlib.suppress(SimCrash):
                    self.go(capped, sim, d)
                sim.faults = Faults()
                self.go(capped, sim, d)
                with self.subTest(volume=volume, k=k):
                    self.assertEqual([(x.time_us, x.side, Decimal(x.qty)) for x in sim.executed],
                                     [(x.time_us, x.side, Decimal(x.qty)) for x in whole.executed])

    def test_nothing_is_sent_for_no_volume(self):
        """An exit or a reversal decided on a bar without volume: the cap is zero, and the strategy holds on for a bar.
        Nothing is sent, so a venue that refuses what it can't do has nothing to refuse, and the stop stays."""
        class Strict(SimExchange):
            def _on_arrive(self, o):
                if o.left <= 0:
                    return self._end(o, "reject", "no quantity")
                return super()._on_arrive(o)

        @strategy(size=units(10), capital=100_000.0, capacity=weir.Capacity(0.1))
        def leaves(open: Price, high: Price, low: Price, close: Price, volume: weir.Volume, go: weir.Ratio) -> Orders:
            return Orders(entry=go > 0.0, exit=go < 0.0, stop=weir.from_entry(-0.5))
        for s in (capped, leaves):
            for engine in ("python", "rust"):
                df = told_bars(12, {1: 1, 4: -1}).assign(volume=1000.0)
                df.iloc[4, df.columns.get_loc("volume")] = 0.0
                sim = Strict(df, bar=BAR)
                run, bare = self.begin(s, sim, engine=engine), None
                for _ in range(3):
                    quiet(run.step)
                bare = self.bare(run, sim)
                with self.subTest(s=s.name, engine=engine):
                    self.assertEqual([o for o in sim.received if Decimal(o.qty) <= 0], [])
                    self.assertEqual((self.differ(run.run_dir), events_of(run.run_dir, "apart", "partial")), ([], []))
                    self.assertEqual([t for t in bare if T0 + 3 * QUARTER < t < T0 + 6 * QUARTER], [])

    def test_the_venue_is_the_backtest_or_says_so(self):
        seen = Counter()
        for seed in range(250):
            s, df, has = compared(seed)
            sim, d = SimExchange(df, bar=BAR), self.dir()
            refused = has & {"max_contracts", "max_drawdown"} or "daily_loss" in has and (
                "realized" not in has or "turns" in has)
            with self.subTest(seed=seed, has=has):
                if refused:
                    with self.assertRaisesRegex(Refused, "max_contracts=|daily_loss=|max_drawdown="):
                        self.go(s, sim, d)
                    self.assertEqual(sim.received, [])
                    seen["refused"] += 1
                    continue
                self.go(s, sim, d)
                told_ = events_of(d, "apart", "partial")
                if "certain" in has:
                    self.assertEqual((self.differ(d), told_, events_of(d, "halt", "unprotected")), ([], [], []))
                    seen[next(iter(has & {"cap", "rule", "plain"}))] += 1
                else:
                    self.assertFalse(self.differ(d) and not told_)
                    seen["told" if told_ else "not certain, and the same"] += 1
        self.assertGreater(min(seen[k] for k in ("refused", "cap", "rule", "plain", "told")), 10, seen)

    def test_a_book_that_holds_less_is_told(self):
        """Once for each difference: an entry of which 60 of 100 filled."""
        sim = Pieces(told_bars(14, {1: 1}, sl=90.0), bar=BAR, pieces={"entry": [60]}, wait=1000)
        run = self.go(guarded, sim)
        self.assertEqual([e["detail"] for e in events_of(run.run_dir, "partial")], ["the model holds 100.0 and the book 60"])
        self.assertEqual(events_of(run.run_dir, "apart"), [])


class Choices(Safety):
    """The owner's decisions of 31 December 2026 (design 0034, §15)."""

    def warned(self, fn, *args, **kw):
        with warnings.catch_warnings(record=True) as told_:
            warnings.simplefilter("always")
            try:
                fn(*args, **kw)
            except (Halted, Refused):
                pass
        return [str(w.message)[:5] for w in told_ if str(w.message).startswith("W09")]

    def test_what_closes_is_never_blocked(self):
        """B's entry reaches the limit on the bar that A's exit is decided on: B isn't bought, and A is sold."""
        sim, d = SimExchange(two_bars(out=(6,)), bar=BAR), self.dir()
        self.halted(pair, sim, "max_order_notional: the entry order of B", d, broker=sim,
                    limits=Limits(max_order_notional=15_000))
        self.assertEqual([(o.reason, o.instrument) for o in sim.received], [("entry", "A"), ("stop", "A"), ("exit", "A")])
        sim.pass_time("20min")
        self.assertEqual({i: q for i, q in sim._units.items() if q}, {})
        quiet(replay, d, pair)

        @weir.portfolio(capital=100_000.0, cash_buffer=0.0, long_only=False)
        def turns(t: weir.Time, open: Price, close: Price) -> weir.Weights:
            h = weir.hour(t, "UTC")
            return weir.Weights(weir.where(h < 1, 0.3, weir.where(h < 2, 0.1, weir.where(h < 3, -0.2, 0.0))),
                                rebalance=weir.minute(t, "UTC") == 0)
        df = panel_bars(20, "A", 5).assign(open=100.0, high=100.0, low=100.0, close=100.0)
        for most, halts in ((300.5, 0), (299.0, 1), (200.5, 1)):  # buy 300, sell 200, sell 300 (100 and 200), buy 200
            found = Limits(max_order=most).check(quiet(turns.backtest, df.set_index("instrument", append=True)))
            self.assertEqual(len(found), halts, most)
        found = Limits(max_order=250.0).check(quiet(turns.backtest, df.set_index("instrument", append=True)))
        self.assertIn("is 300.0", found[0].detail)
        sim = SimExchange(df, bar=BAR)
        self.go(turns, sim, limits=Limits(max_order=300.5))
        self.assertEqual([(o.side, round(float(o.qty)), o.reduce_only) for o in sim.received][1:4], [
            ("sell", 200, True), ("sell", 100, True), ("sell", 200, False)])

    def test_losses_count_from_the_start_and_paper_says_nothing(self):
        _, d = self.halted(told, falling(), "max_loss", limits=Limits(max_loss=250.0))
        self.halted(told, falling(), "below the 100000.0 that the run began with", d, clear_halt=True)
        self.assertEqual(self.warned(self.run_it, told, falling(), bar=BAR), [])

    def test_only_the_position_without_a_stop_is_closed(self):
        """A's stop is refused, twice: A is closed, B keeps its position and its stop. Killed at any call, too."""
        class NoStop(SimExchange):
            def _on_arrive(self, o):
                if (o.order.reason, o.order.instrument) == ("stop", "A") and self.now > T0 + 8 * QUARTER:
                    return self._end(o, "reject", "no")
                return super()._on_arrive(o)
        df = pd.concat([told_bars(12, {5: 1}, sl=90.0), told_bars(12, {1: 1}, sl=90.0).assign(instrument="B"),
                        ]).sort_index(kind="stable")
        df.loc[df["instrument"] == "A", "go"] = [float(i == 7) for i in range(12)]
        whole = NoStop(df, bar=BAR)
        self.halted(pair, whole, "unprotected", broker=whole)
        for k in range(whole._calls - 30, whole._calls + 1):
            sim, d = NoStop(df, bar=BAR), self.dir()
            sim.faults = Faults(crash=k)
            with contextlib.suppress(SimCrash, Halted):
                self.go(pair, sim, d)
            with contextlib.suppress(Halted, Refused):
                self.go(pair, sim, d)
            with self.subTest(k=k):
                self.assertEqual({i: q for i, q in sim._units.items() if q}, {"B": 100})
                self.assertEqual([(o.order.instrument, o.order.reason) for o in sim._orders.values()], [("B", "stop")])
                self.assertTrue(events_of(d, "halt"))

    def test_a_venue_that_refuses_to_close_too(self):
        """The new stop and every closing order are refused. The stop there was is put back, or was never away; nothing
        is ever opened the other way; the halt isn't over, and the next start goes on with it."""
        for amend in (False, True):
            sim, d = Pieces(told_bars(14, {1: 1}, sl={0: 90.0, 5: 92.0}), bar=BAR, capabilities=Capabilities(
                amend=amend)), self.dir()
            run = self.begin(guarded, sim, d)
            for _ in range(5):
                quiet(run.step)
            sim.refuse = ["stop"] + ["sync"] * 30
            if amend:  # the venue drops it as it is changed
                sim.amend = lambda i, **kw: sim._on_cancel(i, "no")
            with self.assertRaisesRegex(Halted, "STILL OPEN: 100.0 of A, with its stop at the venue"):
                quiet(run.until_end)
            self.assertEqual([(o.order.reason, float(o.price)) for o in sim._orders.values()], [("stop", 92.0 if amend else 90.0)])
            self.assertEqual(sim._units["A"], 100)
            sim.refuse = []
            with self.assertRaisesRegex(Refused, "is halted"):
                self.go(guarded, sim, d)
            self.assertEqual((sim._units["A"], sim._orders), (0, {}))

    def test_a_doubtful_halt_closes_nothing(self):
        """A report that can't be true, or somebody else on the account: the stops stay, also where one is missing."""
        for how in ("report", "account"):
            sim = SimExchange(told_bars(14, {1: 1}, sl=90.0), bar=BAR)
            run = self.begin(guarded, sim)
            for _ in range(5):
                quiet(run.step)
            if how == "report":
                sim._out.append(desk_module.replace(sim.executed[0], exec_id="x9", qty="nan"))
            else:
                sim._units["A"] += 7
            with self.assertRaisesRegex(Halted, "executions" if how == "report" else "divergence"):
                quiet(run.until_end)
            self.assertEqual([o.order.reason for o in sim._orders.values()], ["stop"])
            self.assertGreaterEqual(sim._units["A"], 100)
            self.assertEqual(events_of(run.run_dir, "flatten"), [])

    def test_the_start_beside_something_else(self):
        for what in ("position", "order"):
            for again in (False, True):
                sim, d = SimExchange(told_bars(20, {1: 1}, sl=90.0), bar=BAR), self.dir()
                if again:
                    run = self.begin(guarded, sim, d)
                    for _ in range(5):
                        quiet(run.step)
                    run.close()
                sim._price["A"] = 100.0
                if what == "position":
                    sim._units["A"] = sim._units.get("A", Decimal(0)) + 5
                else:
                    sim._orders["mine"] = weir.run.sim._Resting(weir.run.Order("mine", "A", "buy", "5", "limit", "50",
                                                                               "gtc"))
                n = len(sim.received)
                with self.assertRaisesRegex(Refused, "holds (10)?5(.0)? of A, and this run" if what == "position" else
                                            "the order mine in A, which isn't this run's"):
                    self.go(guarded, sim, d)
                self.assertEqual(len(sim.received), n)
                self.assertEqual(os.path.exists(os.path.join(d, "run.toml")), again)
        sim = SimExchange(told_bars(20, {1: 1}, sl=90.0), bar=BAR)  # another instrument is another run's
        sim._units["ZZ"], sim._price["ZZ"] = Decimal(5), 100.0
        run = self.go(guarded, sim)
        with open(os.path.join(run.run_dir, "run.toml")) as f:
            self.assertIn("dedicated = true", f.read())
        sim = SimExchange(told_bars(20, {1: 1}, sl=90.0), bar=BAR)
        sim._units["A"], sim._price["A"] = Decimal(5), 100.0
        self.go(guarded, sim, dedicated=False)
        self.assertEqual([o.reason for o in sim.received], ["entry", "stop"])

    def test_the_warnings(self):
        """W0986 where the venue and the record differ at the end; W0985 is in ``test_a_stop_the_venue_keeps_ending``."""
        for extra in (0, 7):
            sim = SimExchange(told_bars(14, {1: 1}, sl=90.0), bar=BAR)
            run = self.begin(guarded, sim, dedicated=False)
            for _ in range(5):
                quiet(run.step)
            sim._units["A"] += extra
            self.assertEqual(self.warned(run.close), ["W0986"] * bool(extra))
        for code in ("W0985", "W0986"):
            self.assertIn("Runtime warning", weir.diagnostics.EXPLANATIONS[code])

    def test_a_reversal_an_earlier_version_sent_as_one(self):
        """The record of a run that was stopped as its reversal was on its way, in one order. It isn't sent again in
        two."""
        for filled in (False, True):
            sim, d = SimExchange(told_bars(14, {1: 1, 5: -1}, sl={0: 95.0, 5: 110.0}), bar=BAR), self.dir()
            real = desk_module.Desk._wanted

            def one(desk, x):
                out = real(desk, x)
                halves = [o for o in out if o.reason == "entry"]
                return out if len(halves) < 2 else [desk_module.replace(halves[0], qty="200", reduce_only=False)]
            with mock.patch.object(desk_module.Desk, "_wanted", one):
                run = self.begin(turned, sim, d)
                for _ in range(6 + filled):
                    quiet(run.step)
                run._abandon()
            self.assertEqual(Decimal(sim.received[2].qty), 200)
            self.go(turned, sim, d)
            self.assertEqual(sim._units["A"], -100)
            self.assertEqual([o.reason for o in sim.received].count("entry"), 2)


class Limited(Safety):
    def test_a_warm_up_that_ends_without_a_close(self):
        """The loss counts from the last equity there was, on paper, at a broker, after a restart and in a replay."""
        df = falling(16)
        df.iloc[4, :4] = np.nan
        df.iloc[4, 0] = 96.0
        warm, rest = df.iloc[:5], df.iloc[5:]
        want = None
        for how in ("paper", "again", "sim"):
            d, limits = self.dir(), Limits(max_loss=250.0)
            if how == "sim":
                sim = SimExchange(rest, bar=BAR)
                self.halted(told, sim, "max_loss", d, broker=sim, warmup=warm, limits=limits)
            else:
                if how == "again":
                    run = quiet(lambda: Runner(told, bars=weir.run.CsvBars(rest.iloc[:1]), run_dir=d, bar=BAR, warmup=warm, limits=limits))
                    self.assertEqual(run.start_equity, 99_850.0)
                    quiet(run.until_end)
                self.halted(told, rest, "max_loss", d, limits=limits, **({} if how == "again" else {"warmup": warm}))
            at = [(e["t"], e["detail"]) for e in events_of(d, "halt")]
            self.assertIn("below the 99850.0", at[0][1])
            want = want or at
            self.assertEqual(at, want, how)
            quiet(replay, d, told)

    def test_a_restart_counts_from_the_end_of_the_warm_up(self):
        """The warm-up lost 250. That isn't the run's loss, before a restart or after it."""
        df = falling(30)
        df.iloc[8:, :4] = [92.0, 92.5, 91.5, 92.0]
        warm, rest = df.iloc[:10], df.iloc[10:]
        for cut in (0, 3):
            d = self.dir()
            for part in ((rest.iloc[:cut], rest) if cut else (rest,)):
                quiet(lambda: Runner(told, bars=weir.run.CsvBars(part), run_dir=d, bar=BAR, limits=Limits(
                    max_loss=300.0, max_session_loss=300.0), **({"warmup": warm} if part is not rest or not cut
                                                                else {})).until_end())
            self.assertEqual(events_of(d, "halt"), [])
            quiet(replay, d, told)

    def test_a_step_that_cannot_be_checked_is_told(self):
        df = falling(12)
        df.iloc[5:7, 1:4] = np.nan
        run = self.run_it(told, df, bar=BAR, limits=Limits(max_loss=0.9))
        self.assertEqual([int(e["t"]) for e in events_of(run.run_dir, "unchecked")], [T0 + 5 * QUARTER])
        run = self.run_it(told, df, bar=BAR, limits=Limits(max_order=1000))
        self.assertEqual(events_of(run.run_dir, "unchecked"), [])

    def test_an_entry_that_rests_while_the_equity_is_unknown(self):
        """It is cancelled, and placed again once the loss limits can be checked."""
        @strategy(size=units(10))
        def rests(open: Price, high: Price, low: Price, close: Price, go: weir.Ratio) -> Orders:
            return Orders(entry=go, entry_type=weir.limit(95.0))
        low = {7: (100.0, 101.0, 94.0, 100.0)}
        for bars, filled in ((100, 0), (2, 1)):  # at first the bar that would fill it, then a later one
            sim = Blind(told_bars(14, {2: 1}, prices=low if bars > 2 else {11: low[7]}), bar=BAR)
            sim.at, sim.bars = 6, bars
            self.go(rests, sim, limits=Limits(max_loss=0.5))
            self.assertEqual(len(sim.executed), filled)
            self.assertFalse([x for x in sim.executed if x.time_us < T0 + 11 * QUARTER])
            self.assertEqual(len(sim._orders), 0)

    def test_a_split_and_a_dividend(self):
        """A split is no loss and changes what an order is worth; a dividend's fall is one, as in the backtest."""
        @strategy(size=units(100), capital=100_000.0, splits=True)
        def holds(open: Price, high: Price, low: Price, close: Price, go: weir.Ratio, out: weir.Bool) -> Orders:
            return Orders(entry=go, exit=out)
        half = {i: (50.0, 50.5, 49.5, 50.0) for i in range(5, 14)}
        df = told_bars(14, {1: 1, 9: 1}, out=[7], prices=half)
        df["_split"] = [2.0 if i == 5 else 1.0 for i in range(14)]
        limits = Limits(max_loss=60.0, max_session_loss=60.0, max_order=200, max_order_notional=10_000)
        run = self.run_it(holds, df, bar=BAR, limits=limits)  # sold as 200 at 50: 10,000 as before
        self.assertEqual((len(run.equity), events_of(run.run_dir, "halt")), (14, []))
        quiet(replay, run.run_dir, holds)
        self.run_it(holds, df, bar=BAR, limits=Limits(max_order=100))  # the exit of 200 opens nothing
        fall = told_bars(14, {1: 1}, prices={i: (99.0, 99.5, 98.5, 99.0) for i in range(5, 14)})  # 1 a share is paid
        _, d = self.halted(told, fall, "max_loss", limits=Limits(max_loss=100.0))
        res = quiet(told.backtest, fall.drop(columns="instrument"))
        self.assertEqual([x.t.value // 1000 for x in Limits(max_loss=100.0).check(res)],
                         [int(events_of(d, "halt")[0]["t"])])


class TheAccount(Safety):
    def test_a_dedicated_account_with_something_else_on_it(self):
        for inst, q in (("A", 7), ("A", -300)):
            for held in (False, True):
                sim = SimExchange(told_bars(14, {1: 1} if held else {8: 1}, sl=90.0), bar=BAR)
                run = self.begin(guarded, sim, dedicated=True)
                for _ in range(5):
                    quiet(run.step)
                sim._units[inst] = sim._units.get(inst, Decimal(0)) + q
                sim._price[inst] = 100.0
                n = len(sim.received)
                with self.assertRaisesRegex(Halted, f"divergence: the account holds -?[0-9.]+ of {inst} .*something "
                                                    "else trades on it"):
                    quiet(run.until_end)
                self.assertEqual(len(sim.received), n)

    def test_somebody_who_buys_a_little_at_every_bar(self):
        """An entry of the run's own rests, which could explain it, and the difference is another at every step."""
        @strategy(size=units(100))
        def rests(open: Price, high: Price, low: Price, close: Price, go: weir.Ratio) -> Orders:
            return Orders(entry=go, entry_type=weir.limit(90.0))
        sim = SimExchange(told_bars(20, {2: 1}), bar=BAR)
        run = self.begin(rests, sim, dedicated=True)
        for _ in range(4):
            quiet(run.step)
        sim._price["A"] = 100.0
        with self.assertRaisesRegex(Halted, "the account holds 5 of A and this run's book 0"):
            for n in range(1, 14):
                sim._units["A"] = sim._units.get("A", Decimal(0)) + 5
                quiet(run.step)
        self.assertEqual(n, 2)

    def shared(self, bars, **kw):
        """An exchange on whose account others hold 500 of A."""
        cls = kw.pop("cls", SimExchange)
        sim = cls(bars, bar=BAR, **kw)
        sim._units["A"], sim._price["A"] = Decimal(500), 100.0
        return sim

    def test_a_stop_put_back_beside_others(self):
        """The reversal's orders take ten minutes. The old stop is the only one, so what it can sell twice is what the
        run held."""
        sim = self.shared(told_bars(16, {1: 1, 5: -1}, sl={0: 95.0, 5: 110.0}, prices=LOW))
        run = self.begin(turned, sim, dedicated=False)
        for _ in range(5):
            quiet(run.step)
        sim._latency, real, seen = 600_000_000, SimExchange.submit, []

        def submit(self_, order):
            seen.append((order.reason, [i for i, o in self_._orders.items() if o.order.type == "stop"]))
            real(self_, order)
        with mock.patch.object(SimExchange, "submit", submit):
            for _ in range(3):
                quiet(run.step)
        self.assertEqual(seen[0][0], "entry")
        self.assertFalse([1 for reason, stops in seen if reason == "stop" and stops], seen)
        sold = sum(Decimal(x.qty) for x in sim.executed if x.side == "sell")
        self.assertLessEqual(sold, 300)  # the close, the old stop and the new side: reduce-only is the whole account's

    def test_a_lost_report_beside_others(self):
        """The end of an order is never told. An entry's: nothing opens any more, and the record says so at once. A
        stop's: once flat the run goes on."""
        class Loses(SimExchange):
            lose = ""

            def _end(self, o, kind, note=""):
                if o.order.reason != self.lose:
                    super()._end(o, kind, note)

        @strategy(size=units(100), capital=100_000.0)
        def rests(open: Price, high: Price, low: Price, close: Price, go: weir.Ratio, sl: Price) -> Orders:
            return Orders(entry=go, entry_type=weir.limit(sl))
        for others in (True, False):
            df = told_bars(20, {2: 1}, sl={0: 90.0})
            df["go"] = [float(2 <= i < 5 or i >= 9) for i in range(20)]
            sim = self.shared(df, cls=Loses) if others else Loses(df, bar=BAR)
            sim.lose = "entry"
            blind = mock.patch.object(desk_module.Desk, "_check_equity", lambda desk: setattr(
                desk, "unchecked", T0 + 5 * QUARTER <= sim.now < T0 + 7 * QUARTER))
            with blind:
                run = self.go(rests, sim, dedicated=not others)
            told_ = events_of(run.run_dir, "untold")
            self.assertEqual(len(told_), others)
            self.assertEqual(len(sim.received), 1 if others else 2)
            if others:
                self.assertIn("NOTHING NEW IS OPENED IN A, until the venue says how the entry order", told_[0]["detail"])
            sim = self.shared(told_bars(24, {1: 1, 12: 1}, out=[5, 16], sl=90.0), cls=Loses) if others else Loses(
                told_bars(24, {1: 1, 12: 1}, out=[5, 16], sl=90.0), bar=BAR)
            sim.lose = "stop"
            run = self.go(guarded, sim, dedicated=not others)
            self.assertEqual([o.reason for o in sim.received], ["entry", "stop", "exit"] * 2)

    def test_a_late_report_is_not_somebody_else(self):
        """The stop filled and its report comes a minute late: no halt. One that never comes halts the next step."""
        for late, halts in (("16min", False), ("3h", True)):
            sim = SimExchange(told_bars(16, {1: 1}, out=[12], sl=95.0, prices={
                6: (100.0, 101.0, 90.0, 92.0)}), bar=BAR)
            run = self.begin(guarded, sim, dedicated=True)
            for _ in range(5):
                quiet(run.step)
            sim._report_latency = weir.durations.parse(late)
            with self.assertRaisesRegex(Halted, "divergence") if halts else contextlib.nullcontext():
                quiet(run.until_end)

    def test_a_late_report_just_before_a_step(self):
        """The stop fills a second before a step, its report takes five, and the run looks at the venue in between: the
        report has until the step after. A trade of somebody else's that looks the same is found then."""
        for theirs in (False, True):
            sim = SimExchange(told_bars(14, {1: 1}, sl=90.0), bar=BAR, faults=Faults(report_latency="5s"))

            def filled(sim=sim, theirs=theirs):
                if theirs:
                    sim._units["A"] -= 100
                else:
                    sim._fill(next(o for o in sim._orders.values() if o.order.type == "stop"), 90.0)
            sim._on_filled = filled
            run = self.begin(guarded, sim)
            for _ in range(4):
                quiet(run.step)
            sim._at(T0 + 6 * QUARTER - 1_000_000, 3, ("filled",))
            sim._at(T0 + 6 * QUARTER - 500_000, 3, ("told", Notice("a look", sim.now)))
            with self.assertRaisesRegex(Halted, "divergence") if theirs else contextlib.nullcontext():
                quiet(run.until_end)
            if theirs:
                self.assertLessEqual(sim.now, T0 + 7.1 * QUARTER)
            else:
                self.assertEqual(events_of(run.run_dir, "halt"), [])

    def test_a_difference_is_written_at_the_end(self):
        """A run that stops, or halts, while the venue holds something else than its record says so."""
        for how in ("stop", "halt", "by hand"):
            sim = SimExchange(told_bars(14, {1: 1}, sl=90.0), bar=BAR)
            run = self.begin(guarded, sim)
            for _ in range(5):
                quiet(run.step)
            sim._units["A"] += 7
            if how == "halt":
                halting.ask(run.run_dir, False)
                with self.assertRaises(Halted):
                    quiet(run.until_end)
            else:
                run.close()
                if how == "by hand":
                    quiet(halt, run.run_dir, broker=sim)
            told_ = events_of(run.run_dir, "differs")
            self.assertEqual(len(told_), 1 + (how == "by hand"))
            self.assertIn("THE VENUE HOLDS 107.0 of A, and by this record the run holds 100.0", told_[-1]["detail"])

    def test_killed_often_with_limits_and_late_reports(self):
        """Killed at random on an exchange with every fault, with limits and halts: where the record and the venue end
        apart, or an entry is left, the record says so."""
        ends = 0
        for seed, s, df in cases(range(14), 80):
            rng = random.Random(seed * 7 + 1)
            faults = {"seed": seed, **some_faults(rng), "report_latency": rng.choice(["0s", "2min", "20min"])}
            limits = Limits(max_loss=rng.choice([20.0, 200.0, 2000.0])) if seed % 2 else None
            sim, d, n = SimExchange(df, bar=BAR), self.dir(), 0
            while True:
                sim.faults = Faults(**faults, crash=sim._calls + rng.randint(1, 120) if n < 10 else None)
                sim._report_latency = weir.durations.parse(faults["report_latency"], zero=True)
                try:
                    run = self.begin(s, sim, d, limits=limits)
                    for _ in range(rng.randint(5, 40)):
                        if quiet(run.step) is None:
                            break
                    if rng.random() < 0.3:
                        halting.ask(d, rng.random() < 0.5)
                        quiet(run.step)
                    run.close()
                    ended = "stop"
                    break
                except SimCrash:
                    n += 1
                except (Halted, Refused):
                    ended = "halt"
                    break
            ends += 1
            with self.subTest(seed=seed, ended=ended):
                events = events_of(d)
                want, got = {i: q for i, q in sim._units.items() if q}, book_of(d)
                if any(abs(want.get(i, 0) - got.get(i, 0)) > Decimal("1e-9") for i in {*want, *got}):
                    self.assertTrue([e for e in events if e["event"] == "differs"], (want, got))
                left = [o.order.id for o in sim._orders.values() if not o.order.reduce_only]
                said = " ".join(e["detail"] for e in events if e["event"] in ("still_working", "halted", "notice"))
                self.assertTrue(all(i in said for i in left) or "COULDN'T BE CANCELLED" in said, (left, said[-300:]))
        self.assertEqual(ends, 14)


class Told(Safety):
    def test_entries_left_at_a_stop(self):
        @strategy(size=units(10))
        def rests(open: Price, high: Price, low: Price, close: Price, go: weir.Ratio) -> Orders:
            return Orders(entry=go, entry_type=weir.limit(95.0), stop=weir.from_entry(-0.1))
        sim = SimExchange(told_bars(14, {2: 1}), bar=BAR)
        run = self.begin(rests, sim)
        for _ in range(6):
            quiet(run.step)
        o, = sim._orders.values()
        run.close()
        self.assertEqual((sim._orders, events_of(run.run_dir, "still_working")), ({}, []))
        self.assertEqual([e["detail"] for e in events_of(run.run_dir, "cancel")], [o.order.id])
        run = self.begin(rests, sim, run.run_dir)  # it is there again as the run goes on, for the same bar
        o, = sim._orders.values()
        self.assertEqual((o.order.reason, float(o.price)), ("entry", 95.0))
        sim._latency = 3_600_000_000  # the cancel isn't told in time
        run.close()
        (e,) = events_of(run.run_dir, "still_working")
        self.assertIn(f"{o.order.id}, buy 10.0 of A, limit 95.0", e["detail"])
        sim = SimExchange(told_bars(14, {2: 1}, sl=90.0), bar=BAR)
        run = self.go(guarded, sim)  # a stop isn't an entry
        self.assertEqual(events_of(run.run_dir, "still_working"), [])
        self.assertEqual([o.order.reason for o in sim._orders.values()], ["stop"])

    def test_an_entry_that_fills_as_the_run_stops(self):
        @strategy(size=units(10))
        def rests(open: Price, high: Price, low: Price, close: Price, go: weir.Ratio) -> Orders:
            return Orders(entry=go, entry_type=weir.limit(95.0), stop=weir.from_entry(-0.1))
        sim = SimExchange(told_bars(14, {2: 1}), bar=BAR)
        run = self.begin(rests, sim)
        for _ in range(6):
            quiet(run.step)
        o, = sim._orders.values()
        sim._latency = 5_000_000
        sim._price["A"] = 94.0
        with mock.patch.object(SimExchange, "cancel", lambda sim_, i: sim_._fill(o, 94.0)):
            run.close()
        (e,) = events_of(run.run_dir, "unprotected")
        self.assertIn("10.0 of A HAS NO STOP until the run goes on", e["detail"])

    def test_a_stop_the_venue_keeps_ending(self):
        """The run halts and closes the position, and no other. It warns with W0985."""
        class Drops(SimExchange):
            def _on_arrive(self, o):
                super()._on_arrive(o)
                if o.order.reason == "stop":
                    self._on_cancel(o.order.id, "no")
        for sim, says in ((Drops(told_bars(8, {1: 1}, sl=90.0), bar=BAR), "ended the stop order .*, 4 times in one bar"),
                          (Pieces(told_bars(8, {1: 1}, sl=90.0), bar=BAR, refuse=["stop"] * 9), "refused the stop order")):
            with warnings.catch_warnings(record=True) as told_, self.assertRaisesRegex(Halted, f"unprotected: .*{says}"):
                warnings.simplefilter("always")
                Runner(guarded, bars=sim, broker=sim, run_dir=self.dir(), bar=BAR).until_end()
            self.assertEqual(sum("W0985: 100.0 of A is without its stop" in str(w.message) for w in told_), 1)
            self.assertEqual((sim._units["A"], sim._orders), (0, {}))
            self.assertLess(sim.executed[-1].time_us, T0 + 3.1 * QUARTER)

    def test_a_strategy_that_is_never_flat(self):
        go = {i: 1 if i % 2 else -1 for i in range(14)}
        sim = SimExchange(told_bars(14, go), bar=BAR)
        run = self.go(flips, sim)
        self.assertEqual((sim.received, len(run.ledger) > 5), ([], True))
        (e,) = events_of(run.run_dir, "waiting")
        self.assertIn("NOTHING IS SENT YET", e["detail"])
        run = self.go(told, SimExchange(told_bars(14, {3: 1}), bar=BAR))
        self.assertEqual(events_of(run.run_dir, "waiting"), [])


class Stopping(Safety):
    child, until = HaltCommand.child, HaltCommand.until

    def test_a_flatten_asked_for_as_a_limit_trips(self):
        """The request isn't read before ``max_order`` halts the run, or comes while it halts: the book is closed."""
        for when in ("before", "during", "after"):
            sim, d = SimExchange(two_bars(), bar=BAR), self.dir()
            run = self.begin(pair, sim, d, limits=Limits(max_order_notional=15_000))
            for _ in range(6):
                quiet(run.step)
            name = {"before": "_booked", "during": "_act", "after": "_finish"}[when]
            real, once = getattr(Runner, name), []

            def ask(self_, *args, **kw):
                out = real(self_, *args, **kw) if when == "during" else None
                if not once:
                    once.append(1)
                    halting.ask(d, True)
                return out if when == "during" else real(self_, *args, **kw)
            with mock.patch.object(Runner, name, ask), self.assertRaisesRegex(Halted, "max_order"):
                quiet(run.until_end)
            if when == "after":  # the runner is over: the command that asked does it
                self.assertIn("the book is flat", quiet(halt, d, flatten=True, broker=sim))
            self.assertEqual((sim._units["A"], sim._orders), (0, {}), when)
            self.assertTrue(events_of(d, "flatten"))

    def test_what_the_command_says_then(self):
        """``weir halt --flatten`` of a runner that was halting without closing: it is closed, and that is what it says."""
        sim, d = SimExchange(two_bars(), bar=BAR), self.dir()
        self.halted(pair, sim, "max_order", d, broker=sim, limits=Limits(max_order_notional=15_000))
        with mock.patch.object(halting, "_events", self.first_blind(halting._events)):  # it halted as it was asked
            said = quiet(halt, d, flatten=True, broker=sim)
        self.assertIn("every order is cancelled; the book is flat", said)
        self.assertEqual(sim._units["A"], 0)

    @staticmethod
    def first_blind(real):
        n = [0]

        def events(d):
            n[0] += 1
            return [e for e in real(d) if n[0] > 1 or e["event"] not in ("halt", "halted")]
        return events

    HANGS = """
        class Hangs(ToDisk):
            clock = property()  # none: the run keeps the time of day
            def open_orders(self):
                time.sleep(1000)
        sim = Hangs.load({path!r})
        with mock.patch.object(limits_module.Sessions, "longest_bar", lambda *a: 0), mock.patch.object(
                weir.run.desk.Desk, "clocks", lambda self: None):
            Runner(guarded, bars=sim, broker=sim, run_dir={d!r}{more})
    """

    def hanging(self, limits=None):
        from test_run_limits import ToDisk
        path, d = os.path.join(self.tmp, "venue"), self.dir()
        sim = ToDisk(told_bars(30, {1: 1}, sl=90.0), bar=BAR, path=path, capabilities=Capabilities(dead_man=False))
        with mock.patch("weir.run.limits.Sessions.longest_bar", lambda *a: 0):
            run = self.begin(guarded, sim, d, **({} if limits is None else {"limits": limits, "calendar": "24/7"}))
        with mock.patch.object(Runner, "_dead_man", lambda self: None):
            for _ in range(5):
                quiet(run.step)
            run.close()
        sim.keep()
        return path, d, ToDisk

    def test_a_restart_that_hangs_can_be_halted(self):
        """The lock says who holds it from the start, not who held it before."""
        path, d, kind = self.hanging()
        with open(os.path.join(d, ".lock"), "r+b") as f:
            f.seek(1)
            f.write(json.dumps({"pid": 2**22 + 7, "host": journal.hostname(), "born": 1, "beat": 1}).encode().ljust(200))
        p = self.child(self.HANGS.format(path=path, d=d, more=""))
        self.until(lambda: p.poll() is not None or journal.holder(d).get("pid") == p.pid)
        time.sleep(1.0)
        self.assertIsNone(p.poll())
        sim = kind.load(path)
        self.assertIn("the book is flat", quiet(halt, d, flatten=True, broker=sim, wait="300ms"))
        p.wait(10)
        self.assertEqual(sim._units["A"], 0)

    def test_the_watchdog_ends_a_restart_that_hangs(self):
        path, d, _ = self.hanging(Limits(dead_man="1s"))
        p = self.child(self.HANGS.format(path=path, d=d, more=', calendar="24/7"'))
        out, err = p.communicate(timeout=60)
        self.assertEqual(p.returncode, 7, err[-800:])
        self.assertIn("its watchdog ended it", err)

    def test_a_start_that_takes_long_but_moves(self):
        """Each of the connector's calls comes back: together they may take longer than ``dead_man``."""
        path, d, _ = self.hanging(Limits(dead_man="1s"))
        body = self.HANGS.format(path=path, d=d, more=', calendar="24/7"').replace("time.sleep(1000)", """time.sleep(0.6)
                return super().open_orders()
            def connect(self, *args):
                time.sleep(0.6)
                super().connect(*args)
            def instrument(self, name):
                time.sleep(0.6)
                return super().instrument(name)""")
        p = self.child(body + "        print('started')\n")
        out, err = p.communicate(timeout=60)
        self.assertIn("started", out, err[-800:])
        self.assertFalse(os.path.exists(os.path.join(d, "HALT")))


class Small(Safety):
    def closing(self):
        class Closes(SimExchange):
            closed = connects = 0

            def connect(self, *args):
                self.connects += 1
                super().connect(*args)

            def close(self):
                self.closed += 1
        return Closes(told_bars(30, {1: 1}, sl=90.0), bar=BAR)

    def test_every_connection_is_closed(self):
        sim = self.closing()
        run = self.begin(guarded, sim)
        quiet(run.step)
        run.close()
        self.assertEqual((sim.connects, sim.closed), (1, 1))
        quiet(halt, run.run_dir, broker=sim)
        self.assertEqual((sim.connects, sim.closed), (2, 2))
        source = self.closing()  # bars alone, for a run on paper
        quiet(lambda: Runner(guarded, bars=source, run_dir=self.dir(), bar=BAR).until_end())
        self.assertEqual(source.closed, 1)

    def test_a_second_process_does_not_connect(self):
        sim = self.closing()
        run = self.begin(guarded, sim)
        quiet(run.step)
        other = self.closing()
        with self.assertRaises(weir.run.Locked):
            self.begin(guarded, other, run.run_dir)
        self.assertEqual(other.connects, 0)
        run.close()

    def test_a_currency_of_none(self):
        """It is the same execution when it is told again after a restart."""
        class NoCurrency(SimExchange):
            def _report(self, x):
                super()._report(desk_module.replace(x, currency=None) if isinstance(x, Execution) else x)
        sim = NoCurrency(told_bars(12, {1: 1}, sl=90.0), bar=BAR)
        run = self.begin(guarded, sim)
        for _ in range(5):
            quiet(run.step)
        run.close()
        run = self.go(guarded, sim, run.run_dir)
        self.assertEqual(len(fills_of(run.run_dir)), 1)


if __name__ == "__main__":
    unittest.main()
