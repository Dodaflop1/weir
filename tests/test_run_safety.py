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
from decimal import Decimal
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from test_paper_run import quiet  # noqa: E402
from test_run_limits import HaltCommand, Halts, falling  # noqa: E402
from test_sim_exchange import T0, Pieces, cases, flips, guarded, some_faults, told, told_bars  # noqa: E402
from venue_cases import BAR, QUARTER, book_of, events_of, fills_of  # noqa: E402
import weir  # noqa: E402
from weir import Orders, Price, strategy, units  # noqa: E402
from weir.run import (Capabilities, Execution, Faults, Halted, Limits, Notice, OrderUpdate, Refused, Runner, SimCrash,  # noqa: E402
                      SimExchange, halt, replay)
from weir.run import desk as desk_module, halting, journal, runner as runner_module  # noqa: E402

SEEDS = (*range(50), 1086, 1137, 1150, 1193, 1278)  # the last ones each found a fault of their own
LOW = {6: (100.0, 101.0, 60.0, 70.0)}  # the bar after the reversal's step falls through a stop at 95


@strategy(size=units(100), capital=100_000.0)
def turned(open: Price, high: Price, low: Price, close: Price, go: weir.Ratio, sl: Price) -> Orders:
    """Takes the other side when its bars say so, with a stop alone."""
    return Orders(entry=go, stop=sl, when_in_position="reverse")


class Blind(SimExchange):
    """The account's equity can't be read from ``at`` on, for ``bars`` bars."""
    at, bars, said = 0, 10**6, "nan"

    def account(self):
        if T0 + self.at * QUARTER <= self.now < T0 + (self.at + self.bars) * QUARTER:
            if self.said is None:
                raise ConnectionError("no route")
            return weir.run.Account(self.said, "0")
        return super().account()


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
        """The reversal isn't sent, so the stop stays until the position is closed."""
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
            self.assertIn("reversal wasn't sent", events_of(run.run_dir, "apart")[0]["detail"])

    def test_a_restart_after_its_time(self):
        """Killed as it sends the reversal, back two minutes later: the long is closed, and was never without a stop."""
        for died in ("submit", "cancel"):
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
            self.assertEqual([o.reason for o in sim.received], ["entry", "stop", "sync"] + ["stop"] * (
                died == "submit"))  # it is put back, unless the position is closed as its cancel is told
            self.assertGreaterEqual(float(sim.executed[-1].price), 95.0)
            self.assertLess(sim.executed[-1].time_us, T0 + 6.2 * QUARTER)  # at once, not a bar later

    def test_it_waits_for_the_stop_to_be_over(self):
        """The stop's cancel takes five seconds, and the next bar opens below the stop: it fills first. What is sent
        then is the new side alone. Without that fill, one order turns the position, as ever."""
        for gap, sent in ((True, ("sell", "100")), (False, ("sell", "200.0"))):
            prices = {6: (90.0, 91.0, 89.0, 90.0)} if gap else {}
            sim = SimExchange(told_bars(14, {1: 1, 5: -1}, sl={0: 95.0, 5: 110.0}, prices=prices), bar=BAR,
                              faults=Faults(latency="5s"))
            run, seen = self.begin(turned, sim), []
            real = SimExchange._fill

            def fill(self_, o, raw):
                real(self_, o, raw)
                seen.append(self_._units["A"])
            with mock.patch.object(SimExchange, "_fill", fill):
                quiet(run.until_end)
            self.assertEqual((sim.received[2].side, Decimal(sim.received[2].qty)), (sent[0], Decimal(sent[1])))
            self.assertEqual(seen, [100, 0, -100] if gap else [100, -100])
            self.assertEqual(events_of(run.run_dir, "apart"), [])

    def test_a_cancel_that_takes_too_long(self):
        """No answer within the order's time: the long is closed by an order that can't open anything."""
        sim = SimExchange(told_bars(16, {1: 1, 5: -1}, sl={0: 95.0, 5: 110.0}), bar=BAR, faults=Faults(latency="11min"))
        run, most = self.begin(turned, sim), []
        real = SimExchange._fill

        def fill(self_, o, raw):
            real(self_, o, raw)
            most.append(self_._units["A"])
        with mock.patch.object(SimExchange, "_fill", fill):
            quiet(run.until_end)
        self.assertEqual(most, [100, 0])
        self.assertEqual([o.reason for o in sim.received], ["entry", "stop", "sync", "stop"])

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
            both += sum(Decimal(o.qty) > 100 for o in sim.received)
        self.assertGreater(both, 20)

    def test_after_a_halt_is_cleared(self):
        """The reversal that reached ``max_order`` isn't sent afterwards; the position it was to end is closed."""
        sim, d = SimExchange(told_bars(14, {1: 1, 5: -1}, sl={0: 95.0, 5: 110.0}, prices=LOW), bar=BAR), self.dir()
        self.halted(turned, sim, "max_order", d, broker=sim, limits=Limits(max_order=150))
        self.assertEqual([o.order.reason for o in sim._orders.values()], ["stop"])
        self.go(turned, sim, d, clear_halt=True)
        self.assertEqual(([o.reason for o in sim.received], sim._units["A"]), (["entry", "stop", "sync"], 0))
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
        """The stop's cancel is told too late, and the venue refuses the closing order: the stop is there again."""
        sim = Pieces(told_bars(14, {1: 1, 5: -1}, sl={0: 95.0, 5: 110.0}, prices=LOW), bar=BAR, refuse=["sync"] * 9)
        run = self.begin(turned, sim)
        for _ in range(5):
            quiet(run.step)
        sim._latency = 40_000_000
        quiet(run.until_end)
        self.assertEqual((sim._units["A"], float(sim.executed[-1].price)), (0, 95.0))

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

    def test_whatever_happens(self):
        """At every moment a position that had a stop has one at the venue, or an order that closes it is under way, or
        the record says that it has none; and there is never more of it than the strategy's size. With slow cancels,
        pieces, refusals, lost connections, restarts, an equity that can't be read, and an account of its own or not."""
        looks, seen = 0, set()
        for seed in SEEDS:
            rng = random.Random(seed)
            n = 60
            go = {i: rng.choice((-1, 1)) for i in range(1, n) if rng.random() < 0.35}
            prices = {i: (100.0, 100.0 + rng.random() * 7, 100.0 - rng.random() * 7, 100.0) for i in range(n)}
            turns, rests = rng.random() < 0.7, rng.random() < 0.4
            dedicated, rough = rng.random() < 0.5, rng.random() < 0.7

            @strategy(size=units(100), capital=100_000.0, name=f"any{seed}")
            def goes(open: Price, high: Price, low: Price, close: Price, go: weir.Ratio, out: weir.Bool) -> Orders:
                more = {"when_in_position": "reverse"} if turns else {}
                if rests and not turns:
                    more["entry_type"] = weir.limit(close * (1.0 - go * 0.01))
                return Orders(entry=go, stop=weir.from_entry(-0.04), exit=out, **more)
            faults = dict(seed=seed, latency=rng.choice(["0s", "3s", "20s", "40s", "11min"]),
                          report_latency=rng.choice(["0s", "0s", "5s", "50s"]), partial=rng.choice([0, 0.4]),
                          reject=rng.choice([0, 0.1]) if rough else 0, cancel=rng.choice([0, 0.05]) if rough else 0,
                          disconnect=rng.choice([0, 0.05]))
            sim = Blind(told_bars(n, go, out=[i for i in range(n) if rng.random() < 0.1], prices=prices), bar=BAR,
                        faults=Faults(**faults), capabilities=Capabilities(amend=rng.random() < 0.5))
            sim.at, sim.bars = rng.randrange(n), rng.choice([0, 0.003, 2])
            sim.said = rng.choice(["nan", None])
            d, real_look, real_fill, kills = self.dir(), desk_module.Desk.look, SimExchange._fill, rng.randrange(3)

            def fill(self_, o, raw):
                real_fill(self_, o, raw)
                self.assertLessEqual(abs(self_._units["A"]), 100, (seed, o.order))

            def look(desk):
                nonlocal looks
                real_look(desk)
                if desk.behind or desk.again or not sim.connected:
                    return  # nothing can be sent
                for x in desk.instruments.values():
                    had = x.guard is not None or any(o["type"] == "stop" and o["reason"] == "stop" for o in x.wants)
                    if x.flat(x.book) or not had:
                        continue
                    looks += 1
                    mine = [o for i, o in desk.open.items() if o.instrument == x.name and i not in desk.cancelled]
                    away = [o for o in mine if (o.side == "sell") == (x.book > 0)]
                    state = "stop" if any(o.type == "stop" for o in away) else "closing" if any(
                        o.type == "market" for o in away) else "turning" if x.waits and desk._in_time(
                        x) else "told" if x.bare else None
                    seen.add(state)
                    self.assertIsNotNone(state, (seed, desk.run._time(), x))
            limits = Limits(max_loss=0.5)
            with mock.patch.object(SimExchange, "_fill", fill), mock.patch.object(desk_module.Desk, "look", look):
                while True:
                    sim.faults = Faults(**faults, crash=sim._calls + rng.randint(20, 200) if kills else None)
                    try:
                        self.go(goes, sim, d, limits=limits, dedicated=dedicated)
                        break
                    except SimCrash:
                        kills -= 1
                        if rng.random() < 0.5:
                            sim.pass_time(rng.choice(["20s", "2min", "40min"]))
            self.assertEqual(events_of(d, "halt"), [], seed)  # nobody else trades on it
            quiet(replay, d, goes)
        self.assertGreater(looks, 1000)
        self.assertEqual(seen, {"stop", "closing", "turning", "told"})


    def test_whatever_happens_finds_faults(self):
        """Each of the rules, left out, is found."""
        desk, module = desk_module.Desk, sys.modules[__name__]

        def none_open(self_, x):
            return []

        def only_working(self_, x):
            return [w.order.id for w in self_._mine(x) if not w.order.reduce_only]
        for name, change in (("_guards", lambda self_, order: None), ("_pending", none_open),
                             ("_pending", only_working)):
            with self.subTest(name), mock.patch.object(desk, name, change), mock.patch.object(
                    module, "SEEDS", range(50)):
                result = unittest.TestResult()
                OrderStates("test_whatever_happens").run(result)
                self.assertTrue(result.failures or result.errors, "not caught")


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
        self.halted(holds, df, "max_order: the exit order of A .* is 200.0", limits=Limits(max_order=150))
        fall = told_bars(14, {1: 1}, prices={i: (99.0, 99.5, 98.5, 99.0) for i in range(5, 14)})  # 1 a share is paid
        _, d = self.halted(told, fall, "max_loss", limits=Limits(max_loss=100.0))
        res = quiet(told.backtest, fall.drop(columns="instrument"))
        self.assertEqual([x.t.value // 1000 for x in Limits(max_loss=100.0).check(res)],
                         [int(events_of(d, "halt")[0]["t"])])


class TheAccount(Safety):
    def test_a_dedicated_account_with_something_else_on_it(self):
        for inst, q in (("A", 7), ("A", -300), ("ZZ", 500)):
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
        """The old stop's cancel takes ten minutes. Until its end is told there is no second one, which would sell what
        the others hold."""
        sim = self.shared(told_bars(16, {1: 1, 5: -1}, sl={0: 95.0, 5: 110.0}, prices=LOW))
        run = self.begin(turned, sim)
        for _ in range(5):
            quiet(run.step)
        sim._latency, real, seen = 600_000_000, SimExchange.submit, []

        def submit(self_, order):
            seen.append((order.reason, [i for i, o in self_._orders.items() if o.order.type == "stop"]))
            real(self_, order)
        with mock.patch.object(SimExchange, "submit", submit):
            for _ in range(3):
                quiet(run.step)
        self.assertEqual(seen[0][0], "sync")
        self.assertFalse([1 for reason, stops in seen if reason == "stop" and stops], seen)
        sold = sum(Decimal(x.qty) for x in sim.executed if x.side == "sell")
        self.assertLessEqual(sold, 200)  # the close and the old stop: reduce-only is the whole account's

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
                run = self.go(rests, sim)
            told_ = events_of(run.run_dir, "untold")
            self.assertEqual(len(told_), others)
            self.assertEqual(len(sim.received), 1 if others else 2)
            if others:
                self.assertIn("NOTHING NEW IS OPENED IN A, until the venue says how the entry order", told_[0]["detail"])
            sim = self.shared(told_bars(24, {1: 1, 12: 1}, out=[5, 16], sl=90.0), cls=Loses) if others else Loses(
                told_bars(24, {1: 1, 12: 1}, out=[5, 16], sl=90.0), bar=BAR)
            sim.lose = "stop"
            run = self.go(guarded, sim)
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
        run.close()
        (e,) = events_of(run.run_dir, "still_working")
        (o,) = sim._orders.values()
        self.assertIn(f"{o.order.id}, buy 10.0 of A, limit 95.0", e["detail"])
        run = self.go(guarded, SimExchange(told_bars(14, {2: 1}, sl=90.0), bar=BAR))  # a stop isn't an entry
        self.assertEqual(events_of(run.run_dir, "still_working"), [])

    def test_a_stop_the_venue_keeps_ending(self):
        class Drops(SimExchange):
            def _on_arrive(self, o):
                super()._on_arrive(o)
                if o.order.reason == "stop":
                    self._on_cancel(o.order.id, "no")
        sim = Drops(told_bars(8, {1: 1}, sl=90.0), bar=BAR)
        run = self.go(guarded, sim)
        told_ = events_of(run.run_dir, "unprotected")
        self.assertEqual(len(told_), 6)  # once a bar
        self.assertIn("ended the stop order 4 times, so 100.0 of A IS HELD WITHOUT IT", told_[0]["detail"])
        sim = Pieces(told_bars(8, {1: 1}, sl=90.0), bar=BAR, refuse=["stop"])
        run = self.go(guarded, sim)
        self.assertIn("refused the stop order", events_of(run.run_dir, "unprotected")[0]["detail"])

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
            sim, d = SimExchange(told_bars(14, {1: 1, 6: -1}, sl=90.0), bar=BAR), self.dir()
            run = self.begin(flips, sim, d, limits=Limits(max_order=150))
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
        sim, d = SimExchange(told_bars(14, {1: 1, 6: -1}, sl=90.0), bar=BAR), self.dir()
        self.halted(flips, sim, "max_order", d, broker=sim, limits=Limits(max_order=150))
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
