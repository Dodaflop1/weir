"""Limits, halts, ``weir halt`` and the watchdog (``weir.run``; design 0034, phase 3, D11 and §3.4).

* **Limits**: each trips at its threshold and not one step before; nothing of that step is sent; a halt is latched;
  ``weir replay`` finds it again; ``Limits.check`` of the backtest names the same step.
* **The dead man's timer**: on a simulated clock, over sessions and nights.
* **``weir halt``**: on a runner that is healthy, dead, stuck in a call, or on another machine; without keys.
* **The watchdog** ends a loop that hangs.
* **Runs without limits** are what they were.
* **Planted bugs**, each caught and then reverted.
"""

import contextlib
import json
import os
import pickle
import subprocess
import sys
import textwrap
import time
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from test_paper_run import PYTHON, cells, feature_cases, panel_cases, quiet, random_cases, unsynced  # noqa: E402
from test_paper_run_restarts import Killed, killed_at  # noqa: E402
from test_sim_exchange import T0, AtTheExchange, Pieces, flips, guarded, told, told_bars  # noqa: E402
from venue_cases import BAR, QUARTER, events_of, fills_of, panel_bars, steps_of, venue_strategy  # noqa: E402
import weir  # noqa: E402
from weir import Calendar, Costs, Orders, Price, notional, percent_of_equity, risk, strategy, units  # noqa: E402
from weir.__main__ import main  # noqa: E402
from weir.run import (Capabilities, CsvBars, DataError, Halted, Limits, Locked, ParityError, Refused, Runner,  # noqa: E402
                      SimCrash, SimExchange, halt, replay)
from weir.run import halting, journal, limits as limits_module, runner as runner_module  # noqa: E402

FALL = {i: (100.0 - i, 100.5 - i, 99.0 - i, 99.5 - i) for i in range(2, 40)}  # a point a bar, down


def falling(n=20, **kw):
    return told_bars(n, {1: 1}, prices={i: p for i, p in FALL.items() if i < n}, **kw)


class Halts(AtTheExchange):
    def halted(self, s, data, match="", d=None, **kw):
        """Run into a halt: its error, the directory, and the warnings."""
        d = self.dir() if d is None else d
        with warnings.catch_warnings(record=True) as told_, self.assertRaisesRegex(Halted, match) as e:
            warnings.simplefilter("always")
            Runner(s, bars=data if isinstance(data, SimExchange) else CsvBars(data), run_dir=d, bar=BAR,
                   **kw).until_end()
        self.assertEqual(sum("W0947" in str(w.message) for w in told_), 1)
        self.assertEqual(e.exception.code, 7)
        return e.exception, d


class TheLimits(Halts):
    def test_max_order(self):
        """At the threshold it passes, above it halts, on every order of the step before any is sent."""
        for kw, most in (("max_order", 100.0), ("max_order_notional", 100.0 * 100.0)):
            run = self.run_it(told, told_bars(10, {3: 1}), bar=BAR, limits=Limits(**{kw: most}))
            self.assertEqual(len(run.equity), 10)
            _, d = self.halted(told, told_bars(10, {3: 1}), f"{kw}: the entry order of A", limits=Limits(
                **{kw: most - 0.5}))
            self.assertEqual(len(steps_of(d, "step")), 4)
            sim = SimExchange(told_bars(10, {3: 1}), bar=BAR)
            _, d = self.halted(told, sim, kw, broker=sim, limits=Limits(**{kw: most - 0.5}))
            self.assertEqual(sim.received, [])
        # of a reversal, only what it opens counts
        self.run_it(flips, told_bars(10, {1: 1, 5: -1}), bar=BAR, limits=Limits(max_order=100))

    def test_the_other_sizing_rules(self):
        """Sized at the close it is decided on; ``risk()`` can't be, and is refused."""
        for size, most, fine in ((notional(5000), 49.9, 50.0), (percent_of_equity(10), 99.9, 100.0)):
            @strategy(size=size, capital=100_000.0)
            def sized(open: Price, high: Price, low: Price, close: Price) -> Orders:
                return Orders(entry=1.0, stop=weir.from_entry(-0.5))
            df = told_bars(6)[["open", "high", "low", "close"]]
            self.run_it(sized, df, bar=BAR, limits=Limits(max_order=fine))
            self.halted(sized, df, "max_order", limits=Limits(max_order=most))

        @strategy(size=risk(50))
        def risky(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0, stop=weir.from_entry(-0.5))
        with self.assertRaisesRegex(Refused, r"risk\(\)"):
            self.run_it(risky, df, bar=BAR, limits=Limits(max_order=1))
        self.run_it(risky, df, bar=BAR, limits=Limits(max_loss=0.5))

    def test_max_loss(self):
        """100 units bought at 98 at bar 2's open, and bar k closes at 99.5 - k: the loss is 50, 150, 250..."""
        for most, bar in ((250.0, 4), (250.1, 5), (0.0025, 4), (0.00251, 5)):
            e, d = self.halted(told, falling(), "max_loss", limits=Limits(max_loss=most))
            self.assertEqual(int(events_of(d, "halt")[0]["t"]), T0 + bar * QUARTER)
            self.assertEqual(int(steps_of(d, "step")[-1]["t"]), T0 + bar * QUARTER)

    def test_max_loss_at_a_broker_closes_the_book(self):
        sim = SimExchange(falling(sl=10.0), bar=BAR)
        e, d = self.halted(guarded, sim, "At the broker: every order is cancelled; the book is flat", broker=sim,
                           limits=Limits(max_loss=250.0))
        self.assertEqual((sim._units["A"], sim._orders), (0, {}))
        self.assertEqual([o.reason for o in sim.received], ["entry", "stop", "sync"])
        self.assertTrue(sim.received[-1].reduce_only)
        self.assertEqual(len(fills_of(d)), 2)  # what came back is in the record
        self.assertEqual([x["event"] for x in events_of(d, "halt", "flatten", "open", "halted", "stop")],
                         ["halt", "flatten", "open", "halted", "stop"])

    def test_the_venues_own_equity(self):
        """The exchange charges what the model doesn't: its equity trips first, and the record says so."""
        df = told_bars(20, {i: 1 for i in range(1, 20, 4)}, out=range(3, 20, 4))
        sim = SimExchange(df, bar=BAR, commission_pct=1.0)
        e, d = self.halted(told, sim, r"max_loss: the venue's equity is .* \(read from the venue\)", broker=sim,
                           limits=Limits(max_loss=250.0))
        self.assertEqual(quiet(replay, d, told).halts[0][0], "")
        self.assertEqual(sim._units["A"], 0)

    def test_max_order_leaves_the_protection(self):
        """Entries go, stops stay."""
        df = pd.concat([told_bars(12, {1: 1}, sl=90.0), told_bars(12, {6: 1}, sl=90.0).assign(instrument="B")])

        @strategy(size=units(100), sleeves=2)
        def two(open: Price, high: Price, low: Price, close: Price, go: weir.Ratio, sl: Price) -> Orders:
            return Orders(entry=go, stop=sl)
        df.loc[df["instrument"] == "B", ["open", "high", "low", "close"]] += 50.0
        sim = SimExchange(df.sort_index(kind="stable"), bar=BAR)
        e, d = self.halted(two, sim, "open: 100.0 of A$|open: 100.0 of A\\.", broker=sim,
                           limits=Limits(max_order_notional=12_000))
        self.assertEqual({o.order.reason: o.order.instrument for o in sim._orders.values()}, {"stop": "A"})

    def test_a_position_without_a_stop_is_said(self):
        """A trade opened on the very bar that trips: its stop is sent. If the venue doesn't take that either, and
        refuses to close the position, the halt says so."""
        sim = SimExchange(told_bars(12, {1: 1}, sl=90.0, prices={2: (100.0, 101.0, 99.0, 101.0)}), bar=BAR)
        limits = Limits(max_loss=0.5, dead_man="16min")
        for refuse, says, sent in (((), "open: 100.0 of A. ", ["entry", "stop"]), (
                ("stop", *["sync"] * 9), "STILL OPEN: 100.0 of A, with its stop at the venue", None), (
                (*["stop"] * 9, *["sync"] * 9), "STILL OPEN: 100.0 of A WITHOUT A STOP AT THE VENUE", None)):
            sim = Pieces(told_bars(12, {1: 1}, sl=90.0), bar=BAR, refuse=refuse)
            with mock.patch.object(limits_module.Watch, "step", lambda self, t, *a: [] if t < T0 + 2 * QUARTER else [
                    limits_module.Trip(t, "max_order", 1.0, "max_order: planted")]):
                self.halted(guarded, sim, says, broker=sim, limits=limits, calendar="24/7")
            if sent:
                self.assertEqual([o.reason for o in sim.received], sent)

    def test_max_session_loss(self):
        """A loss of yesterday doesn't count today. The session is a UTC day, or the calendar's."""
        n = 200
        steady = {i: (100.0 - i / 100, 100.0 - i / 100, 100.0 - i / 100, 100.0 - i / 100) for i in range(n)}
        df = told_bars(n, {1: 1}, prices=steady)  # a dollar a bar, 96 bars a day
        self.assertEqual(len(self.run_it(told, df, bar=BAR, limits=Limits(max_session_loss=97.0)).equity), n)
        _, d = self.halted(told, df, "max_session_loss: .* below the 9990[67][.0-9]* that the session began with",
                           limits=Limits(max_session_loss=95.5))
        self.assertEqual(int(events_of(d, "halt")[0]["t"]), T0 + (96 + 95) * QUARTER)
        # sessions of a calendar of the user's own: the second begins at noon, 48 bars into the first day
        noon = Calendar.session("UTC", "12:00", "12:00")
        with self.assertRaises(ValueError):
            Limits(max_session_loss=5).check(told.backtest(df.drop(columns="instrument")), calendar="nowhere")
        x, = Limits(max_session_loss=60.0).check(told.backtest(df.drop(columns="instrument")), calendar=noon)
        self.assertEqual(x.t, pd.Timestamp(T0 + (48 + 59) * QUARTER, unit="us", tz="UTC"))

    def test_a_halt_is_latched(self):
        for broker in (False, True):
            sim = SimExchange(falling(), bar=BAR) if broker else None
            data, kw = (sim, {"broker": sim}) if broker else (falling(), {})
            _, d = self.halted(told, data, limits=Limits(max_order=50), **kw)
            before = sorted(os.listdir(d))

            def again(**more):
                return quiet(lambda: Runner(told, bars=data if broker else CsvBars(data), run_dir=d, **kw,
                                            **more).until_end())
            for _ in range(2):
                with self.assertRaisesRegex(Refused, "is halted .max_order.*--clear-halt"):
                    again()
            self.assertEqual(sorted(os.listdir(d)), before)
            with self.assertRaisesRegex(Refused, "other settings: the limits"):
                again(clear_halt=True, limits=Limits(max_order=500))
            run = again(clear_halt=True)
            self.assertEqual(len(run.equity), 20)
            with self.assertRaisesRegex(ValueError, "isn't halted"):
                again(clear_halt=True)
            r = quiet(replay, d, told)
            self.assertEqual([w.partition(":")[0] for _, w in r.halts], ["max_order"])
            self.assertIn("halted at 2024-01-01T00:15:00.000000Z: max_order", str(r))

    def test_max_loss_halts_again(self):
        """It counts from where the run began, whoever cleared it."""
        _, d = self.halted(told, falling(), limits=Limits(max_loss=250.0))
        n = len(steps_of(d, "step"))
        self.halted(told, falling(), "max_loss", d=d, clear_halt=True)
        self.assertEqual(len(steps_of(d, "step")), n + 1)
        self.assertEqual(len(quiet(replay, d, told).halts), 2)

    def test_after_a_warm_up(self):
        """The loss counts from the end of the warm-up."""
        warm = falling(8)
        data = told_bars(12, prices={i: (92.0 - i, 92.5 - i, 91.0 - i, 91.5 - i) for i in range(12)},
                         start="2024-01-01 02:00")
        _, d = self.halted(told, data, "that the run began with", warmup=warm, limits=Limits(max_loss=250.0))
        begun = float(steps_of(d, "step")[7]["equity"])
        self.assertLess(begun, 100_000.0 - 250.0)
        self.assertGreaterEqual(begun - float(steps_of(d, "step")[-1]["equity"]), 250.0)
        self.assertEqual(len(quiet(replay, d, told).halts), 1)

    @unsynced()
    def test_check_agrees_with_the_run(self):
        """On random programs the backtest's check names the run's own halt, or none."""
        halts = {}
        programs = random_cases()[:8] + panel_cases()[:14] + feature_cases()[:6]
        for name, s, df in programs:
            res = quiet(s.backtest, df)
            fall = float(-(res.equity - s.capital).min())
            sizes = getattr(s, "size", None)
            most = {"max_loss": max(fall * 0.6, 1.5), "max_session_loss": max(fall * 0.3, 1.5)}
            if sizes is None or sizes.mode != 3.0:
                most["max_order_notional"] = s.capital * 0.18
            for k, v in most.items():
                with self.subTest(name=name, limit=k):
                    want = quiet(Limits(**{k: v}).check, res, df)
                    d = self.dir()
                    try:
                        quiet(lambda: Runner(s, bars=CsvBars(df), run_dir=d, limits=Limits(**{k: v})).until_end())
                        got = []
                    except Halted:
                        got = [(e["detail"], int(e["t"])) for e in events_of(d, "halt")]
                    self.assertEqual(got, [(x.detail, x.t.value // 1000) for x in want])
                    self.assertEqual(len(quiet(replay, d, s).halts), len(got))
                    halts[k] = halts.get(k, 0) + len(got)
        self.assertTrue(all(halts[k] > 5 for k in halts), halts)

    def test_check_by_hand(self):
        res = told.backtest(falling().drop(columns="instrument"))
        self.assertEqual(Limits(max_loss=0.5).check(res), [])
        x, = Limits(max_loss=250.0).check(res)
        self.assertEqual((x.limit, x.t), ("max_loss", pd.Timestamp(T0 + 4 * QUARTER, unit="us", tz="UTC")))
        with self.assertRaisesRegex(ValueError, "give its bars too"):
            Limits(max_order=1).check(res)
        x, = Limits(max_order=1).check(res, falling().drop(columns="instrument"))
        self.assertEqual(x.value, 100.0)

    def test_killed_as_it_halts(self):
        """At every write: the next start halts too, at the same step, or finds it halted."""
        data, limits = falling(8), Limits(max_loss=150.0)
        with killed_at(0, 0) as seen, contextlib.suppress(Halted):
            quiet(lambda: Runner(told, bars=CsvBars(data), run_dir=self.dir(), bar=BAR, limits=limits).until_end())
        for n in range(1, seen[0] + 1):
            for part in (0.0, 0.5, 1.0):
                d = self.dir()
                with killed_at(n, part), contextlib.suppress(Killed, Halted):
                    quiet(lambda: Runner(told, bars=CsvBars(data), run_dir=d, bar=BAR, limits=limits).until_end())
                with self.assertRaises((Halted, Refused), msg=(n, part)):
                    quiet(lambda: Runner(told, bars=CsvBars(data), run_dir=d, bar=BAR, limits=limits).until_end())
                self.assertEqual([int(e["t"]) for e in events_of(d, "halt")], [T0 + 3 * QUARTER], (n, part))

    def test_killed_before_it_acted(self):
        """The halt was written and the exchange not told, or not all of it: the next start does that before it
        refuses."""
        df, reached = falling(12, sl=10.0), 0
        for k in range(1, 12):
            sim, d = SimExchange(df, bar=BAR), self.dir()
            real, seen = SimExchange._call, [False, 0]

            def call(self_, name, reach=True):
                seen[0] |= name == "cancel"  # the first is the stop's, as the run is flattened
                seen[1] += seen[0]
                if seen[1] == k:
                    seen[1] += 1000
                    raise SimCrash
                return real(self_, name, reach)
            try:
                with mock.patch.object(SimExchange, "_call", call):
                    self.go(guarded, sim, d, limits=Limits(max_loss=250.0))
            except SimCrash:
                reached += 1
            except Halted:
                pass
            with self.assertRaisesRegex(Refused, "is halted"):
                self.go(guarded, sim, d)
            self.assertEqual(len(events_of(d, "halt")), 1)
            self.assertEqual(len(events_of(d, "halted")), 1)
            self.assertEqual((sim._units["A"], sim._orders), (0, {}), k)
            self.assertEqual([o.reason for o in sim.received][:2], ["entry", "stop"])
        self.assertGreater(reached, 3)

    def test_a_venue_out_of_reach_as_it_halts(self):
        """The orders couldn't be cancelled nor the book closed: it says so, and the next start does it."""
        class Cut(SimExchange):
            down = False

            def _call(self, name, reach=True):
                self.down |= name == "submit" and len(self.received) == 2 and not getattr(self, "back", False)
                if self.down and name not in ("poll", "connect", "instrument", "time"):
                    raise ConnectionError("no route")
                super()._call(name, reach)
        sim = Cut(falling(sl=10.0), bar=BAR)
        e, d = self.halted(guarded, sim, "STILL OPEN: 100.0 of A, with its stop at the venue; submit: no route", broker=sim,
                           limits=Limits(max_loss=250.0))
        self.assertEqual(sim._units["A"], 100)
        sim.down, sim.back = False, True
        with self.assertRaisesRegex(Refused, "is halted"):
            self.go(guarded, sim, d)
        self.assertEqual((sim._units["A"], sim._orders), (0, {}))
        self.assertEqual(len(events_of(d, "halted")), 1)

    def test_a_full_disk_as_it_halts(self):
        """What can't be written doesn't keep the position open, whichever file it is; the next start halts too."""
        for name in ("events.csv", "outputs"):
            sim, d, real = SimExchange(falling(sl=10.0), bar=BAR), self.dir(), journal._File._put

            def full(self_, text):
                if ("max_loss:" in text if name == "events.csv" else name in self_.path and text.startswith(
                        str(T0 + 4 * QUARTER))):
                    raise weir.run.WriteError(f"{self_.path} can't be written: No space left on device")
                return real(self_, text)
            with mock.patch.object(journal._File, "_put", full), self.assertRaises(weir.run.WriteError):
                self.go(guarded, sim, d, limits=Limits(max_loss=250.0))
            self.assertEqual((sim._units["A"], sim._orders), (0, {}), name)
            with self.assertRaises((Halted, Refused)):
                self.go(guarded, sim, d)
            self.assertEqual([int(e["t"]) for e in events_of(d, "halt")], [T0 + 4 * QUARTER])
            self.assertEqual([o.reason for o in sim.received], ["entry", "stop", "sync"])

    def test_killed_before_it_said_so(self):
        """The bars that reach the limit are written, the halt isn't: the next start sends nothing of that step."""
        sim, d, real = SimExchange(told_bars(10, {3: 1}), bar=BAR), self.dir(), runner_module.Runner._say_halt
        with mock.patch.object(runner_module.Runner, "_say_halt", side_effect=SimCrash), self.assertRaises(SimCrash):
            self.go(told, sim, d, limits=Limits(max_order=50))
        self.assertEqual(events_of(d, "halt"), [])
        with self.assertRaisesRegex(Halted, "max_order"):
            self.go(told, sim, d)
        self.assertEqual(sim.received, [])
        self.assertIs(runner_module.Runner._say_halt, real)

    def test_asked_while_nobody_ran(self):
        """The request waits in the directory: the next start halts before it sends anything."""
        sim, d = SimExchange(told_bars(10, {3: 1}), bar=BAR), self.dir()
        with mock.patch.object(SimExchange, "submit", side_effect=SimCrash), self.assertRaises(SimCrash):
            self.go(told, sim, d)
        halting.ask(d, False)
        with self.assertRaisesRegex(Halted, "operator"):
            self.go(told, sim, d)
        self.assertEqual(sim.received, [])

    def test_halted_by_hand_with_a_full_disk(self):
        sim = SimExchange(falling(sl=10.0), bar=BAR)

        def full(self_, *args):
            raise weir.run.WriteError("events.csv can't be written: No space left on device")
        with mock.patch.object(runner_module.Runner, "_say_halt", full), self.assertRaises(weir.run.WriteError):
            run = self.begin(guarded, sim, limits=Limits(max_order=1000))
            for _ in range(5):
                quiet(run.step)
            with mock.patch.object(limits_module.Watch, "step", lambda *a: []):
                quiet(run._halt, "max_loss", "max_loss: by hand")
        self.assertEqual((sim._units["A"], sim._orders), (0, {}))

    def test_a_replay_that_disagrees(self):
        """A halt taken out of the record, or one its bars don't reach."""
        _, d = self.halted(told, falling(), limits=Limits(max_loss=250.0))
        path = os.path.join(d, "events.csv")
        with open(path) as f:
            text = f.read()
        with open(path, "w") as f:
            f.write("".join(line for line in text.splitlines(True) if ",halt," not in line))
        with self.assertRaisesRegex((ParityError, DataError), "didn't halt there|changed"):
            quiet(replay, d, told)

    def test_what_is_no_limit(self):
        for kw in ({"max_loss": 0}, {"max_loss": -1}, {"max_loss": 1}, {"max_order": True}, {"max_order": np.nan},
                   {"max_order_notional": "5"}, {"max_session_loss": np.inf}, {"dead_man": "5"}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                Limits(**kw)
        with self.assertRaisesRegex(TypeError, "Limits"):
            self.run_it(told, falling(), bar=BAR, limits={"max_loss": 1})
        with self.assertRaisesRegex(ValueError, "needs `calendar=`"):
            self.run_it(told, falling(), bar=BAR, limits=Limits(dead_man="1h"))
        with self.assertRaisesRegex(ValueError, "longer than a bar"):
            self.run_it(told, falling(), bar=BAR, calendar="24/7", limits=Limits(dead_man="15min"))
        self.assertEqual(repr(Limits(max_loss=0.1, dead_man="5min")), "Limits(max_loss=0.1, dead_man='5min')")

    def test_a_run_without_limits_is_what_it_was(self):
        run = self.run_it(told, falling(), bar=BAR)
        with open(os.path.join(run.run_dir, "run.toml")) as f:
            text = f.read()
        self.assertNotIn("limits", text)
        self.assertTrue(text.endswith('[broker]\nname = "paper"\n'))
        other = self.run_it(told, falling(), bar=BAR, limits=Limits(max_loss=0.9))
        for name in ("events.csv", "trades.csv", "fills.csv", "closes.csv", "days.csv"):
            with open(os.path.join(run.run_dir, name)) as a, open(os.path.join(other.run_dir, name)) as b:
                self.assertEqual(a.read(), b.read(), name)


# --- ways past a limit --------------------------------------------------------------------------
class WaysPast(Halts):
    """Each is a way an order, or a position, once got past a limit or a halt, or could have."""

    def test_killed_at_every_call_and_write_with_a_limit(self):
        """At a broker, a limit in reach: whenever the runner dies, the step that reaches it sends nothing, and the
        book is flat in the end."""
        df, limits = falling(8, sl=10.0), Limits(max_loss=150.0)
        whole = SimExchange(df, bar=BAR)
        with killed_at(0, 0) as writes:
            self.halted(guarded, whole, "max_loss", broker=whole, limits=limits)
        kills = [("call", k, 0.0) for k in range(2, whole._calls + 1)]
        kills += [("write", k, part) for k in range(1, writes[0] + 1) for part in (0.0, 0.5, 1.0)]
        self.assertGreater(len(kills), 100)
        for what, k, part in kills:
            sim, d = SimExchange(df, bar=BAR), self.dir()
            sim.faults = weir.run.Faults(crash=k if what == "call" else None)
            ctx = killed_at(k, part) if what == "write" else contextlib.nullcontext()
            with ctx, contextlib.suppress(Killed, SimCrash, Halted):
                self.go(guarded, sim, d, limits=limits)
            with self.subTest(what=what, k=k, part=part):
                with self.assertRaises((Halted, Refused)):
                    self.go(guarded, sim, d, limits=limits)
                self.assertEqual((sim._units.get("A", 0), sim._orders), (0, {}))
                self.assertLessEqual([o.reason for o in sim.received].count("entry"), 1)
                self.assertEqual([int(e["t"]) for e in events_of(d, "halt")], [T0 + 3 * QUARTER])
                quiet(replay, d, guarded)

    def test_a_halt_cut_short_before_it_said_flatten(self):
        """The runner dies between the two lines ``halt`` and ``flatten``: whoever finishes the halt closes the book."""
        df, limits = falling(8, sl=10.0), Limits(max_loss=150.0)
        for by_hand in (False, True):
            sim, d, real = SimExchange(df, bar=BAR), self.dir(), runner_module.Runner._event

            def dies(run, event, *args, **kwargs):
                if event == "flatten":
                    raise Killed
                return real(run, event, *args, **kwargs)
            with mock.patch.object(runner_module.Runner, "_event", dies), self.assertRaises(Killed):
                self.go(guarded, sim, d, limits=limits)
            self.assertEqual(sim._units["A"], 100)
            sim._reports.append(weir.run.desk.replace(sim.executed[0], qty="nan"))  # what else goes wrong changes nothing
            if by_hand:
                quiet(halt, d, broker=sim)  # without `flatten`: what the limit had decided still counts
            else:
                with self.assertRaises(Refused):
                    self.go(guarded, sim, d, limits=limits)
            self.assertEqual((sim._units["A"], sim._orders), (0, {}))

    def test_a_halt_finished_later_tells_of_the_stop_there_is(self):
        """The stop that protects the position is found at the venue before the halt is said to be over."""
        sim, d = SimExchange(told_bars(12, {1: 1}, sl=90.0), bar=BAR), self.dir()
        run = self.begin(guarded, sim, d)
        for _ in range(4):
            quiet(run.step)
        halting.ask(d, False)
        with mock.patch.object(runner_module.Runner, "_act", side_effect=Killed), self.assertRaises(Killed):
            quiet(run.until_end)
        with self.assertRaises(Refused):
            self.go(guarded, sim, d)
        self.assertEqual(events_of(d, "halted")[-1]["detail"], "the entries are cancelled; open: 100.0 of A")
        self.assertEqual([o.order.reason for o in sim._orders.values()], ["stop"])

    def test_the_order_that_reached_the_limit_after_a_clear(self):
        """Cleared at once, the halt doesn't let through the very order that caused it."""
        sim = SimExchange(told_bars(10, {3: 1}), bar=BAR)
        _, d = self.halted(told, sim, "max_order", broker=sim, limits=Limits(max_order=50))
        self.go(told, sim, d, clear_halt=True)
        self.assertEqual(sim.received, [])

    def test_the_runners_own_order_is_checked(self):
        """A portfolio that joins sends its whole target, which can be larger than any order of the strategy."""
        @weir.portfolio(capital=100_000.0, cash_buffer=0.0)
        def drifts(t: weir.Time, open: Price, close: Price) -> weir.Weights:
            return weir.Weights(0.5, rebalance=weir.hour(t, "UTC") % 2 == 0)
        warm = panel_bars(12, "AB", 5)
        df = panel_bars(24, "AB", 5, start="2024-01-01 03:00")
        for most, sent in ((None, True), (20_000.0, False)):
            sim = SimExchange(df, bar=BAR)
            kw = {} if most is None else {"limits": Limits(max_order_notional=most)}
            if sent:
                self.go(drifts, sim, warmup=warm)
                self.assertTrue(any(float(o.qty) * 1000 > 20_000 for o in sim.received))
            else:
                _, d = self.halted(drifts, sim, "max_order_notional: the order to bring the account to what the strategy "
                                   "holds", broker=sim, warmup=warm, **kw)
                self.assertEqual(sim.received, [])
                self.assertEqual(events_of(d, "halt")[0]["t"], "")  # a replay can't find it, and doesn't look for it
                quiet(replay, d, drifts)

    def test_no_price_to_check(self):
        """A value that can't be worked out is no value below the limit."""
        from weir.run.limits import Sessions, Watch
        live = told.live()
        rows = told_bars(4, {1: 1}).drop(columns="instrument").to_dict("records")
        steps = [live.update(**r) for r in rows]
        for closes, trips in (({"A": np.nan}, ["max_order_notional"]), ({"A": 50.0}, [])):
            watch = Watch(Limits(max_order_notional=9_000), told, 1e5, Sessions())
            watch.saw({"A": 50.0} if not trips else {})
            got = watch.step(T0, ({"A": steps[1]}, 1e5, 1e5), closes, 1e5)
            self.assertEqual([x.limit for x in got], trips)
        watch = Watch(Limits(max_order_notional=9_000), told, 1e5, Sessions())
        watch.saw({"A": 100.0})  # a bar without prices: the last one that had them counts
        self.assertEqual(len(watch.step(T0, ({"A": steps[1]}, 1e5, 1e5), {"A": np.nan}, 1e5)), 1)

    def test_an_equity_that_cannot_be_read(self):
        """Nothing is opened while the venue's equity, which a limit is set on, isn't known. Protection goes on."""
        class Blind(SimExchange):
            said = "nan"

            def account(self):
                real = super().account()
                if self.said is None:
                    raise ConnectionError("no route")
                return real if self.said == "" else weir.run.Account(self.said, "0")
        for said in ("nan", "inf", "n/a", None):
            sim = Blind(told_bars(14, {1: 1, 8: 1}, out=[5], sl=90.0), bar=BAR)
            sim.said = said
            self.go(guarded, sim, limits=Limits(max_loss=0.5))
            self.assertEqual(sim.received, [], said)
        sim = Blind(told_bars(14, {1: 1}, sl=90.0), bar=BAR)  # it goes blind with a position open
        sim.said = ""
        run = self.begin(guarded, sim, limits=Limits(max_loss=0.5))
        for _ in range(2):
            quiet(run.step)
        sim.said = None
        quiet(run.until_end)
        self.assertEqual([o.reason for o in sim.received], ["entry", "stop"])

    def test_a_night_counts_at_the_venue_too(self):
        """The venue's session begins with its last equity of the one before."""
        n = 100
        df = told_bars(n, {1: 1}, prices={i: (60.0, 61.0, 59.0, 60.0) for i in range(96, n)})  # 40 lower overnight
        sim = SimExchange(df, bar=BAR)
        run = self.begin(told, sim, limits=Limits(max_session_loss=3000.0))
        with mock.patch.object(limits_module.Watch, "step", lambda *a: []), self.assertRaisesRegex(
                Halted, "max_session_loss: the venue's equity"):
            quiet(run.until_end)
        self.assertEqual(sim._units["A"], 0)

    def test_a_disk_that_stays_full(self):
        """Nothing more can be written, and the book is closed all the same: by the runner, and by ``weir halt``."""
        for by_hand in (False, True):
            sim, d, real, state = SimExchange(falling(sl=10.0), bar=BAR), self.dir(), journal._File._put, [False]

            def full(self_, text):
                state[0] |= "max_loss:" in text
                if state[0]:
                    raise weir.run.WriteError(f"{self_.path} can't be written: No space left on device")
                return real(self_, text)
            with mock.patch.object(journal._File, "_put", full):
                if by_hand:
                    run = self.begin(guarded, sim)
                    for _ in range(4):
                        quiet(run.step)
                    run.close()
                    state[0] = True
                    with mock.patch.object(halting, "ask", side_effect=OSError(28, "No space left on device")), \
                            self.assertRaisesRegex(weir.run.WriteError, "carried out all the same.*the book is flat"):
                        halt(d if False else run.run_dir, flatten=True, broker=sim)
                else:
                    with self.assertRaises(weir.run.WriteError):
                        self.go(guarded, sim, d, limits=Limits(max_loss=250.0))
            self.assertEqual((sim._units["A"], sim._orders), (0, {}))

    def test_two_runs_on_one_account(self):
        """A halt, flattening or not, leaves the other run's orders alone."""
        for flatten in (False, True):
            for dedicated in (False, True):
                sim = SimExchange(told_bars(30, {1: 1}, sl=90.0), bar=BAR)
                run = self.begin(guarded, sim, dedicated=dedicated)
                for _ in range(5):
                    quiet(run.step)
                sim.submit(weir.run.Order("other.0", "A", "buy", "5", "limit", "50", "gtc", reason="theirs"))
                halting.ask(run.run_dir, flatten)
                with self.assertRaises(Halted):
                    quiet(run.until_end)
                self.assertIn("other.0", sim._orders)
                self.assertEqual(sim._units["A"], 0 if flatten else 100)

    def test_a_fill_that_crosses_the_halt(self):
        """The cancel is on its way as the entry fills: the halt waits for the venue's word, and closes what came. Its stop isn't
        known yet, so it is closed without ``flatten`` too (the owner's decision 10; design 0034, §15)."""
        for flatten in (False, True):
            sim = Pieces(told_bars(12, {3: 1}), bar=BAR, pieces={"entry": [60]}, wait=1,
                         faults=weir.run.Faults(latency="6min"))
            run = self.begin(told, sim)
            for _ in range(4):
                quiet(run.step)  # the entry is on its way
            halting.ask(run.run_dir, flatten)
            with mock.patch.object(runner_module, "CLOSING_S", 3600.0), self.assertRaises(Halted) as e:
                quiet(run.until_end)
            self.assertEqual([o for o in sim._orders.values() if not o.order.reduce_only], [])
            self.assertEqual(sim._units["A"], 0, str(e.exception))
            self.assertEqual([x.side for x in sim.executed], ["buy", "sell"])
            self.assertEqual([x["instrument"] for x in events_of(run.run_dir, "flatten")], [""] if flatten else ["A"])

    def test_an_exit_on_its_way_is_left_alone(self):
        """A halt without ``flatten`` cancels nothing that makes a position smaller."""
        sim = SimExchange(told_bars(12, {1: 1}, out=[5]), bar=BAR, faults=weir.run.Faults(latency="2min"))
        run = self.begin(told, sim)
        for _ in range(6):
            quiet(run.step)
        self.assertEqual(sim.received[-1].reason, "exit")
        halting.ask(run.run_dir, False)
        with self.assertRaises(Halted):
            quiet(run.until_end)
        sim.pass_time("10min")
        self.assertEqual(sim._units["A"], 0)

    def test_executions_that_cannot_be(self):
        """More than was ordered, of another side or instrument, or no number: the run halts and trusts no book."""
        for n, change in enumerate(({"exec_id": "x9"}, {"exec_id": "x9", "side": "sell"}, {"exec_id": "x9", "qty": "nan"},
                                    {"exec_id": "x9", "instrument": "B"}, {"exec_id": "x9", "qty": "-100"},
                                    {"exec_id": "x9", "price": "inf"})):
            sim = SimExchange(told_bars(10, {1: 1}), bar=BAR)
            run = self.begin(told, sim)
            for _ in range(4):
                quiet(run.step)
            sim._out.append(weir.run.desk.replace(sim.executed[0], **change))
            with self.subTest(change=change), self.assertRaisesRegex(Halted, "executions: the venue reported x9"):
                quiet(run.until_end)
            self.assertEqual([o.reason for o in sim.received], ["entry"])

    def test_a_clock_set_back(self):
        """An order whose time is over stays over."""
        class Back(SimExchange):
            by = 0

            def clock(self):
                return super().clock() - self.by
        sim = Back(told_bars(10, {3: 1}), bar=BAR)
        run = self.begin(told, sim, clock_tolerance="2h")
        for _ in range(3):
            quiet(run.step)
        now = run._time()
        sim.by = 3_600_000_000
        self.assertGreaterEqual(run._time(), now)
        self.assertEqual(run._clock(), sim.now - sim.by)

    def test_an_entry_that_waits_for_a_newer_cost(self):
        """While its cost is too old (``Costs(max_age=)``) the backtest can't fill it, so the venue doesn't have it."""
        @strategy(size=units(10))
        def rests(open: Price, high: Price, low: Price, close: Price, go: weir.Ratio, slip: Price) -> Orders:
            return Orders(entry=go, entry_type=weir.limit(95.0), costs=weir.Costs(slippage=slip, max_age=2))
        df = told_bars(20, {2: 1}, prices={9: (100.0, 101.0, 94.0, 100.0)})
        df["slip"] = [0.0 if i < 4 or i >= 12 else np.nan for i in range(20)]
        for restart in (None, 9, 10, 14):
            sim, d = SimExchange(df, bar=BAR), self.dir()
            if restart:
                run = self.begin(rests, sim, d)
                for _ in range(restart):
                    quiet(run.step)
                run._abandon()
            self.go(rests, sim, d)
            with self.subTest(restart=restart):
                self.assertEqual(sim.executed, [])
                self.assertEqual({o.reason for o in sim.received}, {"entry"})
                self.assertGreater(len(sim.received), 1)  # it is there again once the cost is
                self.assertEqual(len(sim._orders), 0)  # taken back as the run ends
                quiet(replay, d, rests)

    def test_an_old_resting_entry(self):
        """A run that comes back long after its last step, and gets no newer bar, doesn't place that step's entry."""
        @strategy(size=units(10))
        def rests(open: Price, high: Price, low: Price, close: Price, go: weir.Ratio) -> Orders:
            return Orders(entry=go, entry_type=weir.limit(99.5))

        class NoHistory(SimExchange):
            def history(self, *args):
                return []
        for wait, sent in ((None, 1), ("10min", 1), ("3h", 0)):
            sim, d = NoHistory(told_bars(40, {2: 1}), bar=BAR), self.dir()
            with mock.patch.object(SimExchange, "submit", side_effect=SimCrash), self.assertRaises(SimCrash):
                self.go(rests, sim, d)
            if wait:
                sim.pass_time(wait)
            self.begin(rests, sim, d)._abandon()
            self.assertEqual(len(sim.received), sent, wait)
            self.assertEqual(len(events_of(d, "not_sent")), 1 - sent)


class PlantedHoles(Halts):
    """Each hole, opened again, fails the test that is there for it."""

    def test_each(self):
        from weir.run.desk import Desk
        from weir.run.runner import Runner

        def blind(self_, *args):
            self_.unchecked = False

        for what, name, change, test in (
                (Desk, "let_go", lambda self_: None, "test_the_order_that_reached_the_limit_after_a_clear"),
                (Desk, "_within", lambda *a: None, "test_the_runners_own_order_is_checked"),
                (Desk, "_check_equity", blind, "test_an_equity_that_cannot_be_read"),
                (Desk, "_fresh", lambda *a: True, "test_an_old_resting_entry"),
                (Desk, "_distrust", lambda *a: None, "test_executions_that_cannot_be"),
                (Runner, "_doubt_old_costs", lambda *a: None, "test_an_entry_that_waits_for_a_newer_cost"),
                (runner_module, "unfinished", lambda *a: False, "test_a_halt_cut_short_before_it_said_flatten"),
                (runner_module, "CLOSING", (), "test_killed_at_every_call_and_write_with_a_limit")):
            with self.subTest(name), mock.patch.object(what, name, change):
                result = unittest.TestResult()
                WaysPast(test).run(result)
                self.assertTrue(result.failures or result.errors, "not caught")


# --- the dead man's timer ------------------------------------------------------------------------
class DeadMan(Halts):
    def test_a_feed_that_stops(self):
        """Bars until 02:30, then nothing till 05:00: an hour after the last one the run halts."""
        df = told_bars(20, {1: 1})
        gap = pd.concat([df.iloc[:10], df.iloc[10:].set_axis(df.index[10:] + pd.Timedelta("150min"))])
        _, d = self.halted(told, gap, "dead_man: the market was open for 3600 s without a finished bar, since "
                           "2024-01-01T02:30:00.000000Z", calendar="24/7", limits=Limits(dead_man="1h"))
        self.assertEqual(int(events_of(d, "halt")[0]["at"]), T0 + 14 * QUARTER)
        self.assertEqual(len(steps_of(d, "step")), 10)
        self.assertEqual(len(quiet(replay, d, told).halts), 1)
        self.run_it(told, gap, bar=BAR, calendar="24/7", limits=Limits(dead_man="3h"))

    def test_at_the_exchange(self):
        """The simulated clock runs on without a bar, and nobody waits."""
        class Silent(SimExchange):
            def _tell_bar(self, inst, i):
                if i < 6:
                    super()._tell_bar(inst, i)
        sim = Silent(told_bars(30, {1: 1}, sl=90.0), bar=BAR)
        start = time.monotonic()
        _, d = self.halted(guarded, sim, "dead_man", broker=sim, calendar="24/7", limits=Limits(dead_man="1h"))
        self.assertLess(time.monotonic() - start, 5)
        self.assertEqual(int(events_of(d, "halt")[0]["at"]), T0 + 10 * QUARTER)
        self.assertEqual([o.order.reason for o in sim._orders.values()], ["stop"])  # left working

    def test_a_night_does_not_count(self):
        """Only the time the market is open: 30 minutes before the close and 30 after the next open."""
        hours = Calendar.session("America/New_York", "09:30", "16:00")
        times = [t for day in ("2024-01-02", "2024-01-03", "2024-01-04")
                 for t in pd.date_range(f"{day} 09:30", f"{day} 15:45", freq=BAR, tz="America/New_York")]
        df = told_bars(len(times)).set_axis(pd.DatetimeIndex(times, name="t")).drop(columns="instrument")
        self.assertEqual(len(self.run_it(told, df, bar=BAR, calendar=hours, limits=Limits(
            dead_man="20min")).equity), 78)
        gap = df.drop(times[24:30])  # the last two bars of a day and four of the next
        self.halted(told, gap, "dead_man", calendar=hours, limits=Limits(dead_man="80min"))
        self.run_it(told, gap, bar=BAR, calendar=hours, limits=Limits(dead_man="120min"))

    def test_the_venues_own_timer(self):
        """The runner renews it; when the runner is dead the exchange cancels its entries and keeps its stops."""
        @strategy(size=units(10))
        def rests(open: Price, high: Price, low: Price, close: Price, go: weir.Ratio) -> Orders:
            return Orders(entry=go, entry_type=weir.limit(50.0))
        sim = SimExchange(told_bars(40, {2: 1}), bar=BAR)
        run = self.begin(rests, sim, calendar="24/7", limits=Limits(dead_man="1h"))
        for _ in range(12):
            quiet(run.step)
        self.assertEqual(len(sim._orders), 1)  # three hours on
        run._abandon()
        sim.pass_time("50min")
        self.assertEqual(len(sim._orders), 1)
        sim.pass_time("20min")
        self.assertEqual(len(sim._orders), 0)


# --- `weir halt` ----------------------------------------------------------------------------------
class ToDisk(SimExchange):
    """An exchange whose state outlives its process, for the tests of a runner that is killed."""

    def __init__(self, *args, path, **kw):
        super().__init__(*args, **kw)
        self.path = path

    def _call(self, name, reach=True):
        self.keep()
        super()._call(name, reach)

    def keep(self):
        with open(self.path + ".tmp", "wb") as f:
            pickle.dump(self.__dict__, f)
        os.replace(self.path + ".tmp", self.path)

    @classmethod
    def load(cls, path, **faults):
        out = cls.__new__(cls)
        with open(path, "rb") as f:
            out.__dict__.update(pickle.load(f))
        out.faults = type(out.faults)(**faults)
        return out


CHILD = """
import sys, time
sys.path[:0] = [{python!r}, {here!r}]
import warnings; warnings.simplefilter("ignore")
from test_run_limits import *
from weir.run import Faults
"""


class HaltCommand(Halts):
    def child(self, body, **kw):
        code = CHILD.format(python=PYTHON, here=HERE) + textwrap.dedent(body)
        p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)
        self.addCleanup(lambda: (p.poll() is None and p.kill(), p.communicate()))
        return p

    def until(self, what, seconds=30):
        end = time.monotonic() + seconds
        while not what():
            self.assertLess(time.monotonic(), end, "too long")
            time.sleep(0.05)

    def feed(self, n=10):
        path = os.path.join(self.tmp, "feed.csv")
        told_bars(n, {1: 1}).drop(columns="instrument").to_csv(path)
        return path

    def test_a_healthy_runner(self):
        """A real process on a live feed halts itself at its next look."""
        path, d = self.feed(), self.dir()
        p = self.child(f"""
            from weir.run import FollowBars
            try:
                Runner(told, bars=FollowBars({path!r}), run_dir={d!r}, bar=BAR).forever()
            except Halted as e:
                sys.exit(e.code)
        """)
        self.until(lambda: os.path.exists(os.path.join(d, "steps")) and len(steps_of(d, "step")) == 10)
        start = time.monotonic()
        self.assertIn("the runner halted itself: operator", halt(d))
        self.assertLess(time.monotonic() - start, 5)
        self.assertEqual(p.wait(10), 7)
        self.assertFalse(os.path.exists(os.path.join(d, "HALT")))
        self.assertEqual([e["event"] for e in events_of(d, "halt", "open", "halted")], ["halt", "open", "halted"])
        self.assertRegex(events_of(d, "open")[0]["detail"], r"the model holds 100\.0, last close 100\.0")
        self.assertEqual(quiet(replay, d, told).halts[0][1], "operator: `weir halt`")

    def test_a_runner_that_is_gone(self):
        run = self.run_it(told, falling(), bar=BAR)
        self.assertIn("a paper run", halt(run.run_dir))
        with self.assertRaisesRegex(Refused, "is halted .operator"):
            self.run_it(told, falling(), run_dir=run.run_dir)
        self.assertEqual(len(quiet(replay, run.run_dir, told).halts), 1)
        self.run_it(told, falling(30), run_dir=run.run_dir, clear_halt=True)

    def test_a_run_at_the_exchange_that_is_gone(self):
        for flatten in (False, True):
            sim = SimExchange(told_bars(30, {1: 1}, sl=90.0), bar=BAR)
            run = self.begin(guarded, sim)
            for _ in range(6):
                quiet(run.step)
            run.close()
            with self.assertRaisesRegex(Refused, "connector isn't known here.*NOTHING WAS CANCELLED"):
                halt(run.run_dir, flatten=flatten)
            said = halt(run.run_dir, flatten=flatten, broker=sim)
            self.assertIn("every order is cancelled; the book is flat" if flatten else "open: 100.0 of A", said)
            self.assertEqual((sim._units["A"], len(sim._orders)), (0, 0) if flatten else (100, 1))
            self.assertEqual(len(fills_of(run.run_dir)), 1 + flatten)
            with self.assertRaisesRegex(Refused, "is halted"):
                self.go(guarded, sim, run.run_dir)
            run = self.go(guarded, sim, run.run_dir, clear_halt=True)
            self.assertEqual([o.reason for o in sim.received], ["entry", "stop"] + ["sync"] * flatten)
            quiet(replay, run.run_dir, guarded)

    def test_a_runner_stuck_in_a_call(self):
        """It is stopped, its lock taken, the book closed on what the exchange has, and all of it written."""
        d, path = self.dir(), os.path.join(self.tmp, "venue")
        p = self.child(f"""
            sim = ToDisk(told_bars(30, {{1: 1}}, sl={{0: 90.0, 8: 91.0}}), bar=BAR, path={path!r},
                         faults=Faults(hang="amend"))
            Runner(guarded, bars=sim, broker=sim, run_dir={d!r}, bar=BAR).until_end()
        """)
        self.until(lambda: os.path.exists(os.path.join(d, "events.csv")) and events_of(d, "amended"))
        time.sleep(0.3)
        with self.assertRaises(Locked):
            journal.Lock(d)
        sim = ToDisk.load(path)
        said = halt(d, flatten=True, broker=sim, wait="500ms")
        self.assertIsNotNone(p.poll())  # it is dead when the command comes back
        self.assertIn("the book is flat", said)
        self.assertEqual((sim._units["A"], len(sim._orders)), (0, 0))
        self.assertEqual([r["side"] for r in fills_of(d)], ["buy", "sell"])
        self.assertEqual([e["event"] for e in events_of(d, "halt", "flatten", "halted")], ["halt", "flatten", "halted"])

    def test_held_from_another_machine(self):
        """The command never writes beside a live writer, and stops nothing it can't see."""
        run = self.begin(told, SimExchange(told_bars(9), bar=BAR))
        run.step()
        before = events_of(run.run_dir)
        for who, says in (({"host": "elsewhere", "pid": os.getpid()}, "on elsewhere"),
                          ({"host": journal.hostname(), "pid": 2 ** 22 + 5}, "can't see it"), ({}, "can't see it")):
            with mock.patch.object(halting, "holder", lambda d: who), self.assertRaisesRegex(Locked, says):
                halt(run.run_dir, wait="0s")
            self.assertEqual(events_of(run.run_dir), before)
        with self.assertRaisesRegex(Locked, "this very process"):
            halt(run.run_dir, wait="0s")
        run._abandon()

    def test_without_the_brokers_keys(self):
        class Keyed(SimExchange):
            secrets = ("token",)
        env = {k: v for k, v in os.environ.items() if not k.startswith("WEIR_SIM")}
        sim = Keyed(told_bars(20, {1: 1}, sl=90.0), bar=BAR)
        with mock.patch.dict(os.environ, {"WEIR_SIM_TOKEN": "a key for tests"}):
            run = self.begin(guarded, sim)
            for _ in range(5):
                quiet(run.step)
            run.close()
        calls = sim._calls
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                weir.run.secrets, "default_path", lambda: os.path.join(self.tmp, "none.toml")):
            with self.assertRaisesRegex(Refused, "needs `token`: set WEIR_SIM_TOKEN .*NOTHING WAS CANCELLED"):
                halt(run.run_dir, flatten=True, broker=sim)
        self.assertEqual(sim._calls, calls)
        self.assertEqual(len(events_of(run.run_dir, "halt")), 1)  # but it is halted

    def test_nothing_to_halt(self):
        with self.assertRaisesRegex(Refused, "not a run directory"):
            halt(self.tmp)

    def test_from_a_shell(self):
        run = self.run_it(told, falling(), bar=BAR)
        with contextlib.redirect_stdout(open(os.devnull, "w")):
            self.assertEqual(main(["halt", run.run_dir]), 0)
            with contextlib.redirect_stderr(open(os.devnull, "w")):
                self.assertEqual(main(["halt", self.tmp]), 5)


class ByCommand(Halts):
    STRATEGY = """
        from weir import Orders, Price, strategy, units
        @strategy(size=units(100), capital=100_000)
        def buys(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0)
    """

    def test_the_settings_file_and_the_exit_codes(self):
        with open(os.path.join(self.tmp, "s.py"), "w") as f:
            f.write(textwrap.dedent(self.STRATEGY))
        falling().drop(columns=["instrument", "go", "out", "sl", "tp"]).to_csv(os.path.join(self.tmp, "bars.csv"))
        conf = os.path.join(self.tmp, "live.toml")
        with open(conf, "w") as f:
            f.write('strategy = "s.py"\nrun = "r"\nbar = "15min"\n[bars]\npath = "bars.csv"\n'
                    '[limits]\nmax_loss = 0.0025\nmax_order = 100\n')

        def weir_(*args):
            return subprocess.run([sys.executable, "-W", "ignore", "-m", "weir", *args], capture_output=True, text=True,
                                  env={**os.environ, "PYTHONPATH": PYTHON})
        d = os.path.join(self.tmp, "r")
        p = weir_("run", "--config", conf)
        self.assertEqual(p.returncode, 7, p.stderr)
        self.assertIn("no limit is set for dead_man", p.stderr)
        self.assertIn("was halted by max_loss", p.stderr)
        self.assertEqual(weir_("run", "--config", conf).returncode, 5)
        p = weir_("replay", d)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("halted at 2024", p.stdout)
        self.assertEqual(weir_("run", d, "--clear-halt").returncode, 7)  # max_loss again
        p = weir_("halt", d, "--flatten")
        self.assertEqual((p.returncode, p.stdout[:20]), (0, "halted: a paper run:"))
        with open(os.path.join(d, "run.toml"), encoding="utf-8") as f:
            self.assertIn("[limits]\nmax_order = 100.0\nmax_loss = 0.0025\n", f.read())

    def test_it_cannot_be_cleared_in_the_file(self):
        from weir.run import config
        path = os.path.join(self.tmp, "c.toml")
        with open(path, "w") as f:
            f.write("clear_halt = true\n")
        with self.assertRaisesRegex(ValueError, "there is no setting `clear_halt`"):
            config.read(path)


# --- the watchdog -----------------------------------------------------------------------------------
class TheWatchdog(Halts):
    child, feed = HaltCommand.child, HaltCommand.feed

    def test_a_loop_that_hangs(self):
        """The feed's read never comes back: the process ends itself, and the next start finds the run halted."""
        path, d = self.feed(), self.dir()
        p = self.child(f"""
            from weir.run import FollowBars
            from unittest import mock
            real, n = FollowBars.poll, [0]
            def poll(self, timeout=0.0):
                n[0] += 1
                if n[0] > 5:
                    time.sleep(1000)
                return real(self, timeout)
            with mock.patch.object(limits_module.Sessions, "longest_bar", lambda *a: 0), mock.patch.object(
                    FollowBars, "poll", poll), mock.patch.object(Runner, "_still_alive", lambda self, now: None):
                Runner(told, bars=FollowBars({path!r}), run_dir={d!r}, bar=BAR, calendar="24/7",
                       limits=Limits(dead_man="1s")).forever()
        """)
        out, err = p.communicate(timeout=60)
        self.assertEqual(p.returncode, 7, err)
        self.assertIn("its watchdog ended it", err)
        journal.Lock(d).release()  # free
        with self.assertRaisesRegex(Halted, "dead_man: the run's loop hung"):
            self.run_it(told, told_bars(10, {1: 1}).drop(columns="instrument"), run_dir=d)
        with self.assertRaisesRegex(Refused, "is halted"):
            self.run_it(told, told_bars(10, {1: 1}).drop(columns="instrument"), run_dir=d)

    def test_it_waits_for_the_days_check(self):
        from weir.run.watchdog import Watchdog
        dog = Watchdog(self.tmp, 200_000)
        with mock.patch.object(Watchdog, "_end", side_effect=AssertionError) as end:
            with dog:
                time.sleep(0.6)
            end.assert_not_called()
            dog.stop()


# --- planted bugs --------------------------------------------------------------------------------------
class PlantedBugs(Halts):
    def caught(self, patch, cls, *names):
        result = unittest.TestResult()
        with patch:
            for name in names:
                cls(name).run(result)
        self.assertTrue(result.failures or result.errors, "not caught")

    def test_a_limit_that_clips(self):
        self.caught(mock.patch.object(limits_module.Watch, "step", lambda self, *a: []), TheLimits, "test_max_order")

    def test_a_step_too_early_or_late(self):
        self.caught(mock.patch.object(limits_module, "lost", lambda s, e, m: s - e > (m * s if m < 1 else m)),
                    TheLimits, "test_check_by_hand")

    def test_a_halt_that_is_forgotten(self):
        self.caught(mock.patch.object(runner_module, "halted", lambda events: None), TheLimits,
                    "test_a_halt_is_latched")

    def test_a_step_sent_before_its_limits(self):
        real = runner_module.Runner._booked

        def booked(self, t, rows, booked_):
            out = real(self, t, rows, booked_)
            if not self._paper and self._journal.day:
                self._send(t, booked_, rows, out)
            return out
        self.caught(mock.patch.object(runner_module.Runner, "_booked", booked), TheLimits, "test_max_order")

    def test_done_while_a_runner_holds_the_lock(self):
        """``weir halt`` must not say it is done beside a runner that hangs."""
        self.caught(mock.patch.object(halting, "_take_over", lambda d: mock.Mock()), HaltCommand,
                    "test_a_runner_stuck_in_a_call")


if __name__ == "__main__":
    unittest.main()
