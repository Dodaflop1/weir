"""The loop (design 0034, §3.1): one closed bar at a time, in one fixed order.

For each closed step (a bar of one instrument, or a cross-section the Assembler closed): the bars go to the journal,
the model runs, the step is written, and the paper broker writes the model's fills. The model never sees anything but
the bars, so ``strategy.backtest`` of the journal gives the run again; that is checked when a day ends, and only then
is the day committed.

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

import heapq
import json
import math
import os
import time
import warnings
from collections import deque
from dataclasses import dataclass

from .. import durations
from ..live import Assembler, _name_order
from . import follow as _follow
from . import program as programs
from . import state
from .book import STEP_COLUMNS, Book, Rebuild
from .expected import Grid, Missing, day_name, name_of
from .follow import FollowBars
from .errors import DataError, ParityError, Refused
from .journal import (BARS_VERSION, FORMAT, MANIFEST, OURS, OVER, Journal, Lock, Reader, begun, day_of, in_warmup,
                      read_manifest, writing)
from .orders import number
from .paper import PaperBroker
from .replay import Check, _same, committed_days, feed
from .sources import Bar, CsvBars, check_name, iso


PATIENCE_US = 200_000  # the longest wait for a bar before the runner looks up
STALL_US = 1_000_000   # a wait longer than it was meant to be by this much: the computer was asleep
IN_WARMUP = "It is a bar of the warm-up, which starts over each time: put it right there, or take it out"


@dataclass
class RunStep:
    """One closed step of a run: its bars' start, the rule that closed it (``bar`` for one instrument, else the
    Assembler's), and what the model's ``update`` returned."""
    t: object
    reason: str
    step: object


class _Journaled:
    """A live panel as the Assembler sees it, whose ``update`` is the runner's: the bars are journalled first."""

    def __init__(self, live, update):
        self._live, self.update = live, update

    def __getattr__(self, name):
        return getattr(self._live, name)


@dataclass
class _Known:
    """What the record already has of one bar, while the source gives the same bars again after a restart."""
    journal: bool = False
    revised: bool = False
    late: int = 0
    again: int = 0  # the times it was ignored as repeated or revised


class Runner:
    """Paper trading, on replayed bars or in real time.

    ``strategy`` is a ``@strategy`` or a ``@portfolio``; ``bars`` a ``CsvBars`` (or what one takes: a path or a
    frame); ``run_dir`` the directory of the run's record. A new one starts a run; one that holds a run continues it,
    however it ended (``continued`` says which), with the strategy and the settings it started with (``Refused``
    otherwise; a setting left out is the run's). The bars may then come from another file, and those the run has are
    skipped. ``bar`` is the bars' length (``"1min"``): with it the runner knows when each bar ended, and
    refuses one said to have arrived before that. ``universe`` limits the
    instruments (all of the data's by default). ``deadline`` closes a cross-section that long after its first bar,
    as ``live.assembler``'s. ``engine`` is ``"rust"`` or ``"python"``. ``instrument`` names the market of bars that
    have no ``instrument`` column: it is part of every order's id, so without it two runs of one strategy on two markets
    give their orders the same ids (the strategy's name stands in for it). ``source`` is ``weir run``'s: the strategy's
    file and its name there.

    ``calendar`` (``"24/7"``, ``"FX"``, an exchange such as ``"XNYS"``, or a ``Calendar``) says which bars to expect.
    One that isn't on its grid stops the run, a session's last bar ends at the close, and the bars that never came are
    counted and reported once per session (W0948).

    ``warmup`` (a path, a frame or a ``CsvBars``) is earlier bars. The strategy runs on them before the run begins, so
    its averages are ready, and it may begin with a profit, a loss or an open position (``start_equity``). The ledger
    and the equity begin after them.

    A bar the strategy refuses stops the run, and it can't be continued until ``skip_refused=True`` says to leave that
    bar out. ``left_out`` says, in words, what of the bars wasn't used: those that end after the time on the computer's
    clock, a file's last line without a line ending, and, at a stop, those of a feed's file that was replaced before the
    run came to them.

    ``until_end()`` runs all of the data; ``step()`` one closed step at a time, then ``close()``. On ``FollowBars`` the
    run keeps the time of day: ``forever()`` runs until ``stop()``, and ``until_end()`` takes what the feed has now.
    Bars that were there before the run started are traded like any others. A bar said to have
    arrived early by at most ``clock_tolerance`` is held until its end; earlier than that the run stops
    (``DataError``). ``ledger``, ``equity`` and ``events`` read the record so far.

    The attributes ``assembler``, ``bar_us``, ``broker``, ``fingerprint``, ``grid``, ``inputs``, ``live``,
    ``name``, ``now``, ``single``, ``source`` and ``tolerance`` are private."""

    def __init__(self, strategy, *, bars, run_dir, broker=None, bar=None, universe=None, deadline=None,
                 clock_tolerance=None, engine: str | None = None, instrument: str | None = None,
                 source: tuple | None = None, skip_refused: bool = False, calendar=None, warmup=None):
        self.strategy = strategy
        programs.check(strategy)
        self.fingerprint = programs.fingerprint(strategy)
        self.run_dir = os.fspath(run_dir)
        # the manifest of the run to continue, or None for a new one (also where one was killed before its first bar)
        old = self._old = read_manifest(self.run_dir) if self._holds_a_run() else None
        if old is not None:
            if old["run"]["format"] != FORMAT:
                raise Refused(f"{self.run_dir} holds a run of an earlier Weir, which can be replayed but not "
                              "continued: give this run a new directory")
            was, now = old["program"]["fingerprint"], f"{self.fingerprint:016x}"
            if was != now:
                raise Refused(f"{self.run_dir} ran another program: its fingerprint is {was}, `{strategy.name}`'s is "
                              f"{now}. A changed strategy needs a new directory")
        self.source = bars if isinstance(bars, (CsvBars, FollowBars)) else CsvBars(
            bars, **({} if old is None else {"tz": old["bars"].get("tz"), "time": old["bars"].get("time")}))
        self.broker = PaperBroker() if broker is None else broker
        if old is not None:
            self._agree("the bars' time zone", old["bars"].get("tz"), self.source.tz)
            self._agree("the bars' time column (`time=`)", old["bars"].get("time"), self.source.time_given)
        if not isinstance(self.broker, PaperBroker):
            raise TypeError(f"the only broker so far is the paper one, not {type(self.broker).__name__}")
        self.bar_us = programs.bar_us(strategy, bar)
        self.tolerance = durations.parse("2s" if clock_tolerance is None else clock_tolerance, zero=True)
        due = None if deadline is None else durations.parse(deadline, zero=True)
        if old is not None:
            was = old["run"]
            for name, given, value in (("bar", bar, self.bar_us), ("clock_tolerance", clock_tolerance, self.tolerance),
                                       ("deadline", deadline, due), ("engine", engine, engine)):
                key = name if name == "engine" else f"{name}_us"
                if given is not None:
                    self._agree(f"`{name}`", was.get(key), value)
            self.bar_us, self.tolerance, due = was.get("bar_us"), was["clock_tolerance_us"], was.get("deadline_us")
            engine = was["engine"]
            own = was.get("calendar")
            if calendar is not None:
                self._agree("`calendar`", own, name_of(calendar))
            elif own is not None and "@" in own:
                raise Refused(f"{self.run_dir} runs on the calendar {own.partition('@')[0]!r}, a `Calendar` of your "
                              "own: pass it again as `calendar=`")
            else:
                calendar = own
        if old is not None and warmup is not None and "warmup" not in old:
            raise Refused(f"{self.run_dir} holds a run that began without a warm-up: continue it without one, or give "
                          "this run a new directory")
        if old is not None and warmup is not None:
            path = getattr(warmup, "path", warmup)
            path = path if isinstance(path, (str, os.PathLike)) else None
            self._agree("the warm-up's file", old["warmup"].get("path"),
                        None if path is None else programs.relative(os.fspath(path), self.run_dir))
        self.grid = None
        if calendar is not None:
            if self.bar_us is None:
                raise ValueError("`calendar=` says which bars to expect, which needs their length: `bar=`")
            self.grid = self.source.grid = Grid(calendar, self.bar_us)
        if self.source.live and self.bar_us is None:
            raise Refused("a run on a live feed needs `bar=` (`--bar`): without it nothing can tell that a bar has "
                          "closed")
        # the runner's clock, in µs: when the last bar arrived, or the time of day on a live feed
        self.now = -math.inf
        self._history = None  # the warm-up's bars, for a new run
        if warmup is not None and old is None:
            self._history = warmup if isinstance(warmup, CsvBars) else CsvBars(warmup, tz=self.source.tz,
                                                                               time=self.source.time_given)
            if (self._history.instrument is None) != (self.source.instrument is None):
                raise DataError("the warm-up's bars and the run's must both name their instruments, or neither")
        self._choose(universe, instrument)
        self.inputs = self.source.given(strategy.inputs)
        if old is not None:
            self._agree("the bars' inputs", old["bars"]["inputs"], self.inputs)
        types = dict(strategy.inputs)
        self._categories = [n for n in self.inputs if types[n].is_category]
        self.source.subscribe(strategy.inputs, self.universe if self.source.instrument is not None else None,
                              self.bar_us or 0, self.name, now=_clock_us())
        try:
            self.live = strategy.live(engine=engine, **self._who())
        except ValueError as e:
            raise Refused(str(e)) from None
        self.engine = engine or _default_engine()
        self.assembler = None
        if not self.single:
            self.assembler = Assembler(_Journaled(self.live, self._closed), clock=lambda: self.now)
            if due is not None:  # the Assembler compares it with its clock: both in µs here, so exactly
                self.assembler.deadline = float(due)
        elif due is not None:
            raise TypeError("`deadline=` closes a cross-section of several instruments; this run has one")
        self._start(due, source, skip_refused)

    # --- the start -----------------------------------------------------------------------
    def _holds_a_run(self) -> bool:
        return os.path.exists(os.path.join(self.run_dir, MANIFEST)) and begun(self.run_dir)

    def _agree(self, name, was, now) -> None:
        """Refuse to continue a run with another setting than its own."""
        if was != now:
            raise Refused(f"{self.run_dir} holds a run with other settings: {name} was {was!r} and is now {now!r}. "
                          "Continue it with its own settings, or give this run a new directory")

    def _continued(self, universe, instrument) -> None:
        """``_choose`` for a run that is continued: its own instruments. The bars may lack some of them."""
        was, found = self._old, self.source.instruments
        self.single, self.universe = was["bars"].get("instrument") is not None, was["run"]["universe"]
        self.name = was["bars"]["instrument"] if self.single else self.universe[0]
        if universe is not None:
            self._agree("the universe", sorted(self.universe), sorted(universe))
        if instrument is not None:
            self._agree("the instrument", self.name, instrument)
        self._agree("whether the bars name their instrument", was["bars"]["named"], self.source.instrument is not None)
        new = [i for i in found or () if i not in self.universe]
        if new and universe is None:
            raise Refused(f"the bars have `{new[0]}`, which the run in {self.run_dir} doesn't trade: leave it out with "
                          "`universe=`, or start a new run")

    def _choose(self, universe, instrument) -> None:
        """One instrument or a panel, and which instruments."""
        if self._old is not None:
            return self._continued(universe, instrument)
        s, found = self.strategy, self.source.instruments
        portfolio = programs.is_portfolio(s)
        if found is not None and self._history is not None:
            found = sorted({*found, *self._history.instruments})
        if found is None:  # a feed can't say
            if self.source.instrument is not None and not universe:
                raise Refused("a feed can't say which instruments will come: name them with `universe=` (`--universe`)")
            found = [] if universe is None or isinstance(universe, str) else list(dict.fromkeys(universe))
        if universe is not None:
            if isinstance(universe, str):
                raise TypeError("`universe` is a list of instruments")
            universe = list(universe)
            if self.source.instrument is None:
                raise ValueError("`universe=` needs bars with an `instrument` column")
            unknown = [i for i in universe if i not in found]
            if unknown:
                raise DataError(f"the bars have no instrument {unknown[0]!r}; they have {found}")
            found = universe
        if self.source.instrument is None:  # bars of one instrument, which don't name it
            name = check_name(s.name if instrument is None else instrument)
            if not name:
                raise ValueError("`instrument=` is empty")
            self.single, self.name, self.universe = not portfolio, name, [name]
            return
        if instrument is not None:
            raise ValueError("`instrument=` is for bars that don't name theirs; these already name them: `universe=` "
                             "chooses among them")
        if not found:
            raise DataError("there are no bars")
        self.single = not portfolio and not s.sleeves
        self.name, self.universe = found[0], found
        if self.single and len(found) > 1:
            raise Refused(f"`{s.name}` trades one instrument and the bars have {len(found)}: give it "
                          f"`sleeves={len(found)}`, or choose one with `universe=`")

    def _start(self, deadline, source, skip_refused) -> None:
        d = self.run_dir
        with writing(d):
            os.makedirs(d, exist_ok=True)
        others = set(os.listdir(d)) - OURS
        if others and not {MANIFEST, OVER} & others:
            raise Refused(f"{d} has files that aren't a run's ({sorted(others)[0]}): give the run a directory of its "
                          "own")
        with writing(d):
            self._lock = Lock(d)
        try:
            if self._holds_a_run() != (self._old is not None):
                raise Locked(f"another process has just started a run in {d}")
            self._reset()
            if self._old is not None:
                self._resume(skip_refused)
                return
            history = self._history
            if history is None and in_warmup(d):
                raise Refused(f"the run in {d} was stopped in its warm-up, so it starts over: give its warm-up again, "
                              "`warmup=` (`--warmup`)")
            if history is not None:  # refused, if it must be, before the first file is written
                self._warm_from(history)
            from .. import __version__
            times = {n for n, ty in self.strategy.inputs if ty.is_time}
            kind = "portfolio" if programs.is_portfolio(self.strategy) else "strategy"
            self._journal = Journal(d, {
                "program": {"name": self.strategy.name, "kind": kind, "fingerprint": f"{self.fingerprint:016x}",
                            "source": None if source is None else programs.stored_source(*source, d)},
                "run": {"format": FORMAT, "weir": __version__, "engine": self.engine, "bar_us": self.bar_us,
                        "deadline_us": deadline,
                        "clock_tolerance_us": self.tolerance, "universe": self.universe,
                        "calendar": None if self.grid is None else self.grid.name,
                        "missing_bars": "not counted: the run has no calendar" if self.grid is None else "counted"},
                "bars": {"source": self.source.name,
                         "path": (self.source.path if self.source.path in (None, "-")
                                  else programs.relative(self.source.path, d)),
                         "format": getattr(self.source, "format", None),
                         "inputs": self.inputs,
                         "time_inputs": [n for n in self.inputs if n in times],
                         "tz": self.source.tz, "time": self.source.time_given,
                         "named": self.source.instrument is not None,
                         "instrument": self.name if self.single else None},
                "broker": {"name": self.broker.name},
                **({} if history is None else {"warmup": {
                    "bars": history.name,
                    "path": None if history.path is None else programs.relative(history.path, d)}}),
            }, self.inputs, Book(self.strategy, self.fingerprint).columns)
            self._book = Book(self.strategy, self.fingerprint, self.broker)
            self._check = self._new_check()
            self._event("start", detail=f"{self.strategy.name} on the {self.engine} engine, broker {self.broker.name}")
            if history is not None:
                self._warm_up(history)
                self._say_left_out(history, "the warm-up")
            self._say_left_out(self.source)
        except BaseException:
            self._abandon()
            raise

    def _warm_from(self, history) -> None:
        """Lay out the warm-up's bars, checking that they are this run's kind."""
        given = history.given(self.strategy.inputs)
        if given != self.inputs:
            raise DataError(f"the warm-up's bars have the inputs {given}, and the run's {self.inputs}")
        history.grid = self.grid
        history.subscribe(self.strategy.inputs, self.universe if history.instrument is not None else None,
                          self.bar_us or 0, self.name, now=_clock_us(), whole=True)

    def _warm_up(self, history) -> None:
        """Run the strategy on the bars before the run's own. They are recorded like any others, but ``trades.csv`` and
        ``fills.csv``, the ledger and the equity begin after them."""
        self._warm = math.inf
        self._check.warm = math.inf
        self._journal.sync(False)
        while bars := history.poll():
            for b in bars:
                self._release(b.arrived_us)
                self._arrive(b)
        self._release(math.inf)
        if self.assembler is not None and self.assembler.open is not None:
            self.assembler.flush(self.now)
        if self._account is None:
            raise DataError("the warm-up has no bars" + ("" if not history.torn else
                            " that can be used: its last line has no line ending, so it may be half written, and no "
                            "other bar is sure to come before it. Add a line break at its end if the file is finished"))
        t, equity, _ = self._account
        self._warm = self._check.warm = t
        n = self._warm_steps
        self._steps.clear()
        self._journal.sync(True)
        self._save(self._journal.day, t)
        self._event("warm", t, "", f"{n} steps of warm-up, equity {number(equity)}")
        self._remember([])
        self.now, self._history = -math.inf, None

    def _save(self, day, t) -> None:
        """The snapshot after the step at ``t``."""
        if self._day_start is not None:  # with the day's first step, so that it never names a day without one
            state.write_day(self.run_dir, day, self._day_start)
            self._day_start = None
        state.write_step(self.run_dir, t, self.live, self.single, (day, *self._journal.bars.mark()))

    def _say_left_out(self, source, whose="") -> None:
        """Record what of the source isn't used yet, so that a run never leaves out a bar in silence."""
        of = f" of {whose}" if whose else ""
        if source.unfinished:
            inst, t = source.unfinished[0]
            n = len(source.unfinished)
            self.left_out.append(f"{n} bar{'s' if n > 1 else ''}{of} not used{'' if whose else ' yet'}, the first of {inst!r} at {iso(t)}: "
                                 f"{'they end' if n > 1 else 'it ends'} after the time on this computer's clock. "
                                 + ("The run takes it from its own bars once it has ended" if whose else
                                    "The next start takes what has ended by then")
                                 + (". Nothing says for certain in which time zone the bars' days are, and a day can "
                                    "have 25 hours, so an hour was added: `tz=` (`--tz`) names the zone"
                                    if source.unsure else ""))
            self._event("unfinished", t, inst, self.left_out[-1])
        if source.torn:
            waits = "" if source.waits is None else (
                f" The warm-up ends before {iso(source.waits)}, the first step that may lack its bar." if whose else
                f" No step from {iso(source.waits)} on is taken without it, so that its bar isn't late.")
            self.left_out.append(f"{whose or 'the file'}'s last line, which has no line ending, so it may be half "
                                 f"written.{waits} " + ("Add a line break at its end if the file is finished" if whose
                                 else "It isn't lost: the next start takes it once it has one. If the file is "
                                 "finished, add a line break at its end"))
            self._event("unfinished", detail=self.left_out[-1])

    def _say_lost(self) -> None:
        """At a stop: record the bars of a live feed that the run hasn't used and that no later start can read, because
        their file was replaced or removed."""
        a, left = self.assembler, [*self._inbox, *(b for _, _, b in self._held)]
        waiting = set() if a is None or a._open is None else {(int(a._open.us), inst) for inst in a._open.rows}
        left += [Bar(inst, t, {}, -1, t) for t, inst in waiting]
        try:
            bars, sure = self.source._unused(left)
        except (DataError, OSError) as e:
            self._event("unused", detail=f"what the feed still had can't be read: {e}")
            return
        if self.source.replaced:
            self._replaced()
        lost = sorted({(b.t_us, b.instrument) for b in bars if (b.t_us, b.instrument) in waiting
                       or b.t_us > self._last.get(b.instrument, -math.inf)})  # an earlier one is late, wherever it is
        if lost:
            (t, inst), n = lost[0], len(lost)
            it = "them" if n > 1 else "it"
            self.left_out.append(f"{'' if sure else 'at least '}{n} bar{'s' if n > 1 else ''} of the feed not used, the first of {inst!r} at {iso(t)}: "
                                 f"the file was replaced or removed before the run came to {it}, and the feed doesn't "
                                 f"have {it} now, so the next start can't take {it}. Put {it} back in the file before "
                                 "you start the run again")
            self._event("unused", t, inst, self.left_out[-1])
        elif not sure:
            self.left_out.append("bars of the feed may not have been used: the file was replaced or removed before the "
                                 "run came to its end, and too many lines can't be read to tell which bars the feed "
                                 "still has. The next start takes only what is in the file now")
            self._event("unused", detail=self.left_out[-1])

    def _new_check(self) -> Check:
        return Check(self.strategy, self.run_dir, inputs=self.inputs, instrument=self.name if self.single else None,
                     engine=self.engine)

    def _reset(self) -> None:
        self._missing = None if self.grid is None else Missing(self.grid, self.universe)
        self.left_out: list = []   # what of the source isn't used yet, in words
        self._dropped: set = set()  # (instrument, start) of refused bars the run was told to go on without
        self._journal = None
        self._last: dict = {}      # instrument -> the start of its last bar taken
        self._ended: dict = {}     # instrument -> that bar's end
        self._seen: dict = {}      # instrument -> {start: its values}, to tell a repeated bar from a late one
        self._held: list = []      # bars that came before their end: (end, order, bar)
        self._order = 0
        self._refused: set = set()
        self._steps: deque = deque()
        self._inbox: deque = deque()  # bars the source gave that aren't taken yet
        self._stopping = False
        self._looked = None  # when a live feed was last looked at
        self._counts = dict.fromkeys(("late", "refused"), 0)
        self._equity: list = []
        self._ledger: list = []
        self._account = None       # (t, equity, cash) of the last step
        self._warm = -math.inf     # the last step of the warm-up: infinity while it runs
        self._warm_account = None  # the account then
        self._warm_steps = 0
        self._days: set = set()
        self._day_start = None   # the book as the open day began, until the day's first step is written
        self._unchecked = False  # a step written since the open day was last checked
        self._known: dict = {}     # (instrument, start) -> what the record had of it when the run was continued
        self._closed_run = False

    def _who(self) -> dict:
        """What names the live object's instruments, and so its orders' ids: a run's own."""
        if not self.single:
            return {"universe": self.universe}
        return {"instrument": self.name} if any(ty.is_time for _, ty in self.strategy.inputs) else {}

    def _event(self, event, t=None, instrument="", detail="") -> None:
        self._journal.events.write([["" if self.now == -math.inf else str(int(self.now)), event,
                                     "" if t is None else str(t), instrument, detail]])

    # --- continuing a run -----------------------------------------------------------------
    def _resume(self, skip_refused) -> None:
        """§3.3: put the files right, take the snapshot, and give the strategy the bars of the journal after it: all of
        them without one. Each step must be what the run wrote; the last one is finished if the run was cut short in
        it."""
        d = self.run_dir
        self._journal = j = Journal(d, None, self.inputs, Book(self.strategy, self.fingerprint).columns)
        events = [dict(zip(("at", "event", "t", "instrument", "detail"), r)) for r in j.events.rows]
        failed = next((e["detail"] for e in events if e["event"] == "parity"), None)
        if failed is not None:
            raise ParityError(f"the run in {d} was stopped by a difference from its backtest, so it can't be "
                              f"continued: {failed}")
        left_out = {int(e["t"]) for e in events if e["event"] == "left_out" and not e["instrument"]}
        refused = {int(e["t"]): e["detail"] for e in events if e["event"] == "refused"}
        waiting = [t for t in refused if t not in left_out]
        if waiting and not skip_refused:
            raise Refused(f"the strategy refused the bar at {iso(waiting[0])} and the run stopped "
                          f"({refused[waiting[0]]}). Say `skip_refused=True` (`--skip-refused`) to go on "
                          "without that bar")
        committed, open_day = committed_days(d)
        state.check_bars(d)
        days = j.recorded_days()
        gone = [x for x in committed if x not in days]
        if gone:
            raise DataError(f"{d} has no bars of {gone[0]}, which days.csv has as finished")
        if any(x not in committed for x in days[:-1]):
            raise DataError(f"days.csv of {d} has lost a day: {[x for x in days if x not in committed][0]}")
        self._refused = set(refused)
        self._check = self._new_check()
        self._book = Book(self.strategy, self.fingerprint, self.broker)
        warm = next((e for e in events if e["event"] == "warm"), None)
        if warm is not None:
            self._warm = self._check.warm = int(warm["t"])
        torn = []
        if days:
            j.open_day(days[-1], again=True)
            cut = 0 if self.single else self._unclosed()
            if cut:
                j.bars.drop(cut)
                torn = [f"bars/{days[-1]}.csv"]
            if not j.bars.rows:
                j.remove_day(days.pop())
                if days:
                    j.open_day(days[-1], again=True)
        torn = sorted({*torn, *(os.path.relpath(f.path, d).replace(os.sep, "/") for f in j.files() if f.cut)})
        from .. import __version__
        version = next((e["detail"].partition(",")[0] for e in reversed(events) if e["event"] == "restart"),
                       f"Weir {self._old['run']['weir']}")
        snapshot, why = None, ""
        if days:
            try:
                snapshot = self._snapshot(days)
                self._go_on(snapshot[0])
            except state.Unusable as e:
                snapshot, why = None, f"; from the first bar, because {e}"
        try:
            steps, refusal = self._run_again(days, snapshot)
        except ParityError as e:
            if version != f"Weir {__version__}":
                raise ParityError(f"{e}. The run was made with {version} and this is Weir {__version__}: go on with "
                                  "the version it was made with, or start a new run") from e
            raise
        self._days = set(committed)
        self._unchecked = bool(days) and (days[-1] not in committed or days[-1] == open_day)
        marks = list(committed.values())[-1] if committed else {"closes_bytes": "0", "events_bytes": "0"}
        self._counts = {"late": j.closes.count("late", int(marks["closes_bytes"])),
                        "refused": j.events.count("refused", int(marks["events_bytes"]))}
        self._remember(events)
        self._event("restart", detail=f"Weir {__version__}, {steps} steps run again{why}"
                    + (f"; cut off an unfinished end of {', '.join(torn)}" if torn else ""))
        for t in waiting:
            self._event("left_out", t, "", "the run goes on without the bar the strategy refused")
        self._dropped = {(e["instrument"], int(e["t"])) for e in events if e["event"] == "left_out" and e["instrument"]}
        for inst, t in dict.fromkeys((e["instrument"], int(e["t"])) for e in events if e["event"] == "rejected"):
            if skip_refused and (inst, t) not in self._dropped and t not in self._seen.get(inst, ()):
                self._dropped.add((inst, t))
                self._event("left_out", t, inst, "the run goes on without this bar")
        self._say_left_out(self.source)
        if refusal is not None:
            self._finish(f"refused: {refusal}")
            raise refusal

    def _unclosed(self) -> int:
        """The rows at the journal's end of a cross-section that isn't known to be whole: the Assembler's close is
        written after its bars and before the model runs, so the model never saw them."""
        rows, closes = self._journal.bars.rows, self._journal.closes.rows
        last = next((r[0] for r in reversed(closes) if r[1] == "close"), None)
        n = 0
        while n < len(rows) and rows[len(rows) - 1 - n][0] != last:
            n += 1
            if last is not None and int(rows[len(rows) - n][0]) < int(last):
                raise DataError(f"{self.run_dir}: closes.csv has a cross-section that the bars journal doesn't")
        return n

    def _snapshot(self, days) -> tuple:
        """The run's snapshot, and what the model gave from the start of its day to it, by day: ``{t: step}``, as the
        run wrote it. ``Unusable`` when the files don't go with it."""
        s = state.read(self.run_dir, self.strategy, self.fingerprint, self.engine, self.single,
                       self._who().get("instrument"))
        if s.day not in days:
            raise state.Unusable(f"{state.DAY} is of a day that the bars journal doesn't have")

        def times(day):
            return [t for t in dict.fromkeys(int(r[0]) for r in self._bars_of(day, days)) if t not in self._refused]
        before = max((d for d in days if d < s.day), default=None)
        if s.t > max((t for day in days[days.index(s.day):] for t in times(day)), default=-1):
            raise state.Unusable(f"{state.STEP} is ahead of the bars journal")
        if before is not None and times(before) and s.t < times(before)[-1]:
            raise state.Unusable(f"{state.STEP} is older than {state.DAY}")
        written, held = {}, dict(s.held)
        for day in days[days.index(s.day):]:
            starts, steps = dict(held), {}
            want = [t for t in times(day) if t <= s.t]
            if want:
                try:
                    steps = self._written(day, held, s.t)
                except ValueError as e:
                    raise state.Unusable(f"the outputs of {day} can't be read: {e}") from None
            if list(steps) != want:
                raise state.Unusable(f"the outputs of {day} don't go up to {state.STEP}")
            written[day] = starts, steps
        return s, written

    def _bars_of(self, day, days) -> list:
        """The rows of a day's bars."""
        if day == days[-1]:
            return self._journal.bars.rows
        return Reader(self._journal.path("bars", f"{day}.csv"), ("t", "instrument", *self.inputs), BARS_VERSION).read()

    def _go_on(self, s) -> None:
        """Take the live object of a snapshot, and the orders and trades as its day began."""
        self.live = s.live
        if self.assembler is not None:
            self.assembler.live._live = s.live
        self._book = s.book
        self._book.broker = self.broker

    def _written(self, day, held, until):
        """The model's steps of a day as the run wrote them, up to ``until``: ``{t: step}``, as ``_booked`` takes them.
        ``held``: a portfolio's units before the day, brought to its end."""
        import pandas as pd
        columns = self._journal.output_columns
        rows = self._journal.output.rows if day == self._journal.day else Reader(
            self._journal.path("outputs", f"{day}.csv"), columns).read()
        rows = [r for r in rows if int(r[0]) <= until]
        if not rows:
            return {}
        index = pd.to_datetime([int(r[0]) for r in rows], unit="us", utc=True)
        if not self.single:
            index = pd.MultiIndex.from_arrays([index, pd.Index([r[1] for r in rows], dtype=object)])
        frame = pd.DataFrame([list(map(float, r[2:])) for r in rows], columns=list(columns[2:]), index=index)
        again = Rebuild(self.strategy, self.name if self.single else None)
        again.held = held
        return dict(again.steps(frame, 0, len(frame)))

    def _run_again(self, days, snapshot) -> tuple:
        """Every step of the journal against the files: how many the model ran again, and the error of a last bar the
        strategy refuses, when the run was killed before it could say so. The days before the snapshot's are only read,
        and the steps up to the snapshot are taken as the run wrote them, to bring the orders and trades up to it."""
        j, n, refusal = self._journal, 0, None
        # the last day is checked as a whole when it ends, from the state the days before it left
        snapshot, before = (None, {}) if snapshot is None else snapshot
        start = (self._book.copy(), {})
        trades, fills, whole = [], [], (0, 0)
        if snapshot is not None:  # what the days before it wrote
            trades = [r for r in j.trades.rows if r[2][:10] < snapshot.day]
            fills = [r for r in j.fills.rows if r[1][:10] < snapshot.day]
            self._ledger, whole = list(trades), (len(trades), len(fills))
        for day in days:
            last_day = day == days[-1]
            bars = self._bars_of(day, days)
            if snapshot is not None and day < snapshot.day:
                for _ in self._cross_sections(bars):
                    pass
                for r in Reader(j.path("steps", f"{day}.csv"), STEP_COLUMNS).read():
                    if r[1] == "step":
                        self._stepped(int(r[0]), float(r[10]), float(r[11]))
                continue
            held, written = before.get(day, ({}, {}))
            if last_day:  # the live object may be past the day's start already
                start = (self._book.copy(), held if written else self._held_units())
                self._day_start = state.day_start(*start, j.trades.mark_at(len(trades)), j.fills.mark_at(len(fills)))
            outputs, steps, done = [], [], (0, 0)
            for t, rows in self._cross_sections(bars):
                if t in self._refused:
                    continue
                done, whole = (len(outputs), len(steps)), (len(trades), len(fills))
                try:
                    booked = written[t] if t in written else self._as_booked(self._update(t, rows))
                except (KeyError, TypeError, ValueError) as e:
                    if last_day and int(bars[-1][0]) == t and len(j.output.rows) == len(outputs):
                        refusal, whole = self._refuse(t, e), (len(trades), len(fills))
                        done = (len(outputs), len(steps))
                        break
                    raise ParityError(f"the strategy refuses the bar at {iso(t)}, which the run traded on: {e}") from e
                try:
                    out = self._booked(t, rows, booked)
                except (KeyError, IndexError) as e:
                    raise DataError(f"the bars journal of {self.run_dir} doesn't have all the bars of {iso(t)} "
                                    f"({e})") from e
                n += t not in written
                outputs += out.outputs
                steps += out.steps
                trades += out.trades
                fills += out.fills
            if last_day:
                self._complete(j.output, day, outputs, done[0])
                self._complete(j.steps, day, steps, done[1])
            else:
                _same("outputs", day, j.output_columns,
                          Reader(j.path("outputs", f"{day}.csv"), j.output_columns).read(), outputs)
                _same("steps", day, STEP_COLUMNS, Reader(j.path("steps", f"{day}.csv"), STEP_COLUMNS).read(), steps)
        self._complete(j.trades, "", trades, whole[0])
        self._complete(j.fills, "", fills, whole[1])
        self._check.resume(days[:-1], self._refused, *start)
        if self._account is not None:
            self._save(days[-1], self._account[0])
        return n, refusal

    def _held_units(self) -> dict:
        """The units by instrument, which a check goes on from: a portfolio's, or those of a strategy with account rules
        (``Book.held``)."""
        return dict(self.live._held) if self._book.portfolio else self._book.held()

    def _complete(self, file, day, want, whole) -> None:
        """Compare a file with the steps run again, and write what the last step had not. ``whole``: the rows of the
        steps before it, which must all be there."""
        got = file.rows
        what = os.path.basename(os.path.dirname(file.path)) if day else os.path.basename(file.path)[:-4]
        _same(what, day or "the run", file.columns, got, want[:max(len(got), whole)])
        file.write(want[len(got):])

    def _cross_sections(self, bars):
        """``(t, {instrument: values})`` of the journal's rows."""
        # a day may be an hour shorter; the source knows better if it gives the last bar again
        length = self.bar_us or 0
        length -= 3_600_000_000 if length >= 86_400_000_000 else 0
        i = 0
        while i < len(bars):
            t, rows = bars[i][0], {}
            while i < len(bars) and bars[i][0] == t:
                try:
                    values = dict(zip(self.inputs, map(float, bars[i][2:])))
                except ValueError as e:
                    raise DataError(f"the bars journal of {self.run_dir} is damaged: {e}") from None
                rows[bars[i][1]] = values
                i += 1
            t = int(t)
            for inst, values in rows.items():
                self._seen.setdefault(inst, {})[t] = tuple(values.values())
                self._last[inst] = t
                self._ended[inst] = t + length
            yield t, rows

    def _remember(self, events) -> None:
        """What to skip when the source gives bars the run has had, and where the Assembler was."""
        self._know(events)
        if self.assembler is not None and self._last:
            self.assembler._last = max(self._last.values())
        if self.grid is not None and self._last:
            self._ended = {inst: self.grid.bar(t)[1] for inst, t in self._last.items()}
            self._count_again(events)

    def _replaced(self) -> None:
        """A feed's file was replaced by another, which is read from its beginning: it may have bars of the first."""
        for path, since in self.source.replaced:
            lost = "" if since is None else (f". Lines added to the first one after {iso(since)} may not have been "
                                             "read")
            self._event("replaced", detail=f"{os.path.basename(path)} was replaced by another file, which is read from "
                        f"its beginning{lost}")
        self.source.replaced.clear()
        self._know(self.events)

    def _know(self, events) -> None:
        self._known = {}

        def known(inst, t) -> _Known:
            return self._known.setdefault((inst, int(t)), _Known())
        for inst, seen in self._seen.items():
            for t in seen:
                known(inst, t).journal = True
        for r in Reader(self._journal.closes.path, self._journal.closes.columns).read():
            if r[1] == "late":
                known(r[4], r[0]).late += 1
        for e in events:
            if e["event"] in ("repeated", "revised"):
                k = known(e["instrument"], e["t"])
                k.again += 1
                k.revised |= e["event"] == "revised"

    def _count_again(self, events) -> None:
        """The missing bars of the session the journal ends in, as the run had counted them."""
        told = {}
        for e in events:
            if e["event"] == "missing":
                told[self.grid.bar(int(e["t"]))[2]] = int(e["detail"].partition(" ")[0])
        self._missing = Missing(self.grid, self.universe, told)
        times = sorted({t for seen in self._seen.values() for t in seen})
        session, i = self.grid.bar(times[-1])[2], len(times) - 1
        while i > 0 and self.grid.bar(times[i])[2] == session:
            i -= 1
        if "_delist" in self.inputs:
            k = self.inputs.index("_delist")
            for inst, t in self._last.items():
                if self._seen[inst][t][k] == 1.0:
                    self._missing.gone[inst] = self.grid.bar(t)[0]
        for t in times[i:]:
            self._missing.step(t, [inst for inst in self.universe if t in self._seen.get(inst, ())])
        self._missing.report(before=session)  # told when the session began

    def _tell_missing(self, sessions) -> None:
        for date, n, start, inst in sessions:
            bars = f"{n} expected bar{'s' if n > 1 else ''} of the session of {day_name(date)} never came"
            self._event("missing", start, inst, f"{bars[bars.index(' ') - len(str(n)):]}; this is the first")
            warnings.warn(f"W0948: {bars}, the first {inst!r} at {iso(start)}: the strategy went on without them, as a "
                          "backtest of the same data would", _warning(), stacklevel=2)

    def _skipped(self, b, values) -> bool:
        """Whether this bar is one the record already has, given again after a restart. The first time it comes, it is
        the one in the journal; then each one the run called late, repeated or revised."""
        k = self._known.get((b.instrument, b.t_us))
        if k is None:
            return False
        if k.journal:
            k.journal = False
            if b.t_us == self._last.get(b.instrument):
                self._ended[b.instrument] = b.ends_us
            if not k.revised and not all(map(_same_bits, self._seen[b.instrument][b.t_us], values)):
                self._event("revised", b.t_us, b.instrument, "ignored: the run already has this bar")
            return True
        if k.late:
            k.late -= 1
            return True
        if k.again and b.t_us in self._seen.get(b.instrument, ()):
            k.again -= 1
            return True
        return False

    # --- the loop ------------------------------------------------------------------------
    def step(self) -> RunStep | None:
        """Take bars until a step closes, and return it. None when the data has no more or ``stop()`` was called. On a
        live feed it waits for the next one."""
        return self._step(wait=True)

    def _step(self, wait: bool) -> RunStep | None:
        self._open()
        try:
            while not self._steps:
                if self._stopping:
                    return None
                if not self._inbox and not self._fetch(wait):
                    return None
                if self._inbox and not self._steps:
                    b = self._inbox.popleft()
                    self._release(b.arrived_us)
                    self._arrive(b)
        except DataError as e:
            self._finish(f"refused: {e}")
            raise
        except BaseException:
            self._abandon()
            raise
        return self._steps.popleft()

    def _fetch(self, wait: bool) -> bool:
        """More bars from the source. False when there are none, and, unless ``wait``, when a live feed has none now."""
        if not self.source.live:
            self._inbox += self.source.poll()
            return bool(self._inbox) or self._flush()
        if not self._held and (self.assembler is None or self.assembler._open is None):
            self.source._turned = False  # every bar read so far is used
        now = _clock_us()
        looked = now if self._looked is None else self._looked
        bars = self.source.poll()  # before any deadline is judged: they may have been there in time
        if not bars:
            self._release(now)
            self._tick(now)
            if self._steps:
                self._looked = now
                return True
            looked, patience = now, self._patience(now)
            bars = self.source.poll(patience) if wait else []
            if _clock_us() - now <= patience * 1e6 + STALL_US:  # it looks all the time while it waits, unless the
                looked = _clock_us()                            # whole computer was asleep
        if self.source.replaced:
            self._replaced()
        if not bars and not self._held and self._missing is not None and (
                self.assembler is None or self.assembler._open is None):
            slack = max(self.bar_us, 0 if self.assembler is None else self.assembler.deadline or 0)
            self._tell_missing(self._missing.closed(int(_clock_us() - slack)))
        now = max(self.now, _clock_us())
        for b in bars:  # it came since the last look, and not before its end: a run that was busy doesn't make it late
            b.arrived_us = int(max(looked, min(now, b.ends_us)))
        self._looked = now
        self._inbox += bars
        if self._held and self.source.ended and not bars:  # nothing would give it again
            _follow._pause(self._patience(now))
            return True
        # what is still open or held stays so: it isn't known to be whole, and is given again when the run goes on
        return bool(bars) or (wait and not self.source.ended)

    def _patience(self, now) -> float:
        """How long to wait for a bar, in seconds: until something else is due, and never so long that a stop waits."""
        due = [now + PATIENCE_US]
        if self._held:
            due.append(self._held[0][0])
        a = self.assembler
        if a is not None and a.deadline is not None and a._open is not None:
            due.append(a._open.opened + a.deadline + 1)
        return max(0.0, (min(due) - now) / 1e6)

    def until_end(self) -> "Runner":
        """Run all of the data, or what a live feed has now, then check and close the run."""
        return self._run(wait=False)

    def forever(self) -> "Runner":
        """Run a live feed until ``stop()`` is called, or its writer closes standard input; then check and close the
        run. On bars from a file, the same as ``until_end()``."""
        return self._run(wait=True)

    def _run(self, wait) -> "Runner":
        while self._step(wait) is not None:
            pass
        self.close()
        return self

    def stop(self) -> None:
        """Ask a run in ``until_end()`` or ``forever()`` to end after the step in hand. For a signal handler or another
        thread."""
        self._stopping = True

    def close(self) -> None:
        """End the run here: check the open day and commit it."""
        if not self._closed_run:
            self._finish("stopped")

    def _open(self) -> None:
        if self._closed_run:
            raise ValueError("this run is closed")

    def _flush(self) -> bool:
        """The data's end: the held bars, then the open cross-section. False when nothing was left. What waits for a
        file's last line, which has no end yet, stays open: the next start takes it up again."""
        if self.source.torn:
            return False
        if self._held:
            self._release(math.inf)
            return True
        if self.assembler is not None and self.assembler.open is not None:
            self.assembler.flush(self.now)
            return True
        return False

    def _release(self, now) -> None:
        """Take the held bars whose end has passed at ``now``."""
        while self._held and self._held[0][0] <= now:
            end, _, b = heapq.heappop(self._held)
            self._take(b, end)

    def _arrive(self, b) -> None:
        end = b.ends_us
        if b.arrived_us >= end:
            self._take(b, b.arrived_us)
        elif end - b.arrived_us <= self.tolerance:
            heapq.heappush(self._held, (end, self._order, b))
            self._order += 1
        else:
            self._tick(b.arrived_us)
            self._event("early", b.t_us, b.instrument, f"ends at {iso(end)}")
            raise DataError(f"the bar of {b.instrument!r} at {iso(b.t_us)} arrived at {iso(b.arrived_us)}, before its "
                            f"end ({iso(end)}): it hadn't closed")

    def _tick(self, now) -> None:
        """Move the clock to ``now``, closing on the way a cross-section whose deadline passes."""
        a = self.assembler
        if a is not None and a.deadline is not None and a._open is not None:
            due = a._open.opened + a.deadline
            if due < now:
                self.now = max(self.now, due)
                a.poll(self.now)
        self.now = max(self.now, now)

    def _take(self, b, now) -> None:
        """One bar, after its end: late, repeated, or the model's."""
        self._tick(now)
        seen = self._seen.setdefault(b.instrument, {})
        values = tuple(b.values.values())
        if self._known and self._skipped(b, values) or (b.instrument, b.t_us) in self._dropped:
            return
        if b.t_us in seen:  # §3.7: what the model used stays used
            what = "repeated" if all(map(_same_bits, seen[b.t_us], values)) else "revised"
            self._event(what, b.t_us, b.instrument, "ignored: the run already has this bar")
            return
        last = self._last.get(b.instrument, -math.inf)
        if b.t_us > last:
            slack = 3_600_000_000 if self.source.unsure else 0  # a local day is an hour short in spring
            if b.t_us < self._ended.get(b.instrument, -math.inf) - slack:
                raise self._reject(b, "closer to the bar before than the bar's length", (
                    f"the bars of {b.instrument!r} at {iso(last)} and {iso(b.t_us)} are closer than the run's `bar=`: "
                    "the first hadn't closed when the second began"))
            problem = (None if self.grid is None else self.grid.problem(b.t_us)) or self._odd(b.values)
            if problem:
                raise self._reject(b, problem, f"the bar of {b.instrument!r} at {iso(b.t_us)} can't be used: {problem}")
        if self.single:
            if b.t_us < last:
                self._late(b.instrument, b.t_us)
                warnings.warn(f"W0903: late bar dropped: {b.instrument!r} at {iso(b.t_us)} arrived after a later one "
                              "was processed", _warning(), stacklevel=2)
                return
            seen[b.t_us], self._last[b.instrument], self._ended[b.instrument] = values, b.t_us, b.ends_us
            self._closed(b.t_us, {b.instrument: b.values})
            return
        if b.t_us > last and b.instrument not in self.live._universe:  # the Assembler may call it late, or not
            raise self._reject(b, "after its delisting", (
                f"a bar of {b.instrument!r} at {iso(b.t_us)}, after its last one (`_delist`)"))
        late = len(self.assembler.late)
        try:
            self.assembler.push(b.instrument, b.t_us, b.values)
        except (KeyError, TypeError, ValueError) as e:  # not the model's refusal, which is a DataError already
            raise self._reject(b, str(e), f"the bar of {b.instrument!r} at {iso(b.t_us)} was refused: {e}") from e
        if len(self.assembler.late) > late:
            self._late(b.instrument, b.t_us)
            return
        seen[b.t_us], self._last[b.instrument], self._ended[b.instrument] = values, b.t_us, b.ends_us

    def _odd(self, values) -> str | None:
        """What is wrong with a value a backtest refuses (or reads another way) and ``live()`` lets through, so that
        it stops the run before the strategy sees it."""
        q, gone = values.get("_split", 1.0), values.get("_delist", 0.0)
        if not (0.0 < q < math.inf):
            return f"`_split` is {q}: it is the new shares per old, above 0, and 1 on a bar without a split"
        if not (0.0 <= values.get("_cash", 0.0) < math.inf):
            return f"`_cash` is {values['_cash']}: it is the dividend per share, at least 0, and 0 on a bar without one"
        if gone not in (0.0, 1.0) and not math.isnan(gone):  # a blank is no delisting, live and in a backtest
            return f"`_delist` is {gone}: it is 1 on an instrument's last bar and 0 on every other"
        for n in self._categories:
            x = values[n]
            if math.isinf(x) or (not math.isnan(x) and x != round(x)):
                return f"`{n}` is {x}: a Category is a whole-number code"
        return None

    def _reject(self, b, why, message) -> DataError:
        """Record that a bar was refused before it reached the journal."""
        self._event("rejected", b.t_us, b.instrument, why)
        return DataError(f"{message}. " + (IN_WARMUP if self._warm == math.inf else
                         "Put the bar right in the data, or go on without it: `skip_refused=True` (`--skip-refused`)"))

    def _late(self, instrument, t) -> None:
        self._counts["late"] += 1
        self._journal.closes.write([[str(t), "late", "", str(int(self.now)), instrument, ""]])

    # --- one closed step ----------------------------------------------------------------
    def _closed(self, t: int, rows: dict):
        """§3.1, in its order: the journal, the model, the step, the fills. For a panel this is the Assembler's
        ``live.update``, and its close is written before the model runs: it says that the cross-section is whole."""
        day = day_of(t)
        if self._missing is not None:
            self._tell_missing(self._missing.step(t, rows, [i for i, v in rows.items() if v.get("_delist") == 1.0]))
        if day != self._journal.day:
            self._end_day()
            self._day_start = state.day_start(self._book, self._held_units(), self._journal.trades.mark(),
                                              self._journal.fills.mark())
            self._journal.open_day(day)
        self._journal.bars.write([[str(t), inst, *(number(rows[inst][n]) for n in self.inputs)]
                                  for inst in self._in_lane_order(rows)])
        reason = "bar"
        if self.assembler is not None:
            _, reason, at, missing = self.assembler.closes[-1]
            self._journal.closes.write([[str(t), "close", reason, str(int(at)), "", json.dumps(missing)
                                         if missing else ""]])
        try:
            step = self._update(t, rows)
        except (KeyError, TypeError, ValueError) as e:
            raise self._refuse(t, e) from e
        out = self._booked(t, rows, self._as_booked(step))
        self._unchecked = True
        self._journal.output.write(out.outputs)
        self._journal.steps.write(out.steps)
        self._journal.trades.write(out.trades)
        self._journal.fills.write(out.fills)
        if self._warm < t:
            self._save(day, t)
        self._steps.append(RunStep(_timestamp(t), reason, step))
        return step

    def _booked(self, t, rows, booked):
        out = self._book.step(t, booked, rows)
        if t <= self._warm:
            out.trades, out.fills = [], []
        self._stepped(t, out.equity, out.cash)
        self._ledger += out.trades
        return out

    def _stepped(self, t, equity, cash) -> None:
        self._account = (t, equity, cash)
        if t > self._warm:
            self._equity.append(self._account)
        else:
            self._warm_steps += 1
            self._warm_account = self._account

    def _refuse(self, t, e) -> DataError:
        """Record that the strategy refused a bar. Its bars are in the journal: this is what readers skip them by."""
        self._refused.add(t)
        self._counts["refused"] += 1
        self._unchecked = True
        self._event("refused", t, "", str(e))
        return DataError(f"the strategy refused the bar at {iso(t)}: {e}"
                         + (f". {IN_WARMUP}" if self._warm == math.inf else ""))

    def _in_lane_order(self, rows) -> list:
        if self.single:
            return list(rows)
        lanes = self.live._lanes
        return [i for i in lanes if i in rows] + _name_order([i for i in rows if i not in self.live._lane])

    def _update(self, t, rows):
        return feed(self.live, self.strategy, t, rows, self.single)

    def _as_booked(self, step):
        if self._book.portfolio:
            return step
        if self.single:
            return {self.name: step}, step.values["equity"], step.values["cash"]
        return step.steps, step.equity, step.cash

    # --- the end of a day, and of the run -------------------------------------------------
    def _end_day(self) -> None:
        """Check the day against the backtest, then commit it."""
        day = self._journal.day
        if day is None:
            return
        marks = self._journal.close_day()
        if not self._unchecked:  # checked when the run was stopped in it, and continued without another bar of it
            self._check.resume([day], self._refused, self._book.copy(), self._held_units())
            return
        self._unchecked = False
        self._check.load(day, self._refused)
        n = {"steps": 0, "bars": 0, "trades": 0, "fills": 0}
        if len(self._check.t):
            try:
                n = self._check.verify(day, self._check.backtest())
            except ParityError as e:
                self._event("parity", detail=str(e))  # the last thing written: a replay of this run must fail
                raise
        self._days.add(day)
        equity, cash = self._account[1:] if self._account is not None else (None, None)
        self._journal.days.write([[day, str(n["steps"]), str(n["bars"]), str(n["fills"]), str(n["trades"]),
                                   str(self._counts["late"]), str(self._counts["refused"]), number(equity),
                                   number(cash), "ok", *marks,
                                   *self._journal.closes.mark(), *self._journal.events.mark()]])
        self._counts = dict.fromkeys(self._counts, 0)

    def _finish(self, how: str) -> None:
        try:
            if self._missing is not None:
                self._tell_missing(self._missing.report())
            self._end_day()
            if self.source.live:
                self._say_lost()
            self._event("stop", detail=f"{len(self._days)} days, {len(self._equity)} steps; {how}")
        finally:
            self._abandon()

    def _abandon(self) -> None:
        """Close the files as they are and free the lock."""
        self._closed_run = True
        try:
            if self._journal is not None:
                self._journal.close()
        finally:
            self._lock.release()

    # --- reading it back ------------------------------------------------------------------
    @property
    def continued(self) -> bool:
        """Whether the directory already held this run."""
        return self._old is not None

    @property
    def unfinished(self):
        """The step a stopped run left open, not known to be whole: its time and the instruments it waits for; or None.
        A run that is continued takes its bars again from the source."""
        a = self.assembler
        if a is None or a._open is None:
            return None
        return _timestamp(a._open.us), [i for i in a.expected if i not in a._open.rows]

    @property
    def warmed_up(self) -> int:
        """The steps of the warm-up; 0 without one."""
        return self._warm_steps

    @property
    def start_equity(self) -> float:
        """The account's equity when the run began: at the end of its warm-up, or the capital without one."""
        return float(self.strategy.capital) if self._warm_account is None else self._warm_account[1]

    @property
    def ledger(self):
        """The closed trades so far, in the order they closed, as a DataFrame."""
        import pandas as pd
        from .book import TRADE_COLUMNS
        df = pd.DataFrame(self._ledger, columns=TRADE_COLUMNS)
        for c in ("entry_time", "exit_time"):
            df[c] = pd.to_datetime(df[c], utc=True, format="ISO8601")
        for c in ("qty", "entry_price", "exit_price", "pnl", "stop", "target"):
            df[c] = [float(x) if x else math.nan for x in df[c]]
        return df.astype({"fills": "int64"})

    @property
    def equity(self):
        """The account's equity at every step so far, as a Series."""
        import pandas as pd
        index = pd.to_datetime([t for t, _, _ in self._equity], unit="us", utc=True)
        return pd.Series([e for _, e, _ in self._equity], index=index, name="equity", dtype="float64")

    @property
    def events(self) -> list:
        """The rows of ``events.csv`` so far, as dicts."""
        from .journal import EVENT_COLUMNS, Reader
        rows = Reader(os.path.join(self.run_dir, "events.csv"), EVENT_COLUMNS).read()
        return [dict(zip(EVENT_COLUMNS, r)) for r in rows]

    def __repr__(self) -> str:
        return (f"<weir run of {self.strategy.name} in {self.run_dir}: {len(self._equity)} steps, "
                f"{len(self._ledger)} trades{', closed' if self._closed_run else ''}>")


def _clock_us() -> int:
    """The time of day, in µs since the epoch."""
    return time.time_ns() // 1000


def _same_bits(a, b) -> bool:
    return number(a) == number(b)


def _default_engine() -> str:
    from .. import engine
    return engine()


def _timestamp(t_us):
    import pandas as pd
    return pd.Timestamp(t_us, unit="us", tz="UTC")


def _warning():
    from ..diagnostics import WeirWarning
    return WeirWarning
