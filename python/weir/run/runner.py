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
import warnings
from collections import deque
from dataclasses import dataclass

from .. import durations
from ..live import Assembler, _name_order
from . import program as programs
from .book import Book
from .errors import DataError, ParityError, Refused
from .journal import FORMAT, MANIFEST, OURS, Journal, Lock, day_of, writing
from .orders import number
from .paper import PaperBroker
from .replay import Check, feed
from .sources import CsvBars, check_name, iso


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


class Runner:
    """Paper trading on replayed bars.

    ``strategy`` is a ``@strategy`` or a ``@portfolio``; ``bars`` a ``CsvBars`` (or what one takes: a path or a
    frame); ``run_dir`` a new directory for the run's record. ``bar`` is the bars' length (``"1min"``): with it the
    runner knows when each bar ended, and refuses one said to have arrived before that. ``universe`` limits the
    instruments (all of the data's by default). ``deadline`` closes a cross-section that long after its first bar,
    as ``live.assembler``'s. ``engine`` is ``"rust"`` or ``"python"``. ``instrument`` names the market of bars that
    have no ``instrument`` column: it is part of every order's id, so without it two runs of one strategy on two markets
    give their orders the same ids (the strategy's name stands in for it). ``source`` is ``weir run``'s: the strategy's
    file and its name there.

    ``until_end()`` runs all of the data; ``step()`` one closed step at a time, then ``close()``. A bar said to have
    arrived early by at most ``clock_tolerance`` is held until its end; earlier than that the run stops
    (``DataError``). ``ledger``, ``equity`` and ``events`` read the record so far.

    The attributes ``assembler``, ``bar_us``, ``broker``, ``fingerprint``, ``inputs``, ``live``, ``name``,
    ``now``, ``single``, ``source`` and ``tolerance`` are private."""

    def __init__(self, strategy, *, bars, run_dir, broker=None, bar=None, universe=None, deadline=None,
                 clock_tolerance="2s", engine: str | None = None, instrument: str | None = None,
                 source: tuple | None = None):
        self.strategy = strategy
        programs.check(strategy)
        self.source = bars if isinstance(bars, CsvBars) else CsvBars(bars)
        self.broker = PaperBroker() if broker is None else broker
        if not isinstance(self.broker, PaperBroker):
            raise TypeError(f"the only broker so far is the paper one, not {type(self.broker).__name__}")
        self.bar_us = programs.bar_us(strategy, bar)
        self.tolerance = durations.parse(clock_tolerance, zero=True)
        self.now = -math.inf  # the runner's clock, in µs: when the last bar arrived
        self._choose(universe, instrument)
        self.inputs = self.source.given(strategy.inputs)
        types = dict(strategy.inputs)
        self._categories = [n for n in self.inputs if types[n].is_category]
        self.source.subscribe(strategy.inputs, self.universe if self.source.instrument is not None else None,
                              self.bar_us or 0, self.name)
        try:
            self.live = strategy.live(engine=engine, **({} if self.single else {"universe": self.universe}))
        except ValueError as e:
            raise Refused(str(e)) from None
        self.engine = engine or _default_engine()
        self.fingerprint = programs.fingerprint(strategy)
        self.assembler = None
        if not self.single:
            self.assembler = Assembler(_Journaled(self.live, self._closed), clock=lambda: self.now)
            if deadline is not None:  # the Assembler compares it with its clock: both in µs here, so exactly
                self.assembler.deadline = float(durations.parse(deadline, zero=True))
        elif deadline is not None:
            raise TypeError("`deadline=` closes a cross-section of several instruments; this run has one")
        self.run_dir = os.fspath(run_dir)
        self._start(deadline, source)

    # --- the start -----------------------------------------------------------------------
    def _choose(self, universe, instrument) -> None:
        """One instrument or a panel, and which instruments."""
        s, found = self.strategy, self.source.instruments
        portfolio = programs.is_portfolio(s)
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

    def _start(self, deadline, source) -> None:
        d = self.run_dir
        with writing(d):
            os.makedirs(d, exist_ok=True)
        others = set(os.listdir(d)) - OURS
        if others and not os.path.exists(os.path.join(d, MANIFEST)):
            raise Refused(f"{d} has files that aren't a run's ({sorted(others)[0]}): give the run a directory of its "
                          "own")
        self._lock = Lock(d)
        try:
            if os.path.exists(os.path.join(d, MANIFEST)):
                raise Refused(f"{d} already holds a run, and continuing one isn't built yet (design 0034, phase 2): "
                              "give this one a new directory")
            from .. import __version__
            times = {n for n, ty in self.strategy.inputs if ty.is_time}
            kind = "portfolio" if programs.is_portfolio(self.strategy) else "strategy"
            self._journal = Journal(d, {
                "program": {"name": self.strategy.name, "kind": kind, "fingerprint": f"{self.fingerprint:016x}",
                            "source": None if source is None else programs.stored_source(*source, d)},
                "run": {"format": FORMAT, "weir": __version__, "engine": self.engine, "bar_us": self.bar_us,
                        "deadline": None if deadline is None else str(deadline),
                        "clock_tolerance_us": self.tolerance, "universe": self.universe},
                "bars": {"source": self.source.name, "inputs": self.inputs,
                         "time_inputs": [n for n in self.inputs if n in times],
                         "tz": self.source.tz, "time": self.source.time_given,
                         "instrument": self.name if self.single else None},
                "broker": {"name": self.broker.name},
            }, self.inputs, Book(self.strategy, self.fingerprint).columns)
            self._book = Book(self.strategy, self.fingerprint, self.broker)
            self._check = Check(self.strategy, d, inputs=self.inputs, instrument=self.name if self.single else None,
                                engine=self.engine)
        except BaseException:
            self._lock.release()
            raise
        self._last: dict = {}      # instrument -> the start of its last bar taken
        self._ended: dict = {}     # instrument -> that bar's end
        self._seen: dict = {}      # instrument -> {start: its values}, to tell a repeated bar from a late one
        self._held: list = []      # bars that came before their end: (end, order, bar)
        self._order = 0
        self._refused: set = set()
        self._steps: deque = deque()
        self._counts = dict.fromkeys(("late", "refused"), 0)
        self._equity: list = []
        self._ledger: list = []
        self._days = 0
        self._closed_run = False
        self._event("start", detail=f"{self.strategy.name} on the {self.engine} engine, broker {self.broker.name}")

    def _event(self, event, t=None, instrument="", detail="") -> None:
        self._journal.events.write([["" if self.now == -math.inf else str(int(self.now)), event,
                                     "" if t is None else str(t), instrument, detail]])

    # --- the loop ------------------------------------------------------------------------
    def step(self) -> RunStep | None:
        """Take bars until a step closes, and return it; None when the data has no more."""
        self._open()
        try:
            while not self._steps:
                bars = self.source.poll()
                if not bars:
                    if not self._flush():
                        return None
                for b in bars:
                    self._release(b.arrived_us)
                    self._arrive(b)
        except DataError as e:
            self._finish(f"refused: {e}")
            raise
        except BaseException:
            self._abandon()
            raise
        return self._steps.popleft()

    def until_end(self) -> "Runner":
        """Run all of the data, then check and close the run."""
        while self.step() is not None:
            pass
        self.close()
        return self

    def close(self) -> None:
        """End the run here: check the open day and commit it."""
        if not self._closed_run:
            self._finish("stopped")

    def _open(self) -> None:
        if self._closed_run:
            raise ValueError("this run is closed")

    def _flush(self) -> bool:
        """The data's end: the held bars, then the open cross-section. False when nothing was left."""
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
        if b.t_us in seen:  # §3.7: what the model used stays used
            what = "repeated" if all(map(_same_bits, seen[b.t_us], values)) else "revised"
            self._event(what, b.t_us, b.instrument, "ignored: the run already has this bar")
            return
        last = self._last.get(b.instrument, -math.inf)
        if b.t_us > last:
            slack = 3_600_000_000 if self.source.unsure else 0  # a local day is an hour short in spring
            if b.t_us < self._ended.get(b.instrument, -math.inf) - slack:
                self._event("rejected", b.t_us, b.instrument, "closer to the bar before than the bar's length")
                raise DataError(f"the bars of {b.instrument!r} at {iso(last)} and {iso(b.t_us)} are closer than the "
                                "run's `bar=`: the first hadn't closed when the second began")
            problem = self._odd(b.values)
            if problem:
                self._event("rejected", b.t_us, b.instrument, problem)
                raise DataError(f"the bar of {b.instrument!r} at {iso(b.t_us)} can't be used: {problem}")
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
            self._event("rejected", b.t_us, b.instrument, "after its delisting")
            raise DataError(f"a bar of {b.instrument!r} at {iso(b.t_us)}, after its last one (`_delist`)")
        late = len(self.assembler.late)
        try:
            self.assembler.push(b.instrument, b.t_us, b.values)
        except (KeyError, TypeError, ValueError) as e:  # not the model's refusal, which is a DataError already
            self._event("rejected", b.t_us, b.instrument, str(e))
            raise DataError(f"the bar of {b.instrument!r} at {iso(b.t_us)} was refused: {e}") from e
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
        if gone not in (0.0, 1.0) and not math.isnan(gone):  # a blank is no delisting, live and in a backtest
            return f"`_delist` is {gone}: it is 1 on an instrument's last bar and 0 on every other"
        for n in self._categories:
            x = values[n]
            if math.isinf(x) or (not math.isnan(x) and x != round(x)):
                return f"`{n}` is {x}: a Category is a whole-number code"
        return None

    def _late(self, instrument, t) -> None:
        self._counts["late"] += 1
        self._journal.closes.write([[str(t), "late", "", str(int(self.now)), instrument, ""]])

    # --- one closed step ----------------------------------------------------------------
    def _closed(self, t: int, rows: dict):
        """§3.1, in its order: the journal, the model, the step, the fills. For a panel this is the Assembler's
        ``live.update``."""
        day = day_of(t)
        if day != self._journal.day:
            self._end_day()
            self._journal.open_day(day)
        self._journal.bars.write([[str(t), inst, *(number(rows[inst][n]) for n in self.inputs)]
                                  for inst in self._in_lane_order(rows)])
        try:
            step = self._update(t, rows)
        except (KeyError, TypeError, ValueError) as e:
            self._refused.add(t)
            self._counts["refused"] += 1
            self._event("refused", t, "", str(e))  # its bars are in the journal: this is what readers skip them by
            raise DataError(f"the strategy refused the bar at {iso(t)}: {e}") from e
        reason = "bar"
        if self.assembler is not None:
            _, reason, at, missing = self.assembler.closes[-1]
            self._journal.closes.write([[str(t), "close", reason, str(int(at)), "", json.dumps(missing)
                                         if missing else ""]])
        out = self._book.step(t, self._as_booked(step), rows)
        self._journal.output.write(out.outputs)
        self._journal.steps.write(out.steps)
        self._journal.trades.write(out.trades)
        self._journal.fills.write(out.fills)
        self._equity.append((t, out.equity, out.cash))
        self._ledger += out.trades
        self._steps.append(RunStep(_timestamp(t), reason, step))
        return step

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
        hashes = self._journal.close_day()
        self._check.load(day, self._refused)
        n = {"steps": 0, "bars": 0, "trades": 0, "fills": 0}
        if len(self._check.t):
            try:
                n = self._check.verify(day, self._check.backtest())
            except ParityError as e:
                self._event("parity", detail=str(e))  # the last thing written: a replay of this run must fail
                raise
        self._days += 1
        equity, cash = self._equity[-1][1:] if self._equity else (None, None)
        self._journal.days.write([[day, str(n["steps"]), str(n["bars"]), str(n["fills"]), str(n["trades"]),
                                   str(self._counts["late"]), str(self._counts["refused"]), number(equity),
                                   number(cash), "ok", *hashes,
                                   *self._journal.closes.mark(), *self._journal.events.mark()]])
        self._counts = dict.fromkeys(self._counts, 0)

    def _finish(self, how: str) -> None:
        try:
            self._end_day()
            self._event("stop", detail=f"{self._days} days, {len(self._equity)} steps; {how}")
        finally:
            self._abandon()

    def _abandon(self) -> None:
        """Close the files as they are and free the lock."""
        self._closed_run = True
        try:
            self._journal.close()
        finally:
            self._lock.release()

    # --- reading it back ------------------------------------------------------------------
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
