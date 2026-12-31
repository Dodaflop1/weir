"""A connector's ``BarSource`` as the runner reads a source of its own (design 0034, §4.2).

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

import threading

from . import follow as _follow
from .contract import Notice
from .errors import BrokerError, DataError
from .secrets import redact
from .sources import DAY_US, DEFAULTS, Bar


def _nothing() -> None:
    pass


came_back = threading.local()  # ``.tell``: what to do after each call of this thread, while a run starts


def call(what: str, fn, *args, **kwargs):
    """A connector's answer. ``ConnectionError`` and ``TimeoutError`` pass through, for the runner to try again. Any
    other error ends the run as a ``BrokerError``. Neither can carry a secret, nor the error it came from."""
    try:
        return fn(*args, **kwargs)
    except (ConnectionError, TimeoutError) as e:
        again = type(e) if type(e) in (ConnectionError, TimeoutError) else ConnectionError
        failure = again(redact(f"{what}: {e}"))
    except Exception as e:  # noqa: BLE001 - whatever a connector raises
        failure = BrokerError(redact(f"the connector failed in {what}: {type(e).__name__}: {e}"))
    finally:
        getattr(came_back, "tell", _nothing)()
    raise failure  # out here, so that the first error isn't its context


class Feed:
    """A ``BarSource``'s bars, and what else its ``poll`` gives, as ``events``. It has the runner's own clock, or the
    source's when that is simulated."""

    live, torn, unsure, unfinished, replaced = True, False, False, (), ()
    path = tz = time_given = None
    instrument: tuple = ()  # not None: a connector's bars name theirs

    def __init__(self, source):
        self.bars, self.name = source, source.name
        self.grid = None
        self.clock = getattr(source, "clock", None)
        self.events: list = []
        self._early: list = []  # bars that came while the runner started
        self._lost = False      # whether the last call couldn't reach it

    @property
    def instruments(self):
        found = getattr(self.bars, "instruments", None)
        return None if found is None else sorted(found)

    @property
    def ended(self) -> bool:
        return not self._early and bool(getattr(self.bars, "ended", False))

    def given(self, inputs) -> list:
        """The inputs a bar carries: all but a ``Time`` input that takes the bar's own start."""
        columns = getattr(self.bars, "inputs", None)
        out = [n for n, ty in inputs if not ty.is_time or columns is not None and n in columns]
        lacking = next((n for n in out if columns is not None and n not in columns and n not in DEFAULTS), None)
        if lacking is not None:
            raise DataError(f"the bars of `{self.name}` have no column `{lacking}`, an input of the strategy; the "
                            f"columns are {list(columns)}")
        return out

    def subscribe(self, inputs, instruments, bar_us: int, name: str, now=None) -> None:
        self._names, self._bar_us, self._wanted = self.given(inputs), bar_us, list(instruments)
        self._bar = "1D" if bar_us == DAY_US else f"{bar_us // 1000}ms"
        if bar_us % 1000:
            raise DataError("a connector's bars last a whole number of milliseconds")
        for unit, us in (("h", 3_600_000_000), ("min", 60_000_000), ("s", 1_000_000)):
            if bar_us < DAY_US and bar_us % us == 0:
                self._bar = f"{bar_us // us}{unit}"
                break
        call("subscribe", self.bars.subscribe, self._wanted, self._bar)

    def poll(self, timeout: float = 0.0) -> list:
        """The bars since the last call. While the source can't be reached there are none."""
        if self._early:
            out, self._early = self._early, []
            return out
        try:
            got = call("poll", self.bars.poll, timeout)
        except (ConnectionError, TimeoutError) as e:
            if not self._lost:  # told once, however long it lasts
                self.events.append(Notice("unreachable", -1, str(e)))
            self._lost = True
            if self.clock is None:
                _follow._pause(timeout)
            return []
        if self._lost:
            self.events.append(Notice("reachable", -1))
            self._lost = False
        self.events += [x for x in got if not isinstance(x, Bar)]
        return [b for b in map(self._read, (x for x in got if isinstance(x, Bar))) if b is not None]

    def _unused(self, left) -> tuple:
        """What no later start can read, at a stop: nothing, since the source has a history."""
        return [], True

    def take(self) -> list:
        """The broker's events since the last call."""
        out, self.events = self.events, []
        return out

    def drain(self) -> list:
        """Everything the source has now: its events. Its bars are kept for the next ``poll``."""
        while True:
            early, self._early = self._early, []
            before = len(self.events)
            bars = self.poll(0.0)
            self._early = early + bars
            if not bars and len(self.events) == before:
                return self.take()

    def since(self, last: dict, now: int) -> list:
        """The closed bars after the last one of each instrument, from the source's history, in the order they ended."""
        out = []
        for inst in self._wanted:
            if inst in last:
                got = call("history", lambda inst=inst: list(self.bars.history(inst, last[inst] + 1, now, self._bar)))
                out += [b for b in map(self._read, got) if b is not None and b.ends_us <= now]
        return sorted(out, key=lambda b: (b.t_us, self._wanted.index(b.instrument)))

    def _read(self, b):
        if b.instrument not in self._wanted:
            return None
        lacking = next((n for n in self._names if n not in b.values and n not in DEFAULTS), None)
        if lacking is not None:
            raise DataError(f"`{self.name}` gave a bar of {b.instrument!r} without `{lacking}`")
        end = b.t_us + self._bar_us
        if self.grid is not None:
            at = self.grid.bar(b.t_us)
            end = end if at is None else at[1]
        return Bar(b.instrument, int(b.t_us), {n: float(b.values.get(n, DEFAULTS.get(n))) for n in self._names}, -1,
                   int(end))
