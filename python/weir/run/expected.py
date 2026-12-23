"""Which bars a run should get (design 0034, §3.7): the grid of its ``bar=`` on a calendar (design 0018).

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

import datetime as _dt
import hashlib

import numpy as np

from .. import calendars
from .errors import Refused
from .sources import DAY_US, iso


def name_of(calendar) -> str:
    """What ``run.toml`` calls a calendar: a name that finds it again, or for a ``Calendar`` of the user's own its
    name and a digest of its rules, which only tell it from another."""
    if isinstance(calendar, str):
        return calendar
    digest = hashlib.sha256(repr(calendar.key).encode("utf-8")).hexdigest()[:16]
    return f"{'_'.join(str(calendar.name).split())}@{digest}"


class Grid:
    """The bars of ``bar_us`` on ``calendar``: from each session's open (and again from the end of its break) one after
    another, the last one cut at the close. A daily bar is a session, and may be stamped at its open or with its date
    (midnight, UTC or in the calendar's zone)."""

    def __init__(self, calendar, bar_us: int):
        self.calendar = calendars.resolve(calendar)
        self.name, self.bar_us, self.daily = name_of(calendar), bar_us, bar_us == DAY_US
        if bar_us > DAY_US or DAY_US % bar_us:
            raise Refused("`calendar=` needs bars that divide a day, or of one day: without it any length runs, and "
                          "missing bars aren't counted")
        self.table = calendars.table_for(self.calendar, "1D" if self.daily else "fixed", float(bar_us))
        self.sessions = calendars.table_for(self.calendar, "1D", float(DAY_US)) if not self.daily else self.table
        self.zone = calendars.zone(self.calendar.tz)

    def _index(self, t: int):
        """``(piece, index)`` of the bar that starts at ``t``, or None."""
        year = 1970 + int(t // DAY_US / 365.2425)
        for k in (year, year - 1, year + 1):
            starts = self.table.piece(k)[0]
            i = int(np.searchsorted(starts, t))
            if i < len(starts) and starts[i] == t:
                return k, i
        if self.daily:
            day = self._date(t)
            if day is not None:
                for k in (year, year - 1, year + 1):
                    dates = self.table.piece(k)[2]
                    i = int(np.searchsorted(dates, day))
                    if i < len(dates) and dates[i] == day:
                        return k, i
        return None

    def _date(self, t: int):
        """The date (in days) that ``t`` is the midnight of, or None."""
        if t % DAY_US == 0:
            return t // DAY_US
        local = calendars.local(t, self.zone)
        if calendars.instant(local.date(), _dt.timedelta(0), self.zone) == t:
            return calendars.days(local.date())
        return None

    def bar(self, t: int):
        """``(start, end, session date in days)`` of the bar stamped ``t``, or None when the grid has none."""
        at = self._index(t)
        return None if at is None else self._bar(at)

    def _bar(self, at) -> tuple:
        k, i = at
        return tuple(int(a[i]) for a in self.table.piece(k))

    def after(self, start: int, stop: int):
        """The grid's bars between the one at ``start`` and the one at ``stop``, as ``bar`` gives them."""
        k, i = self._index(start)
        while True:
            i += 1
            while i >= len(self.table.piece(k)[0]):
                k, i = k + 1, 0
                if k > self.table.last_year:
                    return
            bar = self._bar((k, i))
            if bar[0] >= stop:
                return
            yield bar

    def session_end(self, date: int) -> int:
        year = 1970 + int(date / 365.2425)
        for k in (year, year - 1, year + 1):
            _, ends, dates = self.sessions.piece(k)
            i = int(np.searchsorted(dates, date))
            if i < len(dates) and dates[i] == date:
                return int(ends[i])
        raise ValueError(f"{self.name} has no session of {date}")

    def ends(self, t: np.ndarray) -> np.ndarray:
        """When the bars stamped ``t`` end; for one that isn't on the grid, its length after its start."""
        out = t + self.bar_us
        if not len(t):
            return out
        if self.daily:
            for i, x in enumerate(t.tolist()):
                bar = self.bar(x)
                out[i] = out[i] if bar is None else bar[1]
            return out
        starts, ends, _ = self.table.arrays(int(t.min()), int(t.max()))
        if len(starts):
            j = np.maximum(np.searchsorted(starts, t, side="right") - 1, 0)
            out = np.where(starts[j] == t, ends[j].astype(np.int64), out)
        return out

    def problem(self, t: int) -> str | None:
        """Why no bar can be stamped ``t``, or None."""
        if self._index(t) is not None:
            return None
        lo, hi = self.sessions.bounds()
        if not lo <= t < hi:
            return (f"the calendar {self.name} covers {iso(lo)} to {iso(hi)} only: give a `Calendar` whose `start=` "
                    "and `end=` hold the bars")
        length = calendars.spec_label("fixed", self.bar_us) if not self.daily else "a day"
        at = self.sessions.locate(t)
        start, end, day, part = self.sessions.bucket(at)
        if t < part:
            return f"it is outside the sessions of {self.name}: the next one opens at {iso(part)}"
        if self.daily:
            return (f"a daily bar is stamped with its date or with its session's open ({iso(start)} for "
                    f"{day_name(day)} on {self.name})")
        return f"bars of {length} on {self.name} don't start then: they follow one another from {iso(part)}"


def day_name(date) -> str:
    return str(calendars.EPOCH_DATE + _dt.timedelta(days=int(date)))


class Missing:
    """The expected bars that never came, by session (W0948). ``step`` takes each step in order."""

    def __init__(self, grid: Grid, instruments, told=None):
        self.grid, self.instruments = grid, list(instruments)
        self.last = None      # the start of the last bar stepped on, or counted
        self.date = None      # the session it is in
        self.counts: dict = {}  # session date -> [count, the first one's start, its instrument]
        self.told: dict = dict(told or {})  # session date -> the count last reported
        self.gone: dict = {}  # instrument -> the start of its last bar (`_delist`)

    def _add(self, date, start, instruments) -> None:
        if instruments:
            self.counts.setdefault(date, [0, start, instruments[0]])[0] += len(instruments)

    def _expected(self, start) -> list:
        return [i for i in self.instruments if self.gone.get(i, start) >= start]

    def _skip_to(self, stop) -> None:
        if self.last is not None:
            for start, _, date in self.grid.after(self.last, stop):
                self._add(date, start, self._expected(start))
                self.last, self.date = start, date

    def step(self, t: int, present, gone=()) -> list:
        """A step at ``t`` with the instruments ``present``. Returns the sessions that are over with something
        missing."""
        start, _, date = self.grid.bar(t)
        self._skip_to(start)
        over = self.report(before=date)
        self._add(date, start, [i for i in self._expected(start) if i not in present])
        self.last, self.date = max(start, self.last if self.last is not None else start), date
        for i in gone:
            self.gone[i] = start
        return over

    def closed(self, now) -> list:
        """The sessions over at ``now`` on a live feed, with every bar that didn't come."""
        out = []
        while self.last is not None:
            bar = next(self.grid.after(self.last, now), None)
            if bar is None or self.grid.session_end(bar[2]) > now:
                break
            end = self.grid.session_end(bar[2])
            self._skip_to(end)
            out += self.report(before=bar[2] + 1)
        over = [d for d in self.counts if self.grid.session_end(d) <= now]  # one whose last bar did come
        return out + self.report(before=max(over) + 1) if over else out

    def report(self, before=None) -> list:
        """``[(date, count, first start, first instrument)]`` of the sessions before a date (all without one) whose
        count hasn't been told."""
        out = []
        for date in sorted(self.counts):
            if before is None or date < before:
                n, start, inst = self.counts[date]
                if n > self.told.get(date, 0):
                    out.append((date, n, start, inst))
                    self.told[date] = n
                if before is not None:
                    del self.counts[date]
        return out
