"""Trading calendars for higher timeframes (design 0018, phase 2).

A timeframe's buckets come from its calendar. ``"24/7"`` in UTC is computed in
the engine with ``fmod`` (phase 1); every other calendar compiles into a
**table**: sorted, non-overlapping ``[start, end)`` instants in UTC
microseconds, each with its trading date (days since 1970-01-01). The engines
look rows up in that table with a cursor that only moves forward, so they stay
timezone-free (0003 D3): time zones, DST, holidays and half days are resolved
here, once, with ``zoneinfo``. This module is the single implementation for
both engines, as ``clock.py`` is for calendar fields.

Calendars:

* ``Calendar(tz)``: ``"24/7"`` in a time zone. Local wall-clock buckets: local
  hours, days (23, 24 or 25 hours long), ISO weeks from Monday 00:00 and
  months. A local 4-hour bucket holding the repeated hour of a DST change is 5
  hours long, one holding the skipped hour 3 hours; a local 1-hour bucket for
  the skipped hour doesn't exist.
* ``Calendar(tz, sessions, holidays=..., early_closes=..., late_opens=...,
  extended=...)``: weekly sessions, keyed by the weekday of their **trading
  date**. A session whose open is not before its close (``"17:00"`` to
  ``"16:00"``) opens on the day before: its trading date is the date it ends,
  as futures and FX label it (D2). ``Calendar.session(tz, "09:30", "16:00")``
  is the quick form.
* ``"FX"``: Sunday 17:00 to Friday 17:00 New York time, rolling at 17:00.
* Exchange calendars from the optional ``exchange_calendars`` package
  (``pip install weir-signals[calendars]``), imported only when used:
  ``Calendar.exchange("XNYS")``, or ``timeframe(..., calendar="XNYS")``.

Buckets for a spec (§3.2): ``"1D"`` is one bucket per session ``[open,
close)`` (a break inside it has no rows); a fixed period cuts each session
into sub-buckets aligned to its open, the last one cut at the close (a break
starts a new run of sub-buckets at its end); ``"1W"`` and ``"month"`` span
the sessions whose trading dates fall in one ISO week or month, from the
first open to the last close.

A local time that occurs twice (the repeated hour) is its first occurrence; a
local time that doesn't exist (the skipped hour) is the first instant after the
gap. Tables are built lazily, one calendar year of trading dates at a time,
and cached: a table equals the one built in a single pass over the whole
range, which :meth:`Table.arrays` returns.

**Public** (design 0042): ``restamp_daily``. ``Calendar``, ``TimeTable`` and ``by_time`` are public as
``from weir import ...``.
Everything else in this module is private and may change in any release.
"""

from __future__ import annotations

import datetime as _dt
import math
import re

import numpy as np

from . import clock, durations, frames
from .clock import zone_and_shift

UTC = _dt.timezone.utc
EPOCH = _dt.datetime(1970, 1, 1, tzinfo=UTC)
EPOCH_DATE = _dt.date(1970, 1, 1)
DAY_US = 86_400_000_000
_US = _dt.timedelta(microseconds=1)
_ONE_DAY = _dt.timedelta(days=1)
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
# The default range of Weir's own calendars ("24/7" with a zone, "FX", `Calendar(...)`).
DEFAULT_START = _dt.date(1970, 1, 1)
DEFAULT_END = _dt.date(2099, 12, 31)
# The default range of an exchange calendar (`Calendar.exchange(code)`, `calendar="XNYS"`): fixed whole years,
# clipped to what `exchange_calendars` supports for the exchange.
EXCHANGE_START = _dt.date(2000, 1, 1)
EXCHANGE_END = _dt.date(2035, 12, 31)
KINDS = ("fixed", "1D", "1W", "month")
EXTRA = "weir-signals[calendars]"
CME_FIXED = (4, 13, 3)  # the first `exchange_calendars` whose CME day ends at 16:00 Chicago time, not 17:00


class CalendarError(ValueError):
    """A calendar or table that can't be built; ``timeframe`` reports it as W0212."""

    def __init__(self, message, hints=()):
        super().__init__(message)
        self.hints = list(hints)


# --- time ------------------------------------------------------------------------
_ZONES: dict = {}


def zone(tz: str):
    z = _ZONES.get(tz)
    if z is None:
        from zoneinfo import ZoneInfo
        try:
            z = ZoneInfo(tz)
        except Exception:
            raise CalendarError(f"unknown time zone {tz!r}", ["use an IANA name, e.g. \"America/New_York\""]) from None
        _ZONES[tz] = z
    return z


def _us(aware: _dt.datetime) -> int:
    return (aware - EPOCH) // _US


def local(us: int, z) -> _dt.datetime:
    """The wall-clock time in zone ``z`` at the instant ``us``."""
    return (EPOCH + _dt.timedelta(microseconds=int(us))).astimezone(z)


def _offset(us: int, z) -> _dt.timedelta:
    return local(us, z).utcoffset()


def instant(day: _dt.date, tod: _dt.timedelta, z) -> int:
    """The UTC instant (µs) at which the wall clock in ``z`` reads ``day`` +
    ``tod``. A time that occurs twice is its first occurrence (``fold=0``); a
    time that doesn't exist (in a DST gap) is the first instant after the gap
    (design 0018, §3.2)."""
    naive = _dt.datetime(day.year, day.month, day.day) + tod
    u0 = _us(naive.replace(tzinfo=z, fold=0))
    if local(u0, z).replace(tzinfo=None) == naive:
        return u0
    # In a gap: fold=0 reads it with the offset before the change (u0), fold=1
    # with the one after (u1 < u0). The change itself is in (u1, u0].
    after = _offset(u0, z)
    lo, hi = _us(naive.replace(tzinfo=z, fold=1)), u0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _offset(mid, z) == after:
            hi = mid
        else:
            lo = mid
    return hi


def next_local_time(start, tod_us, z) -> int:
    """The first instant (µs) at or after ``start`` (µs) at which the wall clock in ``z`` reads the time of day
    ``tod_us`` (µs since midnight): on ``start``'s local date, else on the next one (``instant``'s rules for a
    time that occurs twice or not at all). Design 0037's ``flat_by="HH:MM"`` in a session from ``start``."""
    day = local(int(start), z).date()
    tod = _dt.timedelta(microseconds=int(tod_us))
    x = instant(day, tod, z)
    if x < start:
        x = instant(day + _dt.timedelta(days=1), tod, z)
    return x


_FLAT_ENTRIES: dict = {}


def flat_entries(table: "Table", tod_us) -> list:
    """Design 0037, D13: the flat-by instants of ``flat_by="HH:MM"`` (``tod_us``, µs since midnight in the
    calendar's zone) on a ``"1D"`` table, as the IR's ``flatby`` section carries them: ``[(from, before), ...]``, the
    session ``[start, end)`` flattening at ``end - before`` with the entry of the last ``from`` at most ``start``.
    ``before`` is ``end - min(next_local_time(start, tod), end)``, the broker's own instant, so ``end - before`` is
    that instant to the bit (whole µs below 2^53); an entry is written where it changes. Cached per table and time."""
    key = (table.id, float(tod_us))
    out = _FLAT_ENTRIES.get(key)
    if out is None:
        z = zone(table.calendar.tz)
        out, last = [], None
        for k in range(table.first_year, table.last_year + 1):
            starts, ends, _ = table.piece(k)
            for a, b in zip(starts.tolist(), ends.tolist()):
                flat = float(min(float(next_local_time(a, tod_us, z)), b))
                before = int(b - flat)
                if before != last:
                    out.append((int(a), before))
                    last = before
        _FLAT_ENTRIES[key] = out
    return out


def flat_lines(table: "Table", tod_us, calendar_id: int, local_id: int) -> list:
    """The IR lines of a flat-by table (design 0037, D13): ``flatby <id> <calendar id> <time of day µs> <n>``, then
    one ``from <session start µs> <before µs>`` line per entry of :func:`flat_entries`."""
    entries = flat_entries(table, tod_us)
    return ([f"flatby {local_id} {calendar_id} {int(tod_us)} {len(entries)}"]
            + [f"from {a} {b}" for a, b in entries])


def days(d: _dt.date) -> int:
    """Days since 1970-01-01."""
    return (d - EPOCH_DATE).days


def _date(v, what) -> _dt.date:
    if isinstance(v, _dt.datetime):
        return v.date()
    if isinstance(v, _dt.date):
        return v
    if hasattr(v, "date") and callable(v.date):  # pandas.Timestamp
        return v.date()
    if isinstance(v, str):
        try:
            return _dt.date.fromisoformat(v.strip())
        except ValueError:
            pass
    raise CalendarError(f"{what}: expected a date such as \"2024-11-29\", found {v!r}")


_TOD = re.compile(r"^\s*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*$")


def _tod(v, what) -> _dt.timedelta:
    """A time of day as a duration since midnight; ``"24:00"`` is the end of the day."""
    if isinstance(v, _dt.time):
        return _dt.timedelta(hours=v.hour, minutes=v.minute, seconds=v.second, microseconds=v.microsecond)
    m = _TOD.match(v) if isinstance(v, str) else None
    if m:
        h, mi, s = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
        td = _dt.timedelta(hours=h, minutes=mi, seconds=s)
        if mi < 60 and s < 60 and td <= _dt.timedelta(hours=24):
            return td
    raise CalendarError(f"{what}: expected a time of day such as \"09:30\", found {v!r}")


def _weekday(k) -> int:
    if isinstance(k, int) and 0 <= k <= 6:
        return k
    if isinstance(k, str) and k[:3].title() in WEEKDAYS:
        return WEEKDAYS.index(k[:3].title())
    raise CalendarError(f"sessions: {k!r} is not a weekday", ["use 0 (Monday) to 6, or \"Mon\" to \"Sun\""])


def _weekdays(spec) -> list:
    """``"Mon-Fri"``, ``"Sun-Thu"``, ``("Mon", "Wed")`` or ``[0, 2]``."""
    if isinstance(spec, str):
        out = []
        for part in spec.split(","):
            if "-" in part:
                a, b = (_weekday(p.strip()) for p in part.split("-", 1))
                out += [(a + i) % 7 for i in range((b - a) % 7 + 1)]
            else:
                out.append(_weekday(part.strip()))
        return out
    return [_weekday(k) for k in spec]


# --- the trading date of a session ------------------------------------------------
def trading_date(open_day: _dt.date, close_day: _dt.date) -> _dt.date:
    """A session's trading date is the date it ends: a CME session from Sunday
    17:00 to Monday 16:00 is Monday's, as the exchange labels it (D2)."""
    return close_day


# --- calendars -------------------------------------------------------------------------
class Calendar:
    """A trading calendar: the buckets of a timeframe (design 0018, D3).

    ``Calendar(tz)`` is ``"24/7"`` in the zone ``tz``. With ``sessions`` it is
    an exchange-style calendar:

    * ``sessions``: ``{weekday: (open, close)}`` or ``(open, close,
      break_start, break_end)``, local times such as ``"09:30"``, keyed by the
      weekday of the **trading date** (0 or ``"Mon"`` to 6 or ``"Sun"``). If
      ``open`` is not before ``close`` the session opens the day before
      (``"17:00"`` to ``"16:00"``, or ``"17:00"`` to ``"17:00"`` for FX), and
      its trading date is the day it ends.
    * ``holidays``: trading dates with no session.
    * ``early_closes`` / ``late_opens``: ``{date: "13:00"}``; a pair
      ``("13:00", "17:00")`` also moves the extended session's close (open).
    * ``extended``: the extended-hours sessions, in the same form, used by
      ``timeframe(..., hours="extended")``; the regular sessions' breaks don't
      apply to them.
    * ``start`` / ``end``: the range of trading dates the tables cover
      (default 1970-01-01 to 2099-12-31). A row outside it is an error, never
      a silent fallback (D10).
    * ``name``: how ``explain()`` names it.

    ``Calendar(...)``, ``Calendar.session(...)`` and ``Calendar.exchange(...)``
    make one; everything else on it is private.
    """

    def __init__(self, tz="UTC", sessions=None, *, holidays=(), early_closes=None, late_opens=None,
                 extended=None, start=None, end=None, name=None):
        zone(tz)
        self.tz = tz
        self.start = DEFAULT_START if start is None else _date(start, "start")
        self.end = DEFAULT_END if end is None else _date(end, "end")
        if self.end < self.start:
            raise CalendarError(f"the calendar ends ({self.end}) before it starts ({self.start})")
        self.kind = "24/7" if sessions is None else "sessions"
        if sessions is None and (holidays or early_closes or late_opens or extended):
            raise CalendarError("a \"24/7\" calendar has no sessions, so no holidays, early closes, late opens "
                                "or extended hours", ["pass `sessions=` too, or use `Calendar.session(...)`"])
        self._regular = self._rules(sessions or {}, "sessions")
        self._extended = None if extended is None else self._rules(extended, "extended")
        if self._extended is not None and any(r[2] is not None for r in self._extended.values()):
            raise CalendarError("extended sessions have no breaks")
        self._holidays = frozenset(_date(d, "holidays") for d in holidays)
        self._early = self._exceptions(early_closes, "early_closes")
        self._late = self._exceptions(late_opens, "late_opens")
        self.name = name or (tz if self.kind == "24/7" else f"Calendar({tz})")
        self._source = None  # an exchange_calendars schedule (Calendar.exchange)

    @staticmethod
    def _rules(sessions, what) -> dict:
        if not isinstance(sessions, dict):
            raise CalendarError(f"{what}: expected {{weekday: (open, close)}}, found {type(sessions).__name__}")
        out = {}
        for k, v in sessions.items():
            v = tuple(v)
            if len(v) not in (2, 4):
                raise CalendarError(f"{what}: a session is (open, close) or (open, close, break_start, "
                                    f"break_end), found {v!r}")
            o, c = _tod(v[0], what), _tod(v[1], what)
            br = (None, None) if len(v) == 2 else (_tod(v[2], what), _tod(v[3], what))
            if br[0] is not None and not br[0] < br[1]:
                raise CalendarError(f"{what}: a break must start before it ends, found {v[2]!r} to {v[3]!r}")
            out[_weekday(k)] = (o, c) + br
        return out

    @staticmethod
    def _exceptions(spec, what) -> dict:
        out = {}
        for d, v in (spec or {}).items():
            pair = tuple(v) if isinstance(v, (tuple, list)) else (v, None)
            out[_date(d, what)] = tuple(None if x is None else _tod(x, what) for x in pair)
        return out

    # -- constructors ------------------------------------------------------------
    @classmethod
    def session(cls, tz, open, close, *, days="Mon-Fri", breaks=None, holidays=(), early_closes=None,
                late_opens=None, extended=None, start=None, end=None, name=None) -> "Calendar":
        """The same session on each of ``days``: ``Calendar.session("America/New_York", "09:30", "16:00")``.
        ``breaks`` is ``(start, end)``; ``extended`` is ``(open, close)``."""
        rule = (open, close) + (tuple(breaks) if breaks else ())
        wd = _weekdays(days)
        ext = None if extended is None else {d: tuple(extended) for d in wd}
        return cls(tz, {d: rule for d in wd}, holidays=holidays, early_closes=early_closes, late_opens=late_opens,
                   extended=ext, start=start, end=end, name=name)

    @classmethod
    def exchange(cls, code: str, *, start=None, end=None) -> "Calendar":
        """An exchange calendar from ``exchange_calendars`` (``"XNYS"``, ``"CMES"``, ``"XLON"``, ...), over
        trading dates from 2000-01-01 to 2035-12-31 (clipped to the range the package supports for the
        exchange) unless ``start`` / ``end`` are given. The default is fixed, never relative to today, so a
        program saved with it keeps its fingerprint from one day to the next."""
        try:
            import exchange_calendars as xc
        except ImportError:
            raise CalendarError(f"calendar {code!r} needs the `exchange_calendars` package, which isn't installed",
                                [f"install it with `pip install {EXTRA}` (or `pip install exchange_calendars`)",
                                 "or describe the sessions yourself with `Calendar(...)` / `Calendar.session(...)`"]
                                ) from None
        try:
            # its class, for its bounds: from the package's own default calendar, which every code can build
            # (a fixed year could fall outside a young exchange's data); only the class's bounds are read from it
            xcls = type(xc.get_calendar(code))
        except Exception as e:  # InvalidCalendarName
            raise CalendarError(f"exchange calendar {code!r}: {e}",
                                ["see `exchange_calendars.get_calendar_names()` for the codes"]) from None
        # The default range is fixed whole years, never relative to today (exchange_calendars' own default runs
        # from 20 years ago to a year ahead): a saved program carries its table, range included, in its
        # fingerprint, which must not change from one day to the next (design 0018, §13).
        lo, hi = xcls.bound_min(), xcls.bound_max()
        d0 = _date(start, "start") if start is not None else max(EXCHANGE_START, lo.date() if lo is not None else EXCHANGE_START)
        d1 = _date(end, "end") if end is not None else min(EXCHANGE_END, hi.date() if hi is not None else EXCHANGE_END)
        kw = {"start": str(d0), "end": str(d1)}
        try:
            xcal = xc.get_calendar(code, **kw)
        except Exception as e:  # InvalidCalendarName, or a range the package refuses
            raise CalendarError(f"exchange calendar {code!r}: {e}",
                                ["see `exchange_calendars.get_calendar_names()` for the codes"]) from None
        sched = xcal.schedule

        def us_of(col):
            s = sched[col]
            v = s.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy().astype("datetime64[us]").astype(np.int64)
            return np.where(s.isna().to_numpy(), np.iinfo(np.int64).min, v)

        labels = np.array([days(d) for d in sched.index.date], dtype=np.int64)
        self = cls.__new__(cls)
        self.tz = str(xcal.tz)
        self.kind = "sessions"
        self._regular, self._extended = {}, None
        self._holidays, self._early, self._late = frozenset(), {}, {}
        self.start = sched.index[0].date()
        self.end = sched.index[-1].date()
        self.name = code
        if getattr(xcal, "name", None) == "CMES":  # or an alias of it: CME, CBOT, COMEX, NYMEX
            _warn_late_cme(getattr(xc, "__version__", None))
        self._source = (labels, us_of("open"), us_of("close"), us_of("break_start"), us_of("break_end"))
        return self

    # -- identity --------------------------------------------------------------------
    @property
    def key(self) -> tuple:
        """Equal calendars build equal tables (and are one clock, §3.1)."""
        k = getattr(self, "_key", None)
        if k is None:
            if self._source is not None:
                import hashlib
                # explicit little-endian int64, so the digest (part of session_close's identity) can't depend on
                # the machine's byte order
                h = hashlib.sha256(b"".join(np.ascontiguousarray(a, dtype="<i8").tobytes()
                                            for a in self._source)).hexdigest()
                k = ("exchange", self.name, self.tz, self.start, self.end, h)
            else:
                k = (self.kind, self.name, self.tz, self.start, self.end, tuple(sorted(self._regular.items())),
                     None if self._extended is None else tuple(sorted(self._extended.items())),
                     tuple(sorted(self._holidays)), tuple(sorted(self._early.items())),
                     tuple(sorted(self._late.items())))
            self._key = k
        return k

    def __eq__(self, other):
        return isinstance(other, Calendar) and other.key == self.key

    def __hash__(self):
        return hash(self.key)

    def __repr__(self):
        return f"<Calendar {self.name} {self.start}..{self.end}>"

    @property
    def has_extended(self) -> bool:
        return self._extended is not None

    # -- sessions ----------------------------------------------------------------------
    def sessions(self, d0: _dt.date, d1: _dt.date, extended: bool = False) -> list:
        """The sessions whose trading dates are in ``[d0, d1]`` (clipped to the
        calendar's range): ``(open, close, break_start, break_end, date)``,
        instants in µs (``None`` for no break), the date in days since 1970."""
        if self.kind != "sessions":
            raise CalendarError("a \"24/7\" calendar has no sessions")
        d0, d1 = max(d0, self.start), min(d1, self.end)
        if d1 < d0:
            return []
        if self._source is not None:
            if extended:
                raise CalendarError(f"exchange calendar {self.name!r} has no extended hours")
            labels, op, cl, b0, b1 = self._source
            i = int(np.searchsorted(labels, days(d0), side="left"))
            j = int(np.searchsorted(labels, days(d1), side="right"))
            nat = np.iinfo(np.int64).min
            out = []
            for k in range(i, j):
                o, c, bs, be = int(op[k]), int(cl[k]), int(b0[k]), int(b1[k])
                brk = bs != nat and be != nat and o < bs < be < c   # a break outside the session doesn't count
                out.append((o, c, bs if brk else None, be if brk else None, int(labels[k])))
            return out
        out = []
        d = d0
        while d <= d1:
            s = self._session(d, extended)
            if s is not None:
                out.append(s)
            d += _ONE_DAY
        return out

    def _session(self, d: _dt.date, extended: bool):
        if d in self._holidays:
            return None
        rules = self._extended if extended else self._regular
        if rules is None:
            raise CalendarError(f"calendar {self.name!r} has no extended hours", ["pass `extended=` to the Calendar"])
        rule = rules.get(d.weekday())
        if rule is None:
            return None
        o, c, bs, be = rule
        o, c = self._moved(d, o, c, extended)
        z = zone(self.tz)
        open_day = d - _ONE_DAY if o >= c else d
        op, cl = instant(open_day, o, z), instant(d, c, z)
        b0 = b1 = None
        if bs is not None and not extended:
            bday = open_day if (o >= c and bs >= o) else d
            b0, b1 = instant(bday, bs, z), instant(bday, be, z)
            if not (op < b0 and b1 < cl):
                b0 = b1 = None  # a late open or an early close takes the break away
        if not op < cl:
            return None
        return op, cl, b0, b1, days(trading_date(open_day, d))

    def _moved(self, d, o, c, extended):
        """The session's open and close on ``d``, after a late open or an early close."""
        k = 1 if extended else 0
        late, early = self._late.get(d), self._early.get(d)
        if late is not None and late[k] is not None:
            o = late[k]
        if early is not None and early[k] is not None:
            c = self.early_close(early[k], c)
        return o, c

    @staticmethod
    def early_close(early, regular):
        """The close on a half day: the early one."""
        return early

    # -- tables ----------------------------------------------------------------------
    def table(self, spec, *, hours: str = "regular") -> "Table":
        """The table of buckets of ``spec`` (``"1D"``, ``"1W"``, ``"month"`` or a
        duration that divides a day, e.g. ``"1h"``) on this calendar: interned,
        so equal calendars and specs share one table."""
        kind, period = parse_spec(spec)
        return table_for(self, kind, period, hours)


# --- specs -------------------------------------------------------------------------------
def parse_spec(spec):
    """``"1D"`` / ``"1W"`` / ``"month"`` / a duration (``"1h"``, ``"15min"``, µs)."""
    if isinstance(spec, str):
        if spec in ("1D", "1d"):
            return "1D", float(DAY_US)
        if spec in ("1W", "1w"):
            return "1W", 7.0 * DAY_US
        if spec == "month":
            return "month", 0.0
        try:
            return _fixed(durations.parse(spec))
        except durations.DurationError as e:
            raise CalendarError(f"timeframe spec {spec!r}: expected \"1D\", \"1W\", \"month\" or a duration such as "
                                "\"1h\"", [e.hint]) from None
    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        return _fixed(spec)
    raise CalendarError(f"timeframe spec {spec!r}: expected \"1D\", \"1W\", \"month\" or a duration such as \"1h\"")


def _fixed(us):
    if us != int(us) or us <= 0 or DAY_US % int(us) != 0:
        raise CalendarError(f"a period of {us} us doesn't divide a day evenly")
    if us == DAY_US:
        return "1D", float(DAY_US)
    return "fixed", float(us)


def spec_label(kind, period) -> str:
    if kind != "fixed":
        return kind
    for unit, us in (("h", 3_600_000_000), ("min", 60_000_000), ("s", 1_000_000), ("ms", 1_000)):
        if period % us == 0:
            return f"{int(period // us)}{unit}"
    return f"{int(period)}us"


# --- tables -------------------------------------------------------------------------------
class Table:
    """The buckets of one spec on one calendar: sorted, non-overlapping
    ``[start, end)`` instants (µs) with trading dates (days), as the engines
    read them. Built lazily: piece ``k`` holds the buckets whose trading dates
    (for ``"1W"``, whose Mondays) fall in calendar year ``k``; pieces are in
    time order, so a cursor ``(k, i)`` only moves forward. The range is
    ``[lo, hi)``: from the first bucket's start to the last one's end. Only
    whole weeks and months inside the calendar's range are buckets.

    Each bucket is a union of **parts**, the in-session stretches it covers: a
    session's ``"1D"`` bucket is its open to its close less its break, a
    ``"1W"`` or ``"month"`` bucket the parts of its sessions. A row counts in
    a bucket only inside one of its parts; a row between them (a break, the
    night, a weekend) belongs to no bar, on every timeframe. On ``"24/7"`` and
    for fixed sub-buckets a bucket is its own single part. The cursor walks
    the parts."""

    def __init__(self, calendar: Calendar, kind: str, period: float, hours: str):
        if kind not in KINDS:
            raise CalendarError(f"unknown table kind {kind!r}")
        if hours not in ("regular", "extended"):
            raise CalendarError(f"hours={hours!r}: expected \"regular\" or \"extended\"")
        if hours == "extended" and not calendar.has_extended:
            raise CalendarError(f"calendar {calendar.name!r} has no extended hours",
                                ["leave `hours` out, or pass `extended=` to a `Calendar`"])
        self.calendar, self.kind, self.period, self.hours = calendar, kind, float(period), hours
        self.label = f"{spec_label(kind, period)} {calendar.name}" + (" extended" if hours == "extended" else "")
        self.first_year, self.last_year = calendar.start.year, calendar.end.year
        self.id = -1
        self._pieces: dict = {}
        self._bounds = None

    def __repr__(self):
        return f"<table {self.label}>"

    # -- pieces ------------------------------------------------------------------------
    def piece(self, k: int):
        """``(starts, ends, dates)`` of piece ``k``'s buckets, as float64 arrays."""
        return self._piece(k)[:3]

    def parts(self, k: int):
        """``(starts, ends, bucket)`` of piece ``k``'s parts: in-session stretches, and the
        index in the piece of the bucket each belongs to."""
        return self._piece(k)[3:]

    def _piece(self, k: int, cache: bool = True):
        p = self._pieces.get(k)
        if p is None:
            if self.first_year <= k <= self.last_year:
                rows = [np.asarray(a, dtype=np.int64).reshape(-1) for a in self._build(k)]
            else:
                rows = [np.zeros(0, np.int64)] * 3
            if len(rows) == 3:                    # each bucket is its own single part
                rows += [rows[0], rows[1], np.arange(len(rows[0]), dtype=np.int64)]
            s, e, d, ps, pe, pb = rows
            bad = np.flatnonzero(~(s < e) | np.r_[False, s[1:] < e[:-1]])
            if len(bad):
                raise CalendarError(f"calendar {self.calendar.name!r}: its {spec_label(self.kind, self.period)} "
                                    f"buckets overlap or are empty near {_iso(s[bad[0]])}",
                                    ["sessions must not overlap: check the open and close times"])
            if len(s) and (np.abs(s).max() >= 2 ** 53 or np.abs(e).max() >= 2 ** 53):
                raise CalendarError("a calendar table entry is beyond 2^53 us")
            ok = (ps < pe) & np.r_[True, ps[1:] >= pe[:-1]] & np.r_[True, pb[1:] >= pb[:-1]]
            ok &= (ps >= s[pb]) & (pe <= e[pb]) if len(pb) else ok
            if not ok.all() or (len(s) and set(pb.tolist()) != set(range(len(s)))):
                raise CalendarError(f"calendar {self.calendar.name!r}: inconsistent sessions near "
                                    f"{_iso(ps[np.argmin(ok)]) if len(ps) else '?'}")
            p = tuple(a.astype(np.float64) for a in rows[:5]) + (rows[5],)
            if cache:
                self._pieces[k] = p
        return p

    def _build(self, k: int):
        cal = self.calendar
        y0, y1 = _dt.date(k, 1, 1), _dt.date(k, 12, 31)
        if cal.kind == "24/7":
            return self._build_continuous(k, y0, y1)
        ext = self.hours == "extended"
        if self.kind == "1D":
            sess = cal.sessions(y0, y1, ext)
            parts = [(a, z, j) for j, (o, c, b0, b1, _) in enumerate(sess) for a, z in session_parts(o, c, b0, b1)]
            return _columns([(o, c, lab) for o, c, _, _, lab in sess]) + _columns(parts)
        if self.kind == "fixed":
            p = int(self.period)
            chunks = []
            for o, c, b0, b1, lab in cal.sessions(y0, y1, ext):
                for a, z in ([(o, b0), (b1, c)] if b0 is not None else [(o, c)]):
                    s = np.arange(a, z, p, dtype=np.int64)
                    chunks.append((s, np.minimum(s + p, z), np.full(len(s), lab, np.int64)))
            return _concat(chunks)
        if self.kind == "1W":
            m0 = y0 + _dt.timedelta(days=(7 - y0.weekday()) % 7)     # the first Monday of year k
            m1 = y1 - _dt.timedelta(days=y1.weekday())                # the last
            sess = cal.sessions(m0, m1 + _dt.timedelta(days=6), ext)
            group = lambda lab: lab - (lab + 3) % 7                    # noqa: E731 (1970-01-01 was a Thursday)
            first, last = days(max(m0, _monday_on_or_after(cal.start))), days(min(m1, _monday_before(cal.end)))
        else:  # month
            sess = cal.sessions(y0, y1, ext)

            def group(lab):
                d = EPOCH_DATE + _dt.timedelta(days=lab)
                return days(d.replace(day=1))
            first = days(_first_month_on_or_after(cal.start))
            last = days(_last_month_ending_by(cal.end))
        out, members = [], []
        for o, c, b0, b1, lab in sess:
            g = group(lab)
            if not first <= g <= last:
                continue  # a week or month not wholly inside the calendar's range
            if out and out[-1][3] == g:
                out[-1] = (out[-1][0], c, out[-1][2], g)
                members[-1] += session_parts(o, c, b0, b1)
            else:
                out.append((o, c, lab, g))
                members.append(session_parts(o, c, b0, b1))
        parts = [(a, z, j) for j, m in enumerate(members) for a, z in group_parts(m)]
        return _columns([(o, c, lab) for o, c, lab, _ in out]) + _columns(parts)

    def _build_continuous(self, k, y0, y1):
        cal, z = self.calendar, zone(self.calendar.tz)
        zero = _dt.timedelta(0)
        if self.kind == "1W":
            d = max(y0 + _dt.timedelta(days=(7 - y0.weekday()) % 7), _monday_on_or_after(cal.start))
            last = min(y1, _monday_before(cal.end))
            out = []
            while d <= last:
                out.append((instant(d, zero, z), instant(d + _dt.timedelta(days=7), zero, z), days(d)))
                d += _dt.timedelta(days=7)
            return _columns(out)
        if self.kind == "month":
            out = []
            first, last = _first_month_on_or_after(cal.start), _last_month_ending_by(cal.end)
            for m in range(1, 13):
                d = _dt.date(k, m, 1)
                if first <= d <= last:
                    nxt = _dt.date(k + (m == 12), m % 12 + 1, 1)
                    out.append((instant(d, zero, z), instant(nxt, zero, z), days(d)))
            return _columns(out)
        d, last = max(y0, cal.start), min(y1, cal.end)
        p = int(self.period)
        days_out, chunks = [], []
        a = instant(d, zero, z) if d <= last else 0
        while d <= last:
            b = instant(d + _ONE_DAY, zero, z)
            lab = days(d)
            if a == b:  # a date the zone skipped, moving across the date line (Samoa's 30 December 2011): no bucket
                pass
            elif self.kind == "1D":
                days_out.append((a, b, lab))
            elif b - a == DAY_US and _offset(a, z) == _offset(b - 1, z):
                s = np.arange(a, b, p, dtype=np.int64)              # no change of offset today: whole periods
                chunks.append((s, s + p, np.full(len(s), lab, np.int64)))
            else:
                bounds = np.array([instant(d, _dt.timedelta(microseconds=s), z) for s in range(0, DAY_US, p)] + [b],
                                  dtype=np.int64)
                keep = bounds[:-1] < bounds[1:]                     # a skipped local hour has no bucket
                chunks.append((bounds[:-1][keep], bounds[1:][keep], np.full(int(keep.sum()), lab, np.int64)))
            d += _ONE_DAY
            a = b
        return _columns(days_out) if self.kind == "1D" else _concat(chunks)

    # -- range and lookup ------------------------------------------------------------
    def bounds(self):
        """``(lo, hi)``: the table covers ``lo <= t < hi``."""
        if self._bounds is None:
            lo = hi = None
            for k in range(self.first_year, self.last_year + 1):
                s, _, _ = self.piece(k)
                if len(s):
                    lo = float(s[0])
                    break
            for k in range(self.last_year, self.first_year - 1, -1):
                _, e, _ = self.piece(k)
                if len(e):
                    hi = float(e[-1])
                    break
            if lo is None:
                raise CalendarError(f"calendar {self.calendar.name!r} has no {spec_label(self.kind, self.period)} "
                                    f"buckets between {self.calendar.start} and {self.calendar.end}")
            self._bounds = (lo, hi)
        return self._bounds

    def _years_near(self, t: float):
        """Candidate pieces for the bucket at or after ``t``: a bucket's trading
        date (or Monday, or first of the month) is at most ~5 weeks before it ends."""
        a = (EPOCH + _dt.timedelta(microseconds=int(t) - 40 * DAY_US)).year
        return max(a, self.first_year)

    def locate(self, t: float):
        """The cursor of the first part with ``end > t``, or None past the table."""
        lo, hi = self.bounds()
        if t >= hi:
            return None
        for k in range(self._years_near(t), self.last_year + 1):
            _, ends, _ = self.parts(k)
            i = int(np.searchsorted(ends, t, side="right"))
            if i < len(ends):
                return (k, i)
        return None

    def advance(self, cur, t: float):
        """Move ``cur`` forward past the parts that end at or before ``t``."""
        k, i = cur
        _, ends, _ = self.parts(k)
        while True:
            if i < len(ends):
                if ends[i] > t:
                    return (k, i)
                i += 1
                continue
            k += 1
            if k > self.last_year:
                return None
            i = 0
            _, ends, _ = self.parts(k)

    def bucket(self, cur):
        """``(start, end, date, part_start)`` at the cursor: the part's bucket, and where the part begins
        (a row before it is between sessions: in no bucket)."""
        k, i = cur
        s, e, d, ps, _, pb = self._piece(k)
        j = pb[i]
        return float(s[j]), float(e[j]), float(d[j]), float(ps[i])

    def arrays(self, lo: float | None = None, hi: float | None = None):
        """``(starts, ends, dates)`` as float64 arrays, for the whole table or
        for the pieces around ``[lo, hi]``: the eager table that the lazy pieces
        are equal to."""
        k0 = self.first_year if lo is None else self._years_near(lo)
        k1 = self.last_year if hi is None else min(self.last_year,
                                                    (EPOCH + _dt.timedelta(microseconds=int(hi) + 3 * DAY_US)).year)
        parts = [self.piece(k) for k in range(k0, k1 + 1)]
        if not parts:
            return tuple(np.zeros(0) for _ in range(3))
        return tuple(np.concatenate([p[j] for p in parts]) for j in range(3))

    def part_arrays(self, lo: float | None = None, hi: float | None = None):
        """``(part starts, part ends)`` as float64 arrays, as :meth:`arrays`."""
        k0 = self.first_year if lo is None else self._years_near(lo)
        k1 = self.last_year if hi is None else min(self.last_year,
                                                    (EPOCH + _dt.timedelta(microseconds=int(hi) + 3 * DAY_US)).year)
        parts = [self.parts(k) for k in range(k0, k1 + 1)]
        if not parts:
            return np.zeros(0), np.zeros(0)
        return tuple(np.concatenate([p[j] for p in parts]) for j in range(2))

    def check(self, us, name: str, labels=None) -> None:
        """Raise ``ValueError`` naming the first timestamp outside ``[lo, hi)`` (§3.7)."""
        us = np.asarray(us, dtype=np.float64)
        if not len(us):
            return
        lo, hi = self.bounds()
        bad = np.flatnonzero((us < lo) | (us >= hi))
        if len(bad):
            j = int(bad[0])
            raise range_error(name, j if labels is None else int(labels[j]), us[j], self)

    def contains(self, t: float) -> bool:
        lo, hi = self.bounds()
        return lo <= t < hi

    # -- the IR's encoding (design 0018, §5.2 and §13) ---------------------------------
    def encoding(self) -> "Encoding":
        """The whole table, over the calendar's stated range, compressed
        losslessly into runs of evenly spaced buckets (and repeated groups of
        runs): see :class:`Encoding`. Deterministic, and cached."""
        enc = getattr(self, "_encoding", None)
        if enc is None:
            enc = self._encoding = encode(self)
        return enc


class Encoding:
    """A table as the IR writes it (design 0018, §5.2): ``shapes``, then
    ``entries``.

    * A **shape** is a bucket's parts relative to its start, ``((off, len),
      ...)``: sorted, non-overlapping, the first at 0; the bucket's length is
      the last part's end. Shapes are numbered in order of first use.
    * A **run** ``(n, start, step, date, dstep, shape)`` is ``n`` buckets of
      one shape: bucket ``k`` starts at ``start + k * step`` and has the date
      ``date + k * dstep`` (``step`` and ``dstep`` are 0 when ``n`` is 1).
    * A **group** ``(count, period, dperiod, runs)`` repeats a block of runs
      ``count`` times, repetition ``r`` shifted by ``r * period`` µs and
      ``r * dperiod`` days.

    The entries, in order, are either a run or a group. The encoder is
    greedy and deterministic: maximal runs from the left, then at each run
    the group (a block of up to ``GROUP_MAX`` runs, repeated as often as it
    is) that covers the most runs per line it takes, the shortest block on a
    tie, or the run alone when no group saves a line.
    Decoding (:func:`decode`) gives :meth:`Table.arrays` and
    :meth:`Table.part_arrays` back bit for bit."""

    __slots__ = ("shapes", "entries", "buckets")

    def __init__(self, shapes, entries, buckets):
        self.shapes, self.entries, self.buckets = shapes, entries, buckets

    def lines(self, local_id: int) -> list:
        """The IR lines: ``calendar <id> <shapes> <entries>``, the shape lines,
        then each entry (a group line is followed by its runs' lines)."""
        out = [f"calendar {local_id} {len(self.shapes)} {len(self.entries)}"]
        for sh in self.shapes:
            out.append(" ".join(["shape", str(len(sh)), *(f"{o} {n}" for o, n in sh)]))
        for ent in self.entries:
            if ent[0] == "run":
                out.append("run " + " ".join(map(str, ent[1])))
            else:
                count, period, dperiod, runs = ent[1]
                out.append(f"group {count} {period} {dperiod} {len(runs)}")
                out.extend("run " + " ".join(map(str, r)) for r in runs)
        return out


GROUP_MAX = 64  # the longest block of runs a group repeats


def _shape_ids(s, e, ps, pe, pb, shapes: dict) -> np.ndarray:
    """Each bucket's shape id, interning new shapes in order of first use."""
    n = len(s)
    if len(ps) == n and np.array_equal(ps, s) and np.array_equal(pe, e):    # each bucket is its own single part
        lens = e - s
        uniq, first, inv = np.unique(lens, return_index=True, return_inverse=True)
        ids = np.empty(len(uniq), np.int64)
        for j in np.argsort(first, kind="stable"):
            ids[j] = shapes.setdefault(((0, int(uniq[j])),), len(shapes))
        return ids[inv]
    out = np.empty(n, np.int64)
    bounds = np.searchsorted(pb, np.arange(n + 1), side="left")
    for j in range(n):
        a, b = bounds[j], bounds[j + 1]
        sh = tuple((int(x) - int(s[j]), int(y) - int(x)) for x, y in zip(ps[a:b], pe[a:b]))
        if not sh or sh[0][0] != 0 or sh[-1][0] + sh[-1][1] != int(e[j]) - int(s[j]):
            raise CalendarError(f"calendar table {s[j]}: a bucket must run from its first part's start to its "
                                "last part's end")
        out[j] = shapes.setdefault(sh, len(shapes))
    return out


def _runs(s, d, sid, final: bool, out: list) -> int:
    """Append the maximal runs of buckets ``(s, d, sid)`` to ``out``, from the
    left; returns where the last, still open run starts (``len(s)`` if
    ``final``): its buckets are carried into the next chunk."""
    N = len(s)
    if N == 0:
        return 0
    ds, dd = np.diff(s), np.diff(d)
    same = sid[1:] == sid[:-1]
    stretch = np.zeros(max(N - 1, 0), np.int64)
    if N > 1:
        change = np.r_[True, (ds[1:] != ds[:-1]) | (dd[1:] != dd[:-1]) | (same[1:] != same[:-1])]
        starts = np.flatnonzero(change)
        ends = np.r_[starts[1:], N - 1]
        seg = np.cumsum(change) - 1
        stretch = np.where(same, ends[seg] - np.arange(N - 1), 0)
    i = 0
    while i < N:
        n = 1 + int(stretch[i]) if i < N - 1 else 1
        if i + n == N and not final:
            return i
        if n == 1:
            out.append((1, int(s[i]), 0, int(d[i]), 0, int(sid[i])))
        else:
            out.append((n, int(s[i]), int(ds[i]), int(d[i]), int(dd[i]), int(sid[i])))
        i += n
    return N


def _groups(runs: list) -> list:
    """The entries: runs, and groups of repeated blocks of runs (see `Encoding`)."""
    M = len(runs)
    if M == 0:
        return []
    keys: dict = {}
    key = np.array([keys.setdefault((r[0], r[2], r[4], r[5]), len(keys)) for r in runs], np.int64)
    st = np.array([r[1] for r in runs], np.int64)
    dt = np.array([r[3] for r in runs], np.int64)
    stretch = {}  # L -> for each run i, how many runs from i repeat the run L before them, by one shift
    for L in range(1, min(GROUP_MAX, M // 2) + 1):
        ok = key[L:] == key[:-L]
        P, D = st[L:] - st[:-L], dt[L:] - dt[:-L]
        m = len(ok)
        change = np.r_[True, (P[1:] != P[:-1]) | (D[1:] != D[:-1]) | (ok[1:] != ok[:-1])]
        starts = np.flatnonzero(change)
        ends = np.r_[starts[1:], m]
        seg = np.cumsum(change) - 1
        stretch[L] = (np.where(ok, ends[seg] - np.arange(m), 0), P, D)
    out = []
    i = 0
    while i < M:
        best = None  # (runs covered per line, L, count): the densest group, the shortest block on a tie
        for L in range(1, min(GROUP_MAX, (M - i) // 2) + 1):
            s_l, _, _ = stretch[L]
            c = 1 + int(s_l[i]) // L if i < len(s_l) else 1
            if c >= 2 and c * L > 1 + L:
                density = (c * L) / (1 + L)
                if best is None or density > best[0]:
                    best = (density, L, c)
        if best is None:
            out.append(("run", runs[i]))
            i += 1
            continue
        _, L, c = best
        _, P, D = stretch[L]
        out.append(("group", (c, int(P[i]), int(D[i]), runs[i:i + L])))
        i += c * L
    return out


def encode(table: Table) -> Encoding:
    """The table over its whole range as an :class:`Encoding`. Pieces are
    built a year at a time and not kept (a one-minute ``"FX"`` table is about
    49 million buckets); the run still open at the end of a piece carries into
    the next, so the runs are the same as from one pass over the whole table."""
    table.bounds()                                  # raises for a table with no buckets
    shapes: dict = {}
    runs: list = []
    carry = (np.zeros(0, np.int64),) * 3
    count = 0
    for k in range(table.first_year, table.last_year + 1):
        s, e, d, ps, pe, pb = table._piece(k, cache=False)
        s, e, d, ps, pe = (a.astype(np.int64) for a in (s, e, d, ps, pe))
        count += len(s)
        sid = _shape_ids(s, e, ps, pe, pb, shapes)
        cs, cd, cid = (np.concatenate([c, x]) for c, x in zip(carry, (s, d, sid)))
        at = _runs(cs, cd, cid, k == table.last_year, runs)
        carry = (cs[at:], cd[at:], cid[at:])
    if len(carry[0]):
        _runs(*carry, True, runs)
    order = sorted(shapes, key=shapes.get)
    return Encoding(order, _groups(runs), count)


def decode(enc: Encoding):
    """``(starts, ends, dates, part starts, part ends, part bucket)`` of an
    encoding, as int64 arrays: the inverse of :func:`encode` (for tests)."""
    bs, bd, bsh = [], [], []
    for kind, ent in enc.entries:
        if kind == "run":
            reps, period, dperiod, block = 1, 0, 0, [ent]
        else:
            reps, period, dperiod, block = ent
        for r in range(reps):
            for n, start, step, date, dstep, sh in block:
                k = np.arange(n, dtype=np.int64)
                bs.append(start + r * period + k * step)
                bd.append(date + r * dperiod + k * dstep)
                bsh.append(np.full(n, sh, np.int64))
    s = np.concatenate(bs) if bs else np.zeros(0, np.int64)
    d = np.concatenate(bd) if bd else np.zeros(0, np.int64)
    sh = np.concatenate(bsh) if bsh else np.zeros(0, np.int64)
    lens = np.array([o + n for o, n in (shp[-1] for shp in enc.shapes)], np.int64)
    e = s + lens[sh]
    width = np.array([len(shp) for shp in enc.shapes], np.int64)
    first = np.r_[0, np.cumsum(width)[:-1]]
    po_all = np.array([o for shp in enc.shapes for o, _ in shp], np.int64)
    pl_all = np.array([n for shp in enc.shapes for _, n in shp], np.int64)
    nparts = width[sh]
    pb = np.repeat(np.arange(len(s), dtype=np.int64), nparts)
    within = np.arange(len(pb), dtype=np.int64) - np.repeat(np.cumsum(nparts) - nparts, nparts)
    j = first[sh][pb] + within
    po, pl = po_all[j], pl_all[j]
    ps = s[pb] + po
    return s, e, d, ps, ps + pl, pb


def session_parts(o, c, b0, b1) -> list:
    """A session's in-session stretches: its open to its close, less its break."""
    return [(o, b0), (b1, c)] if b0 is not None else [(o, c)]


def group_parts(parts: list) -> list:
    """The parts of a week or month: the union of its sessions' parts, so a row
    between two sessions counts in no bar, on the weekly clock as on the daily.
    Parts that touch (FX's days, each opening where the last closed) are one
    part: the same instants, and a table has one spelling (design 0018, §13)."""
    out = []
    for a, z in parts:
        if out and out[-1][1] == a:
            out[-1] = (out[-1][0], z)
        else:
            out.append((a, z))
    return out


def _columns(rows):
    if not rows:
        return [np.zeros(0, np.int64)] * 3
    return [np.array(c, dtype=np.int64) for c in zip(*rows)]


def _concat(chunks):
    if not chunks:
        return [np.zeros(0, np.int64)] * 3
    return [np.concatenate([c[j] for c in chunks]) for j in range(3)]


class AccountRange:
    """The range a broker's account rules read their calendar table over (design 0037, D1): a row at or after the
    evaluation's ``start`` outside it has no trading day, and is refused before anything runs, as for a timeframe
    (``range_error``'s message names the rules). A row before ``start`` looks up no day (warm-up rows may lie
    outside the calendar), so it isn't checked, on either engine."""

    kind = "account"

    def __init__(self, table: Table, start: float = -math.inf):
        self.table = table
        self.start = float(start)
        self.label = table.label

    def bounds(self):
        return self.table.bounds()

    def contains(self, t: float) -> bool:
        return t < self.start or self.table.contains(t)

    def check(self, us, name: str, labels=None) -> None:
        us = np.asarray(us, dtype=np.float64)
        if not len(us):
            return
        lo, hi = self.bounds()
        bad = np.flatnonzero(~(us < self.start) & ((us < lo) | (us >= hi)))
        if len(bad):
            j = int(bad[0])
            raise range_error(name, j if labels is None else int(labels[j]), us[j], self)


def range_error(name, row, t, table: Table) -> ValueError:
    lo, hi = table.bounds()
    where = "this update" if row is None else f"row {row}"
    if table.kind == "account":
        return ValueError(f"timestamp `{name}`: {where} ({_iso(t)}) is outside the calendar {table.label} that the "
                          f"account rules read, which covers {_iso(lo)} to {_iso(hi)}: a row there has no trading "
                          "day. Use a calendar whose range covers the data (`Calendar(..., start=, end=)`, or "
                          "`Calendar.exchange(code, start=, end=)`) (design 0037, D1)")
    if table.kind == "timetable":
        return ValueError(f"timestamp `{name}`: {where} ({_iso(t)}) is outside the {table.label} that prices this "
                          f"strategy's costs, which covers {_iso(lo)} to {_iso(hi)}: give `by_time` a calendar whose "
                          "range covers the data (`Calendar(..., start=, end=)`) (design 0039, D5)")
    return ValueError(f"timestamp `{name}`: {where} ({_iso(t)}) is outside the calendar of timeframe "
                      f"{table.label}, which covers {_iso(lo)} to {_iso(hi)}: a row there can't be put in a "
                      "bucket. Use a calendar whose range covers the data (`Calendar(..., start=, end=)`, or "
                      "`Calendar.exchange(code, start=, end=)`) (design 0018, §3.7)")


def _iso(us) -> str:
    try:
        return (EPOCH + _dt.timedelta(microseconds=int(us))).strftime("%Y-%m-%d %H:%M UTC")
    except (OverflowError, ValueError):
        return f"{us:.0f} us"


def _monday_on_or_after(d):
    return d + _dt.timedelta(days=(7 - d.weekday()) % 7)


def _monday_before(d):
    """The Monday of the last ISO week that ends on or before ``d``."""
    return d - _dt.timedelta(days=(d.weekday() + 1) % 7) - _dt.timedelta(days=6)


def _first_month_on_or_after(d):
    if d.day == 1:
        return d
    return _dt.date(d.year + (d.month == 12), d.month % 12 + 1, 1)


def _last_month_ending_by(d):
    nxt = d + _ONE_DAY
    if nxt.day == 1:
        return d.replace(day=1)
    first = d.replace(day=1)
    return _dt.date(first.year - (first.month == 1), (first.month - 2) % 12 + 1, 1)


# --- built-ins and the registry -------------------------------------------------------
_TABLES: list = []
_TABLE_IDS: dict = {}
_late_cme_warned = False


def _warn_late_cme(version) -> None:
    """W0980, once per process: the installed ``exchange_calendars`` ends the CME day an hour late. A version that
    can't be read doesn't warn."""
    global _late_cme_warned
    numbers = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", str(version))
    if _late_cme_warned or numbers is None or tuple(int(n or 0) for n in numbers.groups()) >= CME_FIXED:
        return
    _late_cme_warned = True
    import warnings

    from .diagnostics import WeirWarning
    from .engine_py import _user_stacklevel
    warnings.warn(f"W0980: exchange_calendars {version} ends the CME day at 17:00 Chicago time instead of 16:00, so "
                  f"daily bars close late. Run `pip install -U \"{EXTRA}\"`. Live state saved with this calendar "
                  "must then be replayed.", WeirWarning, stacklevel=_user_stacklevel())


_EXCHANGES: dict = {}
_CONTINUOUS: dict = {}


def fx() -> Calendar:
    """``"FX"``: Sunday 17:00 to Friday 17:00 New York time, a day rolling at
    17:00 and labelled by the date it ends; no holidays."""
    return Calendar("America/New_York", {d: ("17:00", "17:00") for d in range(5)}, name="FX")


def continuous(tz="UTC") -> Calendar:
    """``"24/7"`` in ``tz``."""
    c = _CONTINUOUS.get(tz)
    if c is None:
        c = _CONTINUOUS[tz] = Calendar(tz, name="24/7" if tz == "UTC" else tz)
    return c


def resolve(calendar, tz="UTC") -> Calendar:
    """A timeframe's ``calendar=`` / ``tz=`` arguments as a ``Calendar``."""
    if isinstance(calendar, Calendar):
        if tz != "UTC":
            raise CalendarError("`tz=` applies to the \"24/7\" calendar only: a `Calendar` carries its own zone")
        return calendar
    if not isinstance(calendar, str):
        raise CalendarError(f"calendar must be \"24/7\", \"FX\", an exchange code or a `Calendar`, found "
                            f"{type(calendar).__name__}")
    if calendar == "24/7":
        return continuous(tz)
    if tz != "UTC":
        raise CalendarError(f"`tz=` applies to the \"24/7\" calendar only: {calendar!r} carries its own zone",
                            ["leave `tz` out"])
    if calendar == "FX":
        return fx()
    c = _EXCHANGES.get(calendar)
    if c is None:
        c = _EXCHANGES[calendar] = Calendar.exchange(calendar)
    return c


def table_for(calendar: Calendar, kind: str, period: float, hours: str = "regular") -> Table:
    key = (calendar.key, kind, float(period), hours)
    i = _TABLE_IDS.get(key)
    if i is None:
        tab = Table(calendar, kind, period, hours)
        tab.id = i = len(_TABLES)
        _TABLES.append(tab)
        _TABLE_IDS[key] = i
    return _TABLES[i]


_SESSION_TABLES: dict = {}   # "<calendar>@<digest>" -> a "1D" table's id, for session_close(..., calendar=)


def register_session_table(table: Table) -> str:
    """The name ``session_close(..., calendar=)``'s hidden fields give ``table``'s
    calendar: its name and a digest of its key (sessions, holidays, early
    closes, an exchange's schedule), stable from process to process, so that
    two calendars are two programs (different text and fingerprint) and the
    same calendar is one."""
    import hashlib
    name = "_".join(str(table.calendar.name).split())
    key = f"{name}@{hashlib.sha256(repr(table.calendar.key).encode()).hexdigest()[:16]}"
    _SESSION_TABLES[key] = table.id
    return key


def session_table(key: str) -> Table:
    return get_table(_SESSION_TABLES[key])


def session_ends(table: Table, us) -> np.ndarray:
    """For ``session_close(..., calendar=)``: the end of the bucket of ``table``
    that holds each timestamp (inside one of its parts), NaN for a timestamp
    between sessions. A timestamp outside the table's range raises, as a
    timeframe does (§3.7)."""
    us = np.asarray(us, dtype=np.float64)
    out = np.full(us.shape, np.nan)
    ok = ~np.isnan(us)
    if not ok.any():
        return out
    lo, hi = float(us[ok].min()), float(us[ok].max())
    t_lo, t_hi = table.bounds()
    if lo < t_lo or hi >= t_hi:
        bad = us[ok][(us[ok] < t_lo) | (us[ok] >= t_hi)][0]
        raise ValueError(f"timestamp {_iso(bad)} is outside calendar {table.calendar.name!r}, which "
                         f"`session_close(..., calendar=)` reads: it covers {_iso(t_lo)} to {_iso(t_hi)}. "
                         + ("Give the calendar a range that covers the data: "
                            + (f"`Calendar.exchange({table.calendar.name!r}, start=, end=)`"
                               if table.calendar._source is not None else "`Calendar(..., start=, end=)`")))
    k0 = table._years_near(lo)
    k1 = min(table.last_year, (EPOCH + _dt.timedelta(microseconds=int(hi) + 3 * DAY_US)).year)
    ps, pe, be = [], [], []
    for k in range(k0, k1 + 1):
        _, e, _, pstart, pend, pb = table._piece(k)
        ps.append(np.asarray(pstart, dtype=np.float64))
        pe.append(np.asarray(pend, dtype=np.float64))
        be.append(np.asarray(e, dtype=np.float64)[np.asarray(pb, dtype=np.intp)])
    ps, pe, be = (np.concatenate(a) for a in (ps, pe, be))
    if not len(pe):
        return out
    x = us[ok]
    j = np.minimum(np.searchsorted(pe, x, side="right"), len(pe) - 1)   # the first part ending after t
    inside = (pe[j] > x) & (ps[j] <= x)
    out[ok] = np.where(inside, be[j], np.nan)
    return out


def get_table(i: int) -> Table:
    """The table a `tf` node names by its ``table`` parameter."""
    return _TABLES[int(i)]


def clear_cache() -> None:
    """Forget every built piece (tables are rebuilt on use); for tests."""
    for t in _TABLES:
        t._pieces.clear()
        t._bounds = None
        t._encoding = None


def restamp_daily(data, calendar, *, hours="regular"):
    """Daily bars labelled by their date, stamped at their session's open instead (design 0023, §3.2).

    A row labelled D (00:00) ends at midnight with ``bar="1D"``, but live
    updates it at the session's close: an event between the close and
    midnight would be visible in a backtest and late live. With rows at the
    session's open and ``bar="session", calendar=...``, a row ends at its
    close (13:00 on a half day). ``data``: a frame indexed by dates (a
    DatetimeIndex, or a (date, instrument) MultiIndex); each date must be a
    session of ``calendar``. Returns a copy indexed by UTC instants."""
    import pandas as pd

    frames.pandas_table(data, "restamp_daily", "data", " indexed by dates, or by (date, instrument)")
    cal = resolve(calendar)
    multi = isinstance(data.index, pd.MultiIndex)
    if multi and data.index.nlevels == 2:
        from . import checks
        checks.index_way(data.index, "data")
    labels = data.index.get_level_values(0) if multi else data.index
    labels = clock.as_index(labels, "the index")
    if labels.tz is not None:
        labels = labels.tz_localize(None)
    if labels.hasnans:
        raise ValueError(f"restamp_daily: the date at row {int(np.argmax(np.asarray(labels.isna())))} is missing "
                         "(NaT)")
    days_ = labels.values.astype("datetime64[D]")
    if (days_.astype(labels.values.dtype) != labels.values).any():
        i = int(np.argmax(days_.astype(labels.values.dtype) != labels.values))
        raise ValueError(f"restamp_daily: row {i} ({labels[i]}) has a time of day: the index must hold dates")
    out = data.copy()
    if not len(days_):
        empty = pd.DatetimeIndex([], tz="UTC", dtype="datetime64[us, UTC]")
        if multi:
            out.index = pd.MultiIndex.from_arrays([empty, data.index.get_level_values(1)], names=data.index.names)
        else:
            out.index = empty.rename(data.index.name)
        return out
    n = days_.astype(np.int64).astype(np.float64)
    tab = table_for(cal, "1D", 0.0, hours)
    lo, hi = (n.min() - 3) * DAY_US, (n.max() + 3) * DAY_US
    starts, _, dates = tab.arrays(lo, hi)
    j = np.searchsorted(dates, n)
    ok = (j < len(dates)) & (dates[np.minimum(j, len(dates) - 1)] == n)
    if not ok.all():
        i = int(np.argmin(ok))
        raise ValueError(f"restamp_daily: {labels[i].date()} (row {i}) is not a session of {cal.name!r}")
    stamps = pd.to_datetime(starts[j].astype(np.int64), unit="us", utc=True)
    if multi:
        out.index = pd.MultiIndex.from_arrays([stamps, data.index.get_level_values(1)], names=data.index.names)
    else:
        out.index = pd.DatetimeIndex(stamps, name=data.index.name)
    return out


def table(spec, calendar="24/7", *, tz="UTC", hours="regular") -> Table:
    """The table of ``spec`` on a calendar given as ``timeframe`` takes it."""
    return resolve(calendar, tz).table(spec, hours=hours)


# --- design 0039, D5: costs by time of day -------------------------------------------
# A timetable is two small tables, independent of how many days its calendar's range holds: the zone's UTC offset
# from each change on (the offsets in force over the range), and its windows as one week of local time (each
# window's weekdays laid out from Monday 00:00, a window crossing midnight running into the next day). An instant
# `t` (µs) reads `local = t + offset(t)` (the offset by a binary search), its place in the week
# `w = fmod(local + 3 days, 1 week)` (plus a week when negative; 1970-01-01 was a Thursday), and the interval of the
# week holding `w` (another binary search): that window's value, else the default. Both engines do exactly these
# float operations, so they agree bit for bit, and stay timezone-free: zones and DST are resolved here, once. An
# instant's local time is a function of the instant, so a window that doesn't exist on a DST day (the skipped
# hour) shrinks to the instants that do, and a repeated hour is in the window its local time names on both passes.
WEEK_US = 7 * DAY_US
EPOCH_WEEKDAY_US = 3 * DAY_US         # local naive µs + this is µs since a Monday 00:00
TIMETABLE_FIRST = _dt.date(1970, 1, 1)
TIMETABLE_LAST = _dt.date(2100, 12, 31)
MAX_WINDOWS = 256                     # a timetable's windows (W0246 beyond): its week has at most 7 * 2 * 256 parts
_OFFSETS: dict = {}                   # zone name -> (segment starts, offsets), µs, for 1969-2101
_TIMETABLES: list = []
_TIMETABLE_IDS: dict = {}


def _zone_offsets(tz: str):
    """``(a, o)``: the zone's UTC offset ``o[j]`` (µs) holds from ``a[j]`` to ``a[j + 1]`` (``a[0]`` is far in the
    past), over 1969 to 2101: each change found day by day and placed to the second by bisection."""
    got = _OFFSETS.get(tz)
    if got is not None:
        return got
    z = zone(tz)
    off = lambda u: int(_offset(u, z) // _US)  # noqa: E731
    u = _us(_dt.datetime(1969, 1, 1, tzinfo=UTC))
    end = _us(_dt.datetime(2102, 1, 1, tzinfo=UTC))
    a, o = [-(1 << 62)], [off(u)]
    while u < end:
        nxt = u + DAY_US
        if off(nxt) != o[-1]:
            lo, hi = u // 1_000_000, nxt // 1_000_000  # seconds: changes fall on whole seconds
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if off(mid * 1_000_000) == o[-1]:
                    lo = mid
                else:
                    hi = mid
            a.append(hi * 1_000_000)
            o.append(off(hi * 1_000_000))
        u = nxt
    got = _OFFSETS[tz] = (np.array(a, dtype=np.int64), np.array(o, dtype=np.int64))
    return got


def clock_change_matters(tz: str, at_us, bar_us) -> bool:
    """Whether a change of the zone's clocks (1969 to 2101) can alter which bar of a local day is the first whose end,
    ``bar_us`` after its start, reaches the time of day ``at_us``: against reading the end as the start's time of day
    plus ``bar_us``, and telling the first by the bar before it. It can where

    - ``at`` lies between those two readings of the end, for some bar that a change falls in;
    - the clocks go back over ``at``, so it is reached, not reached, and reached again on one day;
    - the clocks go back over midnight, so a day comes back.

    ``bar_us=0``: the bar's start itself (``session_open``). It errs only towards yes: a different reading of one bar
    may still leave the same bar first."""
    if tz == "UTC":
        return False
    at, bar = int(at_us), int(bar_us)
    a, o = _zone_offsets(tz)
    for when, before, after in zip(a[1:].tolist(), o[:-1].tolist(), o[1:].tolist()):
        old, new = when + before, when + after     # the wall clock at the change, on each side
        step = new - old
        if step < 0:
            if (old - 1) // DAY_US > new // DAY_US:
                return True
            day = new // DAY_US * DAY_US           # reached before the change, and not at its first instant after
            if new + bar < day + at <= old - 1:
                return True
        for d in range((old - bar) // DAY_US, (old - 1) // DAY_US + 1) if bar else ():
            lo, hi = max(old - bar, d * DAY_US), min(old - 1, (d + 1) * DAY_US - 1)  # starts of the bars it falls in
            x = d * DAY_US + at - bar              # reached from this start on, by the start's time of day
            first, last = (x - step, x - 1) if step > 0 else (x, x - step - 1)       # where the readings differ
            if max(lo, first) <= min(hi, last):
                return True
    return False


def zone_lines(tz: str, local_id: int) -> list:
    """A calendar field's zone as a saved file carries it (LUC-119): ``zone <id> <name> <lo> <hi> <n>`` and one
    ``offset <from> <µs>`` line per change of the zone's UTC offset over ``[lo, hi)``, the first at ``lo``. The
    range is a ``"24/7"`` calendar's in that zone, 1970-01-01 to 2099-12-31 local time, as a ``tz=`` timetable's
    (design 0039, D5); the offsets are the timetables' own (``_zone_offsets``, from ``zoneinfo``), so the Rust
    engine computes each field from them with no time-zone database and agrees with :func:`clock.calendar_field`
    bit for bit inside the range. A zone of :func:`clock.later` has its zone's range and offsets, shifted."""
    name = tz
    tz, shift = zone_and_shift(name)
    z = zone(tz)
    zero = _dt.timedelta(0)
    lo, hi = instant(DEFAULT_START, zero, z), instant(DEFAULT_END + _ONE_DAY, zero, z)
    a, o = _zone_offsets(tz)
    a, o = a - shift, o + shift
    j = int(np.searchsorted(a, lo, side="right")) - 1
    k = int(np.searchsorted(a, hi, side="left"))
    offsets = [(lo, int(o[j]))] + [(int(a[i]), int(o[i])) for i in range(j + 1, k)]
    return [f"zone {local_id} {name} {lo} {hi} {len(offsets)}"] + [f"offset {f} {u}" for f, u in offsets]


def session_lines(key: str, local_id: int) -> list:
    """``session_close(..., calendar=)``'s session table as a saved file carries it (LUC-119): ``sessions <id>
    <key>``, then the calendar's ``"1D"`` table as a ``calendar <id> ...`` section (design 0018, §5.2), over its
    whole stated range."""
    return [f"sessions {local_id} {key}"] + session_table(key).encoding().lines(local_id)


def week_position(local):
    """A local naive time (µs since the epoch, a float or an array) as µs since its week's Monday 00:00: ``fmod``,
    exact, then a week added to a negative remainder (Rust's ``Timetable::week_position`` does the same)."""
    r = np.fmod(np.asarray(local, dtype=np.float64) + float(EPOCH_WEEKDAY_US), float(WEEK_US))
    return np.where(r < 0.0, r + float(WEEK_US), r)


def _window_spec(w, i) -> tuple:
    if not isinstance(w, (tuple, list)) or len(w) not in (3, 4):
        raise CalendarError(f"window {i}: expected (start, end, value) or (start, end, value, weekdays), found {w!r}")
    s, e = _tod(w[0], f"window {i} start"), _tod(w[1], f"window {i} end")
    value = _cost_value(w[2], f"window {i}'s value")
    wd = tuple(sorted(set(_weekdays(w[3])))) if len(w) == 4 else tuple(range(7))
    if not wd:
        raise CalendarError(f"window {i} has no weekday")
    if s == e or s == _dt.timedelta(hours=24):
        raise CalendarError(f"window {i} ({w[0]} to {w[1]}) is empty or starts at 24:00")
    s_us, e_us = s // _US, e // _US
    if e_us < s_us:
        e_us += DAY_US                               # it crosses midnight
    return s_us, e_us, wd, value


def _cost_value(v, what) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not 0.0 <= v < float("inf"):
        raise CalendarError(f"{what} {v!r} must be a finite number at least 0 (a cost)")
    return float(v) + 0.0                            # -0.0 is 0.0: equal inputs, equal text


def _week_parts(specs) -> list:
    """The windows as sorted, non-overlapping parts of one week: ``(start, end, index)`` in µs since Monday 00:00,
    a part reaching past the week's end wrapping to its start; None if two windows overlap."""
    parts = []
    for idx, (s, e, wd, _) in enumerate(specs, start=1):
        for d in wd:
            a, b = d * DAY_US + s, d * DAY_US + e
            if b <= WEEK_US:
                parts.append((a, b, idx))
            else:                                    # Sunday's crossing window runs into Monday
                parts += [(a, WEEK_US, idx), (0, b - WEEK_US, idx)]
    parts.sort()
    for (a0, b0, _), (a1, _, _) in zip(parts, parts[1:]):
        if a1 < b0:
            return None
    merged = []
    for a, b, idx in parts:                          # one window's parts that touch (day after day) are one
        if merged and merged[-1][2] == idx and merged[-1][1] == a:
            merged[-1] = (merged[-1][0], b, idx)
        else:
            merged.append((a, b, idx))
    return merged


class TimeTable:
    """A cost by time of day (design 0039, D5), from :func:`by_time`: a value for each window of local time, the
    default between them. ``offsets`` are the zone's UTC offset changes over the calendar's range ``[lo, hi)``
    (the first at ``lo``), ``week`` the windows as parts of one local week, both whole µs; ``values`` the default,
    then each window's. Equal inputs are one timetable (equality, hashing, the same id, text and fingerprint). It
    also serves as the range a backtest checks its timestamps against (``bounds``, ``contains``, ``check``).
    ``by_time(...)`` makes one; everything on it is private."""

    __slots__ = ("windows", "default", "calendar", "tz", "bar_us", "values", "week", "offsets", "lo", "hi", "id",
                 "key", "kind", "label", "_starts", "_part_starts")

    def __init__(self, specs, default, calendar: Calendar, bar_us: int, tz=None):
        self.windows = tuple(specs)                       # ((start µs, end µs, weekdays, value), ...)
        self.default, self.calendar, self.tz, self.bar_us = default, calendar, tz, bar_us
        self.values = (default,) + tuple(w[3] for w in specs)
        self.week = tuple(_week_parts(specs))
        z = zone(calendar.tz)
        zero = _dt.timedelta(0)
        self.lo = instant(calendar.start, zero, z)
        self.hi = instant(calendar.end + _ONE_DAY, zero, z)
        a, o = _zone_offsets(calendar.tz)
        j = int(np.searchsorted(a, self.lo, side="right")) - 1
        k = int(np.searchsorted(a, self.hi, side="left"))
        self.offsets = ((self.lo, int(o[j])),) + tuple((int(a[i]), int(o[i])) for i in range(j + 1, k))
        self._starts = [float(a) for a, _ in self.offsets]    # for `at`'s binary searches
        self._part_starts = [float(p[0]) for p in self.week]
        self.kind, self.label = "timetable", f"timetable on {calendar.name}"
        self.key = ("timetable", calendar.key, tuple((s, e, wd) for s, e, wd, _ in specs), self.values, bar_us, tz)
        i = _TIMETABLE_IDS.get(self.key)
        if i is None:
            i = _TIMETABLE_IDS[self.key] = len(_TIMETABLES)
            _TIMETABLES.append(self)
        self.id = i

    def __eq__(self, other):
        return isinstance(other, TimeTable) and other.key == self.key

    def __hash__(self):
        return hash(self.key)

    def __repr__(self):
        ws = []
        for s, e, wd, v in self.windows:
            end = _hhmm(e % DAY_US) if e != DAY_US else "24:00"
            ws.append(f"({_hhmm(s)!r}, {end!r}, {v!r}"
                      + ("" if len(wd) == 7 else ", " + repr(",".join(WEEKDAYS[d] for d in wd))) + ")")
        where = f"tz={self.tz!r}" if self.tz is not None else f"calendar={self.calendar.name!r}"
        bar = f", bar=\"{self.bar_us}us\"" if self.bar_us else ""
        return f"by_time([{', '.join(ws)}], default={self.default!r}, {where}{bar})"

    def lines(self, local_id: int) -> list:
        """The IR lines (design 0039, §3.4): ``timetable <id> <lo> <hi> <bar> <values> <offsets> <parts>``, then
        ``values ...``, one ``offset <from> <µs>`` line per offset change and one ``part <start> <end> <index>``
        line per part of the week."""
        out = [" ".join(map(str, ("timetable", local_id, self.lo, self.hi, self.bar_us, len(self.values),
                                  len(self.offsets), len(self.week)))),
               " ".join(["values", *map(repr, self.values)])]
        out += [f"offset {a} {o}" for a, o in self.offsets]
        out += [f"part {a} {b} {idx}" for a, b, idx in self.week]
        return out

    # -- the range a row's timestamp must be in (design 0018, D10) ---------------------
    def bounds(self):
        return float(self.lo), float(self.hi)

    def contains(self, t: float) -> bool:
        return self.lo <= t < self.hi

    def check(self, us, name: str, labels=None) -> None:
        """Raise ``ValueError`` naming the first timestamp outside ``[lo, hi)``."""
        us = np.asarray(us, dtype=np.float64)
        bad = np.flatnonzero((us < self.lo) | (us >= self.hi))
        if len(bad):
            j = int(bad[0])
            raise range_error(name, j if labels is None else int(labels[j]), us[j], self)

    # -- lookup --------------------------------------------------------------------------
    def index(self, us) -> np.ndarray:
        """Each instant's window index (0: the default), by the engines' arithmetic."""
        us = np.asarray(us, dtype=np.float64)
        starts = np.array([a for a, _ in self.offsets], dtype=np.float64)
        offs = np.array([o for _, o in self.offsets], dtype=np.float64)
        j = np.maximum(np.searchsorted(starts, us, side="right") - 1, 0)
        w = week_position(us + offs[j])
        if not self.week:
            return np.zeros(us.shape, np.int64)
        a = np.array([p[0] for p in self.week], dtype=np.float64)
        b = np.array([p[1] for p in self.week], dtype=np.float64)
        idx = np.array([p[2] for p in self.week], dtype=np.int64)
        k = np.searchsorted(a, w, side="right") - 1
        inside = (k >= 0) & (w < b[np.maximum(k, 0)])
        return np.where(inside, idx[np.maximum(k, 0)], 0)

    def value(self, us) -> np.ndarray:
        """The value at each instant (µs): the window's that contains it, else the default."""
        return np.asarray(self.values, dtype=np.float64)[self.index(us)]

    def at(self, t: float) -> float:
        """The value at one instant, as the brokers look it up (``index``'s arithmetic, without numpy)."""
        import bisect
        import math
        j = max(bisect.bisect_right(self._starts, t) - 1, 0)
        r = math.fmod((t + self.offsets[j][1]) + float(EPOCH_WEEKDAY_US), float(WEEK_US))
        w = r + float(WEEK_US) if r < 0.0 else r
        k = bisect.bisect_right(self._part_starts, w) - 1
        if k >= 0 and w < self.week[k][1]:
            return self.values[self.week[k][2]]
        return self.default



def _hhmm(us: int) -> str:
    sec = int(us) // 1_000_000
    h, m, s = sec // 3600, sec // 60 % 60, sec % 60
    return f"{h:02d}:{m:02d}" + (f":{s:02d}" if s else "")


def get_timetable(i: int) -> TimeTable:
    """The timetable a broker names by its id (design 0039, §3.4)."""
    return _TIMETABLES[int(i)]


def by_time(windows, default, *, tz=None, calendar=None, bar=None) -> TimeTable:
    """A cost by time of day (design 0039, D5), for any of ``Costs``' ``slippage``, ``half_spread``,
    ``slippage_pct`` and ``half_spread_pct``, in that field's units.

    ``windows`` is a list of ``(start, end, value)``, or ``(start, end, value, weekdays)``, with ``"HH:MM"``
    local times: ``[start, end)``, ``end`` before ``start`` crossing midnight, ``weekdays`` such as
    ``"Mon-Fri"`` (judged by the local date of the window's start). Windows may not overlap; at most 256.
    ``default`` is the value outside every window. Give one of ``tz`` (a zone, for a 24/7 market: the range
    1970-2099) or ``calendar`` (``"FX"``, an exchange code or a ``Calendar``, whose zone and range it uses; the
    range must be within 1970-2100). The calendar's sessions and holidays don't matter: only its zone and range.

    Every fill is priced at its bar's start, which is known before the bar opens; with ``bar=`` (the bar's
    length, ``"5min"``), a market-on-close is priced at the bar's last instant instead. A window that doesn't
    exist on a DST day shrinks to the instants that do, and a repeated hour belongs to the window its local
    time names, on both passes. Invalid input is W0246."""
    from .diagnostics import Diagnostic, WeirError, caller_loc
    try:
        if (tz is None) == (calendar is None):
            raise CalendarError("give one of `tz=` (a 24/7 market) or `calendar=`")
        cal = continuous(tz) if tz is not None else resolve(calendar)
        if cal.start < TIMETABLE_FIRST or cal.end > TIMETABLE_LAST:
            raise CalendarError(f"calendar {cal.name!r} covers {cal.start} to {cal.end}: a timetable's range must "
                                f"be within {TIMETABLE_FIRST} to {TIMETABLE_LAST}",
                                ["give a `Calendar(..., start=, end=)` within that range"])
        if isinstance(windows, (str, bytes)) or not hasattr(windows, "__iter__"):
            raise CalendarError(f"windows must be a list of (start, end, value), found {windows!r}")
        specs = [_window_spec(w, i) for i, w in enumerate(windows)]
        if not specs:
            raise CalendarError("a timetable needs at least one window (a constant is just a number)")
        if len(specs) > MAX_WINDOWS:
            raise CalendarError(f"a timetable has at most {MAX_WINDOWS} windows, found {len(specs)}")
        default = _cost_value(default, "default")
        specs = sorted(specs, key=lambda w: (w[0], w[1], w[2]))
        if _week_parts(specs) is None:
            raise CalendarError("two windows overlap")
        bar_us = 0
        if bar is not None:
            from .orders import _duration_us
            try:
                bar_us = _duration_us(bar, "bar")
            except ValueError as e:
                raise CalendarError(str(e)) from None
    except CalendarError as e:
        raise WeirError([Diagnostic("W0246", f"invalid timetable: {e}", caller_loc(), "by_time",
                                    list(getattr(e, "hints", ())) or
                                    ["by_time([(\"09:30\", \"09:45\", 0.03)], default=0.01, calendar=\"XNYS\") "
                                     "(design 0039, D5)"])]) from None
    return TimeTable(specs, default, cal, bar_us, tz)


__all__ = ["restamp_daily"]
