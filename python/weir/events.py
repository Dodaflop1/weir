"""Event inputs, joined to bars as of the time they became known (design 0023).

``eps: Events(actual=Price, estimate=Price, bar="1D")`` in a signal's
signature declares an event input: a table with one row per event, a
``known_at`` time and one column per declared field. ``backtest(df,
eps=table)`` passes the table. Its fields are values on the **event clock**,
which ticks once per event, in order of effective time ``e = known_at +
delay`` and then sequence (the table's order, or a ``seq`` column):
``lag(eps.actual, 4)`` is four reports ago. A row ``t`` sees exactly the
events with ``e <= end(t)``, where ``end(t) = t + bar`` (or the close of the
session containing ``t`` with ``bar="session"``): the instant the row's
outputs are computed. ``eps.at_open`` has the same accessors with ``t >= e``
(known when the bar opened); only it may be read by ``exit_on_close``.

Phase 1 (LUC-112): backtests on the Python engine, single instruments and
panels, per-instrument and global tables. Phase 2 (LUC-123): live, with
``live.event(...)``, late events and the event log (``weir.live``). Phase 3
(LUC-135): the Rust engine and the IR (IR 17): ``engine="auto"`` runs event
programs on Rust, and ``save()`` writes them.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import datetime as _dt
import warnings

import numpy as np

from .diagnostics import Diagnostic, WeirWarning, caller_loc
from .expr import _BAR_SET, Expr, _as_float, _duration_us, _is_duration, _need_series, _poison, report
from .units import ANNOTATION_TYPES, Bool, Duration, Ratio, Time, Type

# The kinds of an `ev` read node (§5.2): its params are (input, kind, event-program node, n, mode).
HELD, AGE, COUNT, ARRIVED, NEWCOUNT, NEWSUM = 0, 1, 2, 3, 4, 5
ADJUST = 6  # design 0020: the adjust kernel; `n` is its channel, an index into ADJUST_CHANNELS
# The adjust kernel's channels, in order (design 0020, §4.2): the product of the splits' q (new shares per old) so
# far, the product of the rolls' ratios (new / old) so far, the cash per share due on the row, and the row's step:
# q / roll of the splits and rolls due on the row (1 when none), the factor a raw price jumps by is 1 / step. The last
# (phase 5, IR 28) is the sum of the difference rolls' gaps (new - old) so far, of an input with a `gap` field.
ADJUST_CHANNELS = ("split", "roll", "cash", "step", "gap")
SPLIT, ROLL, CASH, STEP, GAP = range(len(ADJUST_CHANNELS))
KIND_NAMES = ("held", "age", "count", "arrived", "new_count", "new_sum", "adjust")
PLAIN, AT_OPEN = 0, 1  # visibility: `end(t) >= e`, or `t >= e` (`at_open`)
SESSION = "session"
SCOPES = ("instrument", "global")
VINTAGES = ("pit", "restated")
# Names a field can't take: the table's own columns and the accessors.
RESERVED = {"known_at", "period", "revision", "instrument", "seq", "age", "count", "arrived", "new_count",
            "new_sum", "first", "latest", "period_ago", "at_open", "name"}
MAX_US = 2.0 ** 53
LOG_MARK = "reported_known_at"  # the column that marks an event log (phase 2, D10)


def _w(code, message, loc, label, hints) -> None:
    report(Diagnostic(code, message, loc, label, hints))


# --- the declaration ---------------------------------------------------------------------------------------
class Events:
    """An event input, declared as a signal's annotation (design 0023, §3.1)::

        def pead(t: Time, close: Price,
                 eps: Events(actual=Price, estimate=Price, bar="1D", period=True, vintage="pit")) -> Ratio:

    * ``fields``: name -> unit, as input annotations take them (``Price``,
      ``Price(tick=...)``, ``Ratio``, ``Bool``, ``Category``, ``Time``). At
      least one.
    * ``bar``: the base bar length (``"1h"``, ``"1D"``), or ``"session"`` with
      ``calendar=`` (an 0018 calendar: ``"XNYS"``, a ``Calendar``): a row then
      ends at the close of the session containing it. Required.
    * ``delay``: a duration added to every ``known_at`` (default 0).
    * ``scope``: ``"instrument"`` (one table per instrument on a panel, with an
      ``instrument`` column) or ``"global"`` (one table for every instrument).
    * ``period``, ``revision``: whether the table has these columns.
    * ``vintage``: ``"pit"`` or ``"restated"``; required with ``period=True``
      (W0223). Values from a restated table are ``Restated`` (W0220).
    * ``dates``, ``tz``: ``dates="end", tz="America/New_York"`` reads a
      ``known_at`` of dates as the end of that local day.
    * ``real_midnights``: ``True`` says a ``known_at`` whose times are all at
      midnight holds real times, published at midnight. Without it such a
      column is refused: it is usually dates read as 00:00 (LUC-134).
    * ``t``: the name of the signal's ``Time`` input, when it has several.

    ``real_midnights`` is private."""

    _is_event_decl = True

    def __init__(self, *, bar=None, calendar=None, delay="0s", scope="instrument", period=False, revision=False,
                 vintage=None, dates=None, tz=None, t=None, real_midnights=False, **fields):
        self.bar, self.calendar, self.delay, self.scope = bar, calendar, delay, scope
        self.real_midnights = real_midnights
        self.period, self.revision, self.vintage, self.dates, self.tz, self.t = (period, revision, vintage, dates,
                                                                                 tz, t)
        self.fields = fields

    def __repr__(self):
        fields = ", ".join(f"{k}={getattr(v, 'name', v)}" for k, v in self.fields.items())
        return f"Events({fields}, bar={self.bar!r})"


class EventDecl:
    """A validated declaration, as the IR and the engine read it."""

    __slots__ = ("name", "fields", "bar", "table", "calendar", "delay", "scope", "period", "revision", "vintage",
                 "dates", "tz", "t_input", "loc", "real_midnights", "actions")

    def __init__(self, name, fields, bar, table, calendar, delay, scope, period, revision, vintage, dates, tz,
                 t_input, loc, real_midnights=False, actions=False):
        self.real_midnights = real_midnights
        self.actions = actions  # design 0020: the `actions` input the compiler adds for `adjusted()`
        self.name, self.fields, self.bar, self.table, self.calendar = name, fields, bar, table, calendar
        self.delay, self.scope, self.period, self.revision, self.vintage = delay, scope, period, revision, vintage
        self.dates, self.tz, self.t_input, self.loc = dates, tz, t_input, loc

    @property
    def restated(self) -> bool:
        return self.vintage == "restated"

    @property
    def gaps(self) -> bool:
        """Whether it is the `actions` input of back-adjusted prices, with a `gap` field (design 0020, phase 5)."""
        return self.actions and self.fields[-1][0] == "gap"

    @property
    def session(self) -> bool:
        return self.table is not None

    def bar_label(self) -> str:
        if self.actions:
            return "0: visible from the first row starting at or after known_at"
        if self.session:
            return f"session {self.table.calendar.name}"
        from .timeframes import period_label
        return period_label(self.bar)

    def describe(self) -> str:
        fields = ", ".join(f"{n}: {ty.name}" for n, ty in self.fields)
        extra = [f"bar {self.bar_label()}"]
        if self.delay:
            from .timeframes import period_label
            extra.append(f"delay {period_label(self.delay)}")
        extra.append("global" if self.scope == "global" else "per instrument")
        if self.period:
            extra.append(f"period, {self.vintage}" + (", revision" if self.revision else ""))
        return f"{fields}; {', '.join(extra)}"


def resolve(name: str, decl: Events, inputs: list, loc) -> EventDecl | None:
    """Check a declaration (W0222, W0223, W0207) against the signal's column inputs ``[(name, Type)]``."""
    from . import calendars as cals
    from .clock import check_timezone

    ok = True
    fields = []
    if not decl.fields:
        _w("W0222", f"event input `{name}` declares no fields", loc, "no fields",
           [f"declare its columns with their units, e.g. `{name}: Events(actual=Price, bar=\"1D\")`"])
        ok = False
    for fname, unit in decl.fields.items():
        ty = unit if isinstance(unit, Type) else ANNOTATION_TYPES.get(unit) if isinstance(unit, str) else None
        if fname in RESERVED:
            _w("W0222", f"event field `{fname}` of `{name}` has a reserved name", loc, fname,
               [f"`{fname}` is a column or an accessor of every event input; rename the field"])
            ok = False
        elif ty is None or ty.is_error:
            _w("W0222", f"event field `{fname}` of `{name}` has no unit", loc, fname,
               ["give each field a unit: Price, Price(tick=...), Volume, Ratio, Bool, Category or Time"])
            ok = False
        else:
            fields.append((fname, ty))
    bar = table = None
    if decl.bar is None:
        _w("W0222", f"event input `{name}` needs `bar=`, the base bar length", loc, "no bar=",
           ['an event is visible on the first row whose end (`t + bar`) reaches it, which needs the bar\'s length: '
            'e.g. `bar="1h"`, `bar="1D"`, or `bar="session", calendar="XNYS"`'])
        ok = False
    elif isinstance(decl.bar, str) and decl.bar.strip() == SESSION:
        if decl.calendar is None:
            _w("W0222", f"`bar=\"session\"` of `{name}` needs `calendar=`", loc, "which sessions?",
               ['e.g. `bar="session", calendar="XNYS"`: a row ends at the close of its session'])
            ok = False
        else:
            try:
                cal = cals.resolve(decl.calendar)
                if cal.kind == "24/7":
                    raise cals.CalendarError("a session calendar is needed: \"24/7\" has no sessions",
                                             ['for 24/7 markets use a duration, e.g. `bar="1D"`'])
                table = cals.table_for(cal, "1D", 0.0)
                table.bounds()
            except cals.CalendarError as e:
                _w("W0222", f"`calendar=` of `{name}`: {e}", loc, "calendar=",
                   e.hints or ['e.g. `calendar="XNYS"` or a `Calendar` object'])
                ok = False
    elif _is_duration(decl.bar):
        bar = _duration_us(decl.bar, "Events", loc, "bar length")
        ok = ok and bar is not None
        if decl.calendar is not None:
            _w("W0222", f"`calendar=` of `{name}` needs `bar=\"session\"`", loc, "calendar=",
               ['a calendar sets the rows\' ends only for session bars: `bar="session", calendar=...`'])
            ok = False
    else:
        _w("W0222", f"`bar=` of `{name}` must be a duration or \"session\", found {decl.bar!r}", loc, "bar=",
           ['e.g. `bar="1h"` or `bar="session", calendar="XNYS"`'])
        ok = False
    delay = 0.0
    if decl.delay is not None:
        if _is_duration(decl.delay):
            delay = _duration_us(decl.delay, "Events", loc, "delay", zero=True)
        else:  # as `bar=`: a number isn't a duration (which unit?)
            _w("W0222", f"`delay=` of `{name}` must be a duration, found {decl.delay!r}", loc, "delay=",
               ['e.g. `delay="5min"`, `delay="250ms"` or `delay=minutes(5)`: a publication or processing lag, '
                "added to every `known_at`"])
            delay = None
        ok = ok and delay is not None
    if decl.scope not in SCOPES:
        _w("W0222", f"`scope=` of `{name}` must be \"instrument\" or \"global\", found {decl.scope!r}", loc,
           "scope=", ['`scope="global"` for one table that applies to every instrument (macro releases)'])
        ok = False
    if decl.vintage is not None and decl.vintage not in VINTAGES:
        _w("W0223", f"`vintage=` of `{name}` must be \"pit\" or \"restated\", found {decl.vintage!r}", loc,
           "vintage=", ['"pit": every row was known at its known_at; "restated": final values stamped with the '
                        "first print's time"])
        ok = False
    elif decl.period and decl.vintage is None:
        _w("W0223", f"event input `{name}` has `period=True` but no `vintage=`", loc, "which values?",
           ['say what the table holds: `vintage="pit"` (point in time: a revision is a later row for the same '
            'period) or `vintage="restated"` (final values stamped with the first print\'s time, a vendor\'s '
            '"latest"); there is no default, because only the declaration tells them apart'])
        ok = False
    if decl.revision and not decl.period:
        _w("W0222", f"`revision=True` of `{name}` needs `period=True`", loc, "revision=",
           ["a revision number counts the prints of one period"])
        ok = False
    if decl.dates is not None or decl.tz is not None:
        if decl.dates != "end":
            _w("W0222", f"`dates=` of `{name}` must be \"end\", found {decl.dates!r}", loc, "dates=",
               ['`dates="end", tz="America/New_York"` reads a date as the end of that local day'])
            ok = False
        elif decl.tz is None or check_timezone(decl.tz) is not None:
            _w("W0222", f"`dates=\"end\"` of `{name}` needs `tz=`, a time zone" if decl.tz is None else
               f"`tz=` of `{name}`: {check_timezone(decl.tz)}", loc, "tz=",
               ['the end of a day depends on where: e.g. `tz="America/New_York"`'])
            ok = False
    real_midnights = bool(decl.real_midnights) if isinstance(decl.real_midnights, np.bool_) else decl.real_midnights
    if not isinstance(real_midnights, bool):
        _w("W0222", f"`real_midnights=` of `{name}` must be True or False, found {decl.real_midnights!r}", loc,
           "real_midnights=", ["`real_midnights=True` says times all at midnight really were published then"])
        ok = False
    elif real_midnights and decl.dates is not None:
        _w("W0222", f"`{name}` declares both `dates=\"end\"` and `real_midnights=True`", loc, "real_midnights=",
           ["`dates=\"end\"` reads midnights as dates (the end of that day); `real_midnights=True` reads them as "
            "times: choose one"])
        ok = False
    times = [(i, n) for i, (n, ty) in enumerate(inputs) if ty is not None and ty.is_time]
    t_input = None
    if decl.t is not None:
        hit = [i for i, n in times if n == decl.t]
        if not hit:
            _w("W0222", f"`t=` of `{name}` must name the signal's `Time` input, found {decl.t!r}", loc, "t=",
               [f"the signal's `Time` inputs: {[n for _, n in times] or 'none'}"])
            ok = False
        else:
            t_input = hit[0]
    elif not times:
        _w("W0222", f"`{name}` is an event input, but the signal has no `Time` input", loc, "no `Time` input",
           ["add an input `t: Time` (a DataFrame's DatetimeIndex fills it): an event becomes visible on the first "
            "row whose end reaches its time, which needs each row's time"])
        ok = False
    elif len(times) > 1:
        _w("W0207", f"`{name}` is an event input, but the signal has {len(times)} `Time` inputs", loc,
           "which timestamp?", [f"name the rows' time: `Events(..., t=\"{times[0][1]}\")`"])
        ok = False
    else:
        t_input = times[0][0]
    if not ok:
        return None
    return EventDecl(name, tuple(fields), bar, table, decl.calendar, delay, decl.scope, bool(decl.period),
                     bool(decl.revision), decl.vintage, decl.dates, decl.tz, t_input, loc, real_midnights)


# --- the clock and the handle --------------------------------------------------------------------------------
class EventClock:
    """An event input's clock (D4): it ticks once per event. ``at_open`` reads the same events with the stricter
    visibility, so it is a clock of its own: mixing the two in one op is W0211."""

    __slots__ = ("k", "mode", "label", "handle", "key")

    def __init__(self, k, mode, label, handle):
        self.k, self.mode, self.label, self.handle = k, mode, label, handle
        self.key = ("events", k, mode)

    def __eq__(self, other):
        return isinstance(other, EventClock) and other.key == self.key

    def __hash__(self):
        return hash(self.key)

    def __repr__(self):
        return f"<clock {self.label}>"

    @property
    def on_name(self) -> str:
        return self.label


def event_clock(e) -> EventClock | None:
    """The event clock ``e`` steps on, if it is a value on exactly one event clock (an event-program node)."""
    if len(e.clocks) == 1:
        c = next(iter(e.clocks))
        if isinstance(c, EventClock):
            return c
    return None


def _on_this(x: Expr, clock: EventClock) -> bool:
    return not (x.clocks - {clock})


class EventInput:
    """The handle a signal's function receives for an event input: fields as attributes (values on the event
    clock), the bar-clock accessors (``age``, ``count``, ``arrived``, ``new_count``, ``new_sum``), the
    per-period accessors (``first``, ``latest``, ``period_ago``), and ``at_open``."""

    _is_events = True  # what `on=` accepts

    def __init__(self, decl: EventDecl, k: int, mode: int = PLAIN):
        self._decl, self._k, self._mode = decl, k, mode
        label = decl.name + (".at_open" if mode == AT_OPEN else "")
        self._clock = EventClock(k, mode, label, self)
        self._names = {n: j for j, (n, _) in enumerate(decl.fields)}
        if mode == PLAIN:
            self.at_open = EventInput(decl, k, AT_OPEN)

    def __repr__(self):
        return f"<events {self._clock.label}: {self._decl.describe()}>"

    # -- event-clock values --------------------------------------------------------------------------
    def _source(self, op, params, ty, loc, restated=False) -> Expr:
        e = Expr(op, (), params, ty, loc)
        e.clocks = frozenset((self._clock,))
        e.restated = restated
        return e

    def __getattr__(self, name):
        if name.startswith("_") or name not in self.__dict__.get("_names", {}):
            fields = list(self.__dict__.get("_names", {}))
            raise AttributeError(f"event input `{self._decl.name}` has no field or accessor `{name}`; its fields: "
                                 f"{fields}")
        j = self._names[name]
        return self._source("evf", (float(self._k), float(j)), self._decl.fields[j][1], caller_loc(),
                            restated=self._decl.restated)

    @property
    def known_at(self) -> Expr:
        """The event's effective time ``e`` (``known_at + delay``), a ``Time`` on the event clock."""
        return self._source("evk", (float(self._k),), Time, caller_loc())

    @property
    def period(self) -> Expr:
        """The end of the period the event describes, a ``Time`` on the event clock (``period=True``)."""
        loc = caller_loc()
        if not self._decl.period:
            return self._no_period("period", loc)
        return self._period(loc)

    def _period(self, loc):
        return self._source("evp", (float(self._k),), Time, loc)

    # -- bar-clock reads ------------------------------------------------------------------------------
    def _read(self, kind, ty, loc, x=None, n=0.0) -> Expr:
        args = () if x is None else (x,)
        return Expr("ev", args, (float(self._k), float(kind), -1.0, float(n), float(self._mode)), ty, loc)

    @property
    def age(self) -> Expr:
        """``end(t) - e`` of the last visible event (a ``Duration``, never negative), NaN before any."""
        return self._read(AGE, Duration, caller_loc())

    def count(self, window=None) -> Expr:
        """The visible events: all of them, or those with ``e`` in ``(end(t) - window, end(t)]``."""
        loc = caller_loc()
        w = 0.0
        if window is not None:
            w = _duration_us(window, "count", loc) if _is_duration(window) else None
            if w is None:
                if not _is_duration(window):
                    report(Diagnostic("W0301", f"`{self._decl.name}.count` window must be a duration, found "
                                               f"{window!r}", loc, "window", ['e.g. `eps.count("90D")`']))
                return _poison(loc)
        return self._read(COUNT, Ratio, loc, n=w)

    @property
    def arrived(self) -> Expr:
        """True on the rows where at least one event became visible (a ``Bool`` on the bar clock)."""
        return self._read(ARRIVED, Bool, caller_loc())

    @property
    def new_count(self) -> Expr:
        """How many events became visible on this row (a ``Ratio``)."""
        return self._read(NEWCOUNT, Ratio, caller_loc())

    def new_sum(self, x) -> Expr:
        """The sum of ``x`` (a value on this event clock) over the events that became visible on this row, in
        event order with compensation, skipping NaN; NaN if none (or only NaNs)."""
        loc = caller_loc()
        x = self._own(x, "new_sum", loc)
        if x is None:
            return _poison(loc)
        if x.ty.is_bool or x.ty.is_category or x.ty.is_time:
            report(Diagnostic("W0302", f"`{self._clock.label}.new_sum` needs a numeric value, found "
                                       f"{x.ty.name}", loc, x.ty.name,
                              ["count events with `new_count`, or sum `where(cond, 1.0, 0.0)`"]))
            return _poison(loc)
        x = _as_float(x, loc)
        return self._read(NEWSUM, x.ty, loc, x)

    def _own(self, x, fname, loc) -> Expr | None:
        """``x`` if it is a value on this event clock, else None after W0224."""
        x = _need_series(x, f"{self._clock.label}.{fname}", loc)
        if x is None:
            return None
        if not x.clocks or x.clocks - {self._clock}:
            other = sorted(getattr(c, "label", "the base bars") if c != "bar" else "the base bars"
                           for c in x.clocks - {self._clock}) or ["no events (a constant)"]
            report(Diagnostic("W0224", f"`{self._clock.label}.{fname}` reads a value that isn't on "
                                       f"`{self._clock.label}`'s clock ({', '.join(other)})", loc,
                              "the value when?",
                              [f"`{fname}` steps once per event of `{self._clock.label}`: give it a value built from "
                               f"its fields, e.g. `{self._clock.label}.{fname}({self._clock.label}.<field>)`",
                               "a price at the event's time is out of scope: read event values on the bar clock "
                               "instead"]))
            return None
        return x

    # -- per-period accessors (D6, §3.5) ---------------------------------------------------------------
    def _no_period(self, fname, loc) -> Expr:
        d = self._decl
        if d.period:  # restated
            msg = (f"`{self._clock.label}.{fname}` needs a point-in-time table, but `{d.name}` is "
                   "`vintage=\"restated\"`")
            hints = ["a restated table has no first print to recover: its values are the final ones, stamped "
                     "with the first print's time", "read the fields as they are (they are `Restated`)"]
        else:
            msg = f"`{self._clock.label}.{fname}` needs a `period` column, but `{d.name}` has none"
            hints = [f"declare it: `Events(..., period=True, vintage=\"pit\")` with a `period` column (the end "
                     "of the period each event describes)"]
        report(Diagnostic("W0225", msg, loc, "no periods", hints))
        return _poison(loc)

    def _per(self, fname, x, n, which, loc) -> Expr:
        d = self._decl
        if not d.period or d.restated:
            return self._no_period(fname, loc)
        x = self._own(x, fname, loc)
        if x is None:
            return _poison(loc)
        e = Expr("evper", (x, self._period(loc)), (float(n), float(which)), x.ty, loc)
        return e

    def first(self, x) -> Expr:
        """The newest period's first print of ``x`` (a value on this event clock)."""
        return self._per("first", x, 0, 0, caller_loc())

    def latest(self, x) -> Expr:
        """The newest period's latest revision of ``x``, as known now."""
        return self._per("latest", x, 0, 1, caller_loc())

    def period_ago(self, x, n, revisions="first") -> Expr:
        """``x`` for the period ``n`` before the newest (``n=0`` is the newest), as first printed
        (``revisions="first"``) or as known now (``"latest"``). A revision of a period older than the last
        ``n + 1`` is ignored."""
        loc = caller_loc()
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 0 <= n <= 10_000:
            report(Diagnostic("W0301", f"`period_ago` needs a whole number of periods from 0, found {n!r}", loc,
                              "n", ["e.g. `eps.period_ago(eps.actual, 4)`: the same quarter a year ago"]))
            return _poison(loc)
        if revisions not in ("first", "latest"):
            report(Diagnostic("W0301", f"`revisions=` must be \"first\" or \"latest\", found {revisions!r}", loc,
                              "revisions=", ['"first": as first printed; "latest": as known now']))
            return _poison(loc)
        return self._per("period_ago", x, int(n), 0 if revisions == "first" else 1, loc)


def is_decl(ann) -> bool:
    return getattr(ann, "_is_event_decl", False)


# --- tables: validation and layout (D2, D8) ------------------------------------------------------------------
class EventTable:
    """One event input's table, validated, sorted by (``e``, sequence): ``e`` (E,) effective times, ``columns``
    the event program's inputs (each field, then ``e``, then ``period``) as lists of floats, ``known_at`` (E,)
    as given (µs), ``rows`` (E,) each event's row in the table given, ``instruments`` (E,) labels or None,
    ``revision`` (E,) (NaN without one) and ``reported`` (E,), the time the vendor gave: ``known_at``, or an event
    log's ``reported_known_at`` (phase 2). ``labels``: {field: its values, in the same order} for each ``Category``
    field that doesn't hold numbers only (``weir.categories``), or None."""

    __slots__ = ("e", "columns", "known_at", "rows", "instruments", "revision", "reported", "labels")

    def __init__(self, e, columns, known_at, rows, instruments, revision, reported):
        self.e, self.columns, self.known_at, self.rows, self.instruments = e, columns, known_at, rows, instruments
        self.revision, self.reported = revision, reported
        self.labels = None

    def __len__(self):
        return len(self.e)

    def subset(self, sel) -> "EventTable":
        sel = np.asarray(sel, dtype=np.intp)
        cols = [[c[i] for i in sel] for c in self.columns]
        return EventTable(self.e[sel], cols, self.known_at[sel], self.rows[sel],
                          None if self.instruments is None else self.instruments[sel], self.revision[sel],
                          self.reported[sel])

    def values(self, i) -> list:
        """Event ``i`` as a live push takes it: its fields, then ``period``, ``revision``, ``reported`` and the
        clock when pushed (NaN: history is never late)."""
        n = len(self.columns) - 2
        return [c[i] for c in self.columns[:n]] + [self.columns[n + 1][i], float(self.revision[i]),
                                                   float(self.reported[i]), np.nan]


def _warn(message, stacklevel=6) -> None:
    warnings.warn(message, WeirWarning, stacklevel=stacklevel)


def _table_columns(table, name):
    """``{column: values}`` and the index (pandas) of an event table given as a frame or a dict."""
    from . import frames
    kind = frames.frame_kind(table)
    if kind is not None:
        return frames.frame_columns(table, kind), None
    if hasattr(table, "columns") and hasattr(table, "index"):
        return {c: table[c] for c in table.columns}, table.index
    if isinstance(table, dict):
        return dict(table), None
    raise TypeError(f"event input `{name}` takes a table: a pandas or Polars DataFrame, a pyarrow Table, or a dict "
                    f"of columns with `known_at`; got `{type(table).__name__}`")


def _is_date_column(values) -> bool:
    """Whether a column holds dates: any ``datetime.date`` counts, whichever row it is on."""
    arr = np.asarray(values)
    if arr.dtype.kind == "M":
        return np.datetime_data(arr.dtype)[0] in ("D", "W", "M", "Y")
    if arr.dtype == object and len(arr):
        return any(_is_date_object(v) for v in arr)
    return False


def _is_date_object(v) -> bool:
    return isinstance(v, _dt.date) and not isinstance(v, _dt.datetime)


def _aware(values) -> bool:
    import pandas as pd
    return isinstance(getattr(values, "dtype", None), pd.DatetimeTZDtype)


def _index(values):
    """A tz-aware pandas Series as a DatetimeIndex (``clock.to_us`` converts an index's values)."""
    if _aware(values):
        import pandas as pd
        return pd.DatetimeIndex(values)
    return values


def _dates_end(values, tz, name) -> np.ndarray:
    """D2: each date read as the end of that local day in ``tz`` (the next local midnight), as µs."""
    import pandas as pd
    from . import calendars as cals
    from .clock import dates_to_us
    if _aware(values):
        raise ValueError(f"`known_at` of `{name}` has `dates=\"end\"` but holds time-zone-aware datetimes: "
                         "`dates=` reads dates; give the times themselves without `dates=`")
    arr = np.asarray(values)
    if arr.dtype == object:
        bad = [i for i, v in enumerate(arr) if v is None or (isinstance(v, float) and v != v) or v is pd.NaT]
        if bad:
            raise ValueError(f"`known_at` of `{name}` is missing at row {bad[0]}")
        # text keeps its time of day too, to be refused below as a datetime's is
        arr = np.array([np.datetime64(v.strip() if isinstance(v, str) else v) for v in arr])
    if arr.dtype.kind != "M":
        raise ValueError(f"`known_at` of `{name}` has `dates=\"end\"`, so it must hold dates, not "
                         f"{arr.dtype} values")
    if np.isnat(arr).any():
        raise ValueError(f"`known_at` of `{name}` is missing (NaT) at row {int(np.argmax(np.isnat(arr)))}")
    days = arr.astype("datetime64[D]")
    off = np.flatnonzero(days.astype(arr.dtype) != arr)
    if len(off):
        raise ValueError(f"`known_at` of `{name}` has `dates=\"end\"`, but row {int(off[0])} has a time of day "
                         f"({arr[off[0]]}): `dates=` reads dates; give times without `dates=`")
    cals.zone(tz)
    return dates_to_us(days, tz, at="end")


def _source_zone(col):
    """The time zone of a Polars or Arrow timestamp column, read before ``frames.time_values`` turns it into naive
    UTC; None for anything else."""
    from . import frames
    # frames' private helpers on purpose: they are internal to the package, and this is the same detection
    # `frames.time_values` uses, so the zone is read from exactly the columns it converts
    lib = frames._lib(col) if frames._is_column(col) else None
    if lib == frames.POLARS:
        return getattr(col.dtype, "time_zone", None)
    if lib == frames.ARROW:
        return getattr(getattr(col, "type", None), "tz", None)
    return None


def _wall_clock_us(raw, us, zone):
    """Each time's local wall-clock time, as µs, for the midnight check (LUC-134): a pandas tz-aware column in its
    zone, a Polars or Arrow column in ``zone`` (its own, read from the source), each aware value of an object
    column in its own zone (zones may differ), and naive times as UTC."""
    import pandas as pd

    def wall(stamps):
        return stamps.tz_localize(None).to_numpy().astype("datetime64[us]").astype(np.int64).astype(float)
    if zone is not None:
        return wall(pd.DatetimeIndex(pd.to_datetime(np.asarray(us, dtype=np.int64), unit="us", utc=True))
                    .tz_convert(zone))
    if _aware(raw):
        return wall(pd.DatetimeIndex(pd.Series(raw).reset_index(drop=True)))
    arr = np.asarray(raw)
    if arr.dtype == object:
        out = np.empty(len(arr))
        for i, v in enumerate(arr):
            ts = pd.Timestamp(v)
            if ts.tz is not None:
                ts = ts.tz_localize(None)
            out[i] = float(ts.as_unit("us").value // 1000)   # `.value` is always nanoseconds
        return out
    return np.asarray(us, dtype=np.float64)


def _known_at(cols, index, decl, name, log=False):
    """``known_at`` as µs. An event log's (``log``) are times already resolved: ``dates=`` isn't applied again and
    midnights aren't refused."""
    from . import frames
    from .clock import to_us
    zone = None
    if "known_at" in cols:
        zone = _source_zone(cols["known_at"])
        raw = frames.time_values(cols["known_at"])
    elif index is not None and getattr(index, "name", None) == "known_at":
        raw = index
    else:
        raise KeyError(f"event input `{name}` needs a `known_at` column (or an index named `known_at`): the time "
                       f"each event became known; columns: {sorted(map(str, cols))}")
    if decl.dates is not None and not log:
        return _dates_end(raw, decl.tz, name)
    if _is_date_column(raw):
        raise ValueError(f"`known_at` of `{name}` holds dates, not times: a date is not a time (design 0023, D2). "
                         f"Say what a date means: `Events(..., dates=\"end\", tz=\"America/New_York\")` reads it "
                         "as the end of that local day; or build the times themselves (before the open, after the "
                         "close) in pandas")
    arr = np.asarray(raw)
    if arr.dtype.kind == "M" or _aware(raw) or arr.dtype == object:
        us = to_us(_index(raw), f"known_at` of `{name}")
        if len(us) >= 2 and not log and not decl.real_midnights:
            local = _wall_clock_us(raw, us, zone)
            if np.all(np.fmod(local, 86_400_000_000.0) == 0.0):
                raise ValueError(
                    f"`known_at` of `{name}`: every one of its {len(us)} times is at midnight, which usually means "
                    "dates read as 00:00, and a report published after that day's close would be visible all day "
                    "before it came out (design 0023, D2). If they are dates, declare what a date means: "
                    f"`Events(..., dates=\"end\", tz=\"America/New_York\")`. If they really were published at "
                    "midnight, say so: `Events(..., real_midnights=True)`")
        return us
    return to_us(frames.as_float64(raw, "known_at") if arr.dtype.kind in "biuf" else raw, f"known_at` of `{name}")


def _dates_as_days(values, label):
    """A column with ``datetime.date`` objects as ``datetime64`` (a date is its midnight, UTC, as ``datetime64[D]``
    is; a time beside them keeps its time of day); anything else unchanged. A missing date is NaT."""
    from .clock import to_us
    if not _is_date_column(values) or np.asarray(values).dtype.kind == "M":
        return values
    arr = np.asarray(values, dtype=object)
    import pandas as pd
    out = np.full(len(arr), np.datetime64("NaT", "us"))
    kind = np.array(["" if v is None or pd.isna(v) else "date" if _is_date_object(v) else
                     "text" if isinstance(v, str) else "time" for v in arr], dtype=object)
    for i in np.flatnonzero(kind == "date"):
        out[i] = np.datetime64(arr[i], "us")
    for k in ("text", "time"):  # each together: one conversion per value is slow
        at = np.flatnonzero(kind == k)
        if len(at):
            given = pd.DatetimeIndex(pd.to_datetime([v.strip() for v in arr[at]])) if k == "text" else arr[at]
            out[at] = to_us(given, label).astype(np.int64).astype("datetime64[us]")
    return out


def _category(values, label, order) -> np.ndarray:
    """A `Category` field's codes: whole numbers as given, or labels numbered in order of first appearance in
    event order, so an event's code never depends on a later event (a prefix of the events keeps its codes)."""
    from . import panel
    arr = panel.plain_numbers(np.asarray(values.to_numpy() if hasattr(values, "to_numpy") else values), label)
    if arr.dtype.kind in "biuf":
        return panel.category_codes(arr, label)
    import pandas as pd
    s = pd.Series(arr, dtype=object)
    codes, _ = pd.factorize(s.iloc[order].reset_index(drop=True), sort=False)
    out = np.empty(len(arr))
    out[order] = np.where(codes < 0, np.nan, codes.astype(np.float64))
    return out


def _field(values, ty, fname, name, order):
    from . import frames, ticks
    from .clock import to_us
    label = f"{fname}` of `{name}"
    if ty.is_category:
        return _category(frames.time_values(values), label, order)
    if ty.is_time:
        import pandas as pd
        raw = frames.time_values(values)
        arr = np.asarray(raw)
        if arr.dtype.kind == "M" or _aware(raw) or arr.dtype == object:
            s = pd.Series(raw).reset_index(drop=True)
            missing = s.isna().to_numpy()
            out = np.full(len(s), np.nan)
            if (~missing).any():
                out[~missing] = to_us(_index(s[~missing]), label)
            return out
        arr = frames.as_float64(raw, label)
        ok = ~np.isnan(arr)
        to_us(arr[ok], label)
        return arr
    arr = frames.as_float64(values, label)
    return ticks.tick_counts(arr, ty.tick, label) if ty.tick is not None else arr


def prepare(decl: EventDecl, table, *, single: bool) -> EventTable:
    """Validate ``table`` for ``decl`` and sort it by (``e``, sequence) (D8). ``single``: a one-instrument backtest
    (a per-instrument table may then carry at most one instrument)."""
    from . import frames
    from .clock import to_us
    name = decl.name
    frames.refuse_labels(name, None, {name: table})  # design 0030, D10
    cols, index = _table_columns(table, name)
    cols = frames.Columns(cols, f"the table of `{name}`")
    log = LOG_MARK in cols  # an event log (phase 2): `known_at` is the effective time less the delay
    known = np.asarray(_known_at(cols, index, decl, name, log), dtype=np.float64)
    E = len(known)
    if E and not log:  # events stamped in seconds are all in 1970: visible from the first row
        from . import checks
        raw = cols["known_at"] if "known_at" in cols else index
        ends = np.array([known.min(), known.max()])
        checks.warn(checks.safely(checks.units, f"known_at` of `{name}", raw, ends, True))
    reported = known
    if log:
        reported = np.asarray(_known_at({"known_at": cols[LOG_MARK]}, None, decl, name, log), dtype=np.float64)
        if len(reported) != E:
            raise ValueError(f"column `{LOG_MARK}` of `{name}` has {len(reported)} rows, but `known_at` has {E}")
    e = known + decl.delay
    big = np.flatnonzero(np.abs(e) >= MAX_US)
    if len(big):
        raise ValueError(f"`known_at` of `{name}` plus its delay is beyond 2^53 us at row {int(big[0])}")
    if "seq" in cols:
        seq = frames.as_float64(cols["seq"], "seq")
        if len(seq) != E or np.isnan(seq).any():
            raise ValueError(f"column `seq` of `{name}` must have a value on every row")
    else:
        seq = np.arange(E, dtype=np.float64)
    order = np.lexsort((np.arange(E), seq, e))  # (e, sequence), stably
    columns = []
    for fname, ty in decl.fields:
        if fname not in cols:
            raise KeyError(f"event input `{name}` needs a `{fname}` column (a declared field); columns: "
                           f"{sorted(map(str, cols))}")
        v = _field(cols[fname], ty, fname, name, order)
        if len(v) != E:
            raise ValueError(f"column `{fname}` of `{name}` has {len(v)} rows, but `known_at` has {E}")
        columns.append(np.asarray(v, dtype=np.float64))
    period = np.full(E, np.nan)
    if decl.period:
        if "period" not in cols:
            raise KeyError(f"event input `{name}` has `period=True` but no `period` column")
        raw = _dates_as_days(frames.time_values(cols["period"]), f"period` of `{name}")
        p = np.asarray(raw)
        if p.dtype.kind == "M" and np.isnat(p).any():
            raise ValueError(f"`period` of `{name}` is missing (NaT) at row {int(np.argmax(np.isnat(p)))}")
        period = to_us(_index(raw), f"period` of `{name}")
        if len(period) != E:
            raise ValueError(f"column `period` of `{name}` has {len(period)} rows, but `known_at` has {E}")
        early = np.flatnonzero(known < period)
        if len(early):
            _warn(f"W0918: {len(early)} event(s) of `{name}` were known before their period ended (`known_at` < "
                  f"`period`, first at row {int(early[0])}): usually a vendor error, or `period` and `known_at` "
                  "swapped")
    inst_all = None
    if "instrument" in cols:
        if decl.scope == "global":
            raise ValueError(f"event input `{name}` is `scope=\"global\"`, but its table has an `instrument` "
                             "column: a global table applies to every instrument")
        v = cols["instrument"]
        inst_all = np.asarray(v.to_numpy() if hasattr(v, "to_numpy") else list(v), dtype=object)
        if len(inst_all) != E:
            raise ValueError(f"column `instrument` of `{name}` has {len(inst_all)} rows, but `known_at` has {E}")
        if single and len(set(inst_all.tolist())) > 1:
            raise ValueError(f"event input `{name}` has events for {len(set(inst_all.tolist()))} instruments, "
                             "but this backtest has one: pass its events only, or run a panel")
    instruments = None if inst_all is None else inst_all[order]
    rev = np.full(E, np.nan)
    if decl.revision:
        if "revision" not in cols:
            raise KeyError(f"event input `{name}` has `revision=True` but no `revision` column")
        rev = frames.as_float64(cols["revision"], "revision")
        bad = np.flatnonzero(~np.isfinite(rev) | (rev != np.round(rev)))
        if len(bad):
            raise ValueError(f"`revision` of `{name}` must be whole numbers; row {int(bad[0])} is {rev[bad[0]]!r}")
        last: dict = {}
        # in the order published: an event log is in the order applied, where a late print may follow a later one
        for i in (np.lexsort((np.arange(E), seq, reported)) if log else order):
            key = (None if inst_all is None else inst_all[i], period[i])
            if key in last and rev[i] < last[key]:
                raise ValueError(f"`revision` of `{name}` goes down within a period at row {int(i)} ({rev[i]:g} "
                                 f"after {last[key]:g}), in `known_at` order"
                                 f"{' (`reported_known_at` order, for an event log)' if log else ''}")
            last[key] = rev[i]
    e_sorted = e[order]
    columns = [c[order].tolist() for c in columns] + [e_sorted.tolist(), period[order].tolist()]
    out = EventTable(e_sorted, columns, known[order], order.astype(np.int64), instruments, rev[order],
                     reported[order])
    from . import categories
    raw = {j: categories._raw(cols[fname]) for j, (fname, ty) in enumerate(decl.fields) if ty.is_category}
    out.labels = {j: arr[order] for j, arr in raw.items() if categories._kind(arr) in ("labels", "mixed")}
    return out


# --- rows' ends (D3, §3.2) -----------------------------------------------------------------------------------
def session_ends(table, us, name, labels=None) -> np.ndarray:
    """The close of the session containing each row, from the calendar's ``"1D"`` table; a row outside every
    session (or outside the table's range) is an error."""
    us = np.asarray(us, dtype=np.float64)
    if not len(us):
        return us.copy()
    table.check(us, name, labels)
    starts, ends, _ = table.arrays(float(us.min()), float(us.max()))
    j = np.searchsorted(ends, us, side="right")
    jj = np.minimum(j, len(ends) - 1)
    inside = (j < len(ends)) & (starts[jj] <= us)
    if not inside.all():
        r = int(np.argmin(inside))
        from .calendars import _iso
        raise ValueError(f"timestamp `{name}`: row {r if labels is None else int(labels[r])} ({_iso(us[r])}) is "
                         f"outside every session of {table.calendar.name!r}: with `bar=\"session\"` a row ends at the "
                         "close of the session containing it, so rows must start inside their session (stamp daily "
                         "bars at the session's open: `weir.calendars.restamp_daily`)")
    out = ends[jj]
    same = np.flatnonzero(np.diff(out) == 0.0) if len(out) > 1 else []
    if len(same):
        r = int(same[0]) + 1
        raise ValueError(f"timestamp `{name}`: rows {r - 1 if labels is None else int(labels[r - 1])} and "
                         f"{r if labels is None else int(labels[r])} are in the same session of "
                         f"{table.calendar.name!r}, but `bar=\"session\"` declares one row per session: a shorter "
                         "bar would make events visible early")
    return out


def horizons(decl: EventDecl, us, name, labels=None) -> np.ndarray:
    """``end(t)`` for each row of one lane (``us`` in time order), after the spacing check (§3.1)."""
    us = np.asarray(us, dtype=np.float64)
    if decl.session:
        return session_ends(decl.table, us, name, labels)
    if len(us) > 1:
        gaps = np.diff(us)
        bad = np.flatnonzero(gaps < decl.bar)
        if len(bad):
            r = int(bad[0]) + 1
            raise ValueError(f"timestamp `{name}`: row {r if labels is None else int(labels[r])} comes "
                             f"{gaps[bad[0]]:.0f} us after the previous one, closer than the event input "
                             f"`{decl.name}`'s bar ({decl.bar:.0f} us): `bar=` declares the rows' length, and a "
                             "longer one would make events visible early (design 0023, §3.1)")
    return us + decl.bar


# --- where each event became visible (§4: `res.events`, built in phase 4) ------------------------------------
def _times(us) -> "object":
    import pandas as pd
    us = np.asarray(us, dtype=np.float64)
    out = np.full(len(us), np.datetime64("NaT"), dtype="datetime64[us]")
    ok = ~np.isnan(us)
    out[ok] = us[ok].astype(np.int64).astype("datetime64[us]")
    return pd.DatetimeIndex(out).tz_localize("UTC")


def _rows_of(decl, table, t, name) -> tuple:
    """For each event of ``table`` (one lane's, in event order), the position of the first of the lane's rows ``t``
    whose end reaches it (``end(t) >= e``, D3) and of the first whose start does (``t >= e``, ``at_open``); ``len(t)``
    where none does. Also the rows' ends."""
    t = np.asarray(t, dtype=np.float64)
    ends = horizons(decl, t, name)
    return np.searchsorted(ends, table.e, side="left"), np.searchsorted(t, table.e, side="left"), ends


def visibility(decl, table, t, *, lanes=None, lane=None, labels=None):
    """``res.events[name]``: one row per event, in event order (``e``, then sequence), saying on which row it
    became visible. ``t``: the rows' start times (µs). One instrument passes its table and its rows' times. A
    panel passes ``lane`` (each row's lane, the rows in time order within each lane) and ``labels`` (each lane's
    instrument), and either ``lanes`` (a per-instrument input: one table per lane) or ``table`` (a global input,
    which every lane reads): each lane's rows are its own, so on a panel there is one row per event and instrument.

    Columns: ``row`` (the event's row in the table passed), ``instrument`` (on a panel), ``known_at`` (as given, a
    date already read with ``dates="end"``), ``effective_at`` (``known_at + delay``), ``visible_on`` (the start of
    the first row whose end reaches ``effective_at``: its values see the event, and an order decided there fills at
    the next open), ``row_end`` (that row's end) and ``at_open_on`` (the first row that starts at or after
    ``effective_at``: what ``at_open`` reads, and ``exit_on_close`` may). NaT where no row does: the event came
    after the last row. A single instrument's frame also has ``bar``, the position of ``visible_on`` in the data
    (-1 for none)."""
    import pandas as pd
    from .panel import labels_array
    name = f"t` of event input `{decl.name}"
    t = np.asarray(t, dtype=np.float64)
    panel = lane is not None
    if not panel:
        parts = [(table, t, None, 0)]
    else:
        lane = np.asarray(lane)
        parts = [(table if lanes is None else lanes[j], t[lane == j], labels[j], j) for j in range(len(labels))]

    def pick(values, idx):
        v = np.append(np.asarray(values, dtype=np.float64), np.nan)
        return v[np.minimum(idx, len(values))]

    cols = {k: [] for k in ("row", "instrument", "lane", "known_at", "e", "on", "end", "open", "bar")}
    for tb, tj, inst, j in parts:
        if not len(tb) or not len(tj):
            continue
        r, o, ends = _rows_of(decl, tb, tj, name)
        cols["row"].append(tb.rows)
        cols["instrument"].append(labels_array([inst] * len(tb)))
        cols["lane"].append(np.full(len(tb), j, dtype=np.int64))
        cols["known_at"].append(tb.known_at)
        cols["e"].append(tb.e)
        cols["on"].append(pick(tj, r))
        cols["end"].append(pick(ends, r))
        cols["open"].append(pick(tj, o))
        cols["bar"].append(np.where(r < len(tj), r, -1))
    cat = {k: np.concatenate(v) if v else np.array([], dtype=np.int64 if k in ("row", "lane", "bar") else float)
           for k, v in cols.items()}
    if not panel and not len(cat["row"]):  # one instrument with no rows: its events, never visible
        cat.update(row=table.rows, known_at=table.known_at, e=table.e, on=np.full(len(table), np.nan),
                   end=np.full(len(table), np.nan), open=np.full(len(table), np.nan),
                   bar=np.full(len(table), -1, dtype=np.int64))
    order = np.lexsort((cat["lane"], cat["row"], cat["e"])) if panel else np.arange(len(cat["e"]))
    frame = {"row": cat["row"].astype(np.int64)[order]}
    if panel:
        frame["instrument"] = cat["instrument"][order]
    frame.update({"known_at": _times(cat["known_at"][order]), "effective_at": _times(cat["e"][order]),
                  "visible_on": _times(cat["on"][order]), "row_end": _times(cat["end"][order]),
                  "at_open_on": _times(cat["open"][order])})
    if not panel:
        frame["bar"] = cat["bar"].astype(np.int64)[order]
    return pd.DataFrame(frame)


def check_bars(decls, timeframe_bars, loc_of) -> None:
    """W0222: every event input and every timeframe must give the same `bar` (§3.1)."""
    seen = []
    for d in decls:
        seen.append((d.bar_label() if d.session else d.bar, f"`{d.name}`", d.loc))
    for bar, loc in timeframe_bars:
        seen.append((bar, "a timeframe", loc))
    if len({b for b, _, _ in seen}) > 1:
        a, b = seen[0], next(s for s in seen if s[0] != seen[0][0])

        def show(x):
            if isinstance(x, str):
                return x
            from .timeframes import period_label
            return period_label(x)
        report(Diagnostic("W0222", f"{a[1]} declares `bar=` {show(a[0])} but {b[1]} declares {show(b[0])}",
                          b[2] or a[2], "two bar lengths",
                          ["`bar=` is the length of the signal's rows, so every event input and timeframe must "
                           "give the same one"]))


__all__ = ["Events", "EventInput"]
