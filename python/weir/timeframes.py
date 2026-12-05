"""Higher timeframes inside a signal (design 0018, phase 1).

``day = timeframe("1D", bar="15min")`` declares a timeframe: buckets of the
base rows, here UTC days. ``day.last(close)`` is the last *completed* day's
close, held on every base row until the next day completes; ``day.so_far``
has the same accessors for the developing bar, explicitly named. A stateful
op whose inputs tick on ``day`` steps once per completed day, so
``rolling_mean(day.last(close), 20)`` is a 20-day SMA.

A row's timestamp is its bar's start, and a bucket ``[start, end)`` closes on
the first row whose end reaches it: ``t + bar >= end`` (D4). Phase 1 covers
the default calendar, ``"24/7"`` in UTC: fixed periods that divide a day, UTC
days (00:00 to 00:00) and weeks (Monday 00:00 UTC), all computed with
``fmod`` in the engine, with no calendar data. Exchange calendars, time zones
and months come with phase 2; the Rust engine with phase 3.
"""

from __future__ import annotations

import re

from .diagnostics import Diagnostic, caller_loc
from .expr import (_BAR_SET, BAR, Expr, _as_float, _duration_us, _is_duration, _need_series, _poison,
                   _time_input, report)
from .units import Bool, Ratio, Time

DAY_US = 86_400_000_000.0
WEEK_US = 7 * DAY_US
WEEK_ORIGIN_US = 4 * DAY_US  # 1970-01-05, a Monday: UTC weeks start on Monday 00:00
# The `kind` parameter of a `tf` node (design 0018, §5.2).
KINDS = ("first", "last", "max", "min", "sum", "count", "closed", "fresh", "start", "end", "date")
VALUE_KINDS = ("first", "last", "max", "min", "sum", "count")
COMPLETED, SO_FAR = 0.0, 1.0  # the `mode` parameter


def period_label(period: float, origin: float = 0.0) -> str:
    """``"1D"``, ``"1W"``, ``"4h"``, ``"15min"``: how `explain()` names a clock."""
    if period == WEEK_US and origin == WEEK_ORIGIN_US:
        return "1W"
    if period == DAY_US:
        return "1D"
    for unit, us in (("h", 3_600_000_000.0), ("min", 60_000_000.0), ("s", 1_000_000.0), ("ms", 1_000.0)):
        if period % us == 0.0:
            return f"{int(period // us)}{unit}"
    return f"{int(period)}us"


class Clock:
    """A timeframe's clock: its buckets (period and origin in µs), the base bar
    length and the timestamp input it reads. Two timeframes with equal
    arguments are the same clock (§3.1)."""

    __slots__ = ("label", "period", "origin", "bar", "t", "key")

    def __init__(self, label, period, origin, bar, t: Expr):
        self.label, self.period, self.origin, self.bar, self.t = label, period, origin, bar, t
        self.key = (period, origin, bar, int(t.params[0]))

    def __eq__(self, other):
        return isinstance(other, Clock) and other.key == self.key

    def __hash__(self):
        return hash(self.key)

    def __repr__(self):
        return f"<clock {self.label}>"

    def node(self, kind: str, x: Expr | None = None, mode: float = COMPLETED, ty=None, loc=None) -> Expr:
        """A `tf` node: args (x, t); params (kind, mode, period, origin, bar, table)."""
        if ty is None:
            ty = {"closed": Bool, "fresh": Bool, "start": Time, "end": Time, "date": Ratio}[kind]
        e = Expr("tf", (self.t if x is None else x, self.t),
                 (float(KINDS.index(kind)), mode, self.period, self.origin, self.bar, -1.0), ty, loc)
        if mode == COMPLETED and kind not in ("closed", "fresh"):
            e.clocks = frozenset((self,))
        else:
            e.clocks = _BAR_SET
        e.dev = mode == SO_FAR
        return e


class _Accessors:
    """``first`` ... ``ohlc``, completed or so far."""

    _mode = COMPLETED

    def __init__(self, clock: Clock | None):
        self._clock = clock

    def _agg(self, kind, x, loc):
        if self._clock is None:
            return _poison(loc)
        where = f"{'so_far.' if self._mode == SO_FAR else ''}{kind}"
        x = _need_series(x, where, loc)
        if x is None:
            return _poison(loc)
        if x.clocks - _BAR_SET:
            report(Diagnostic("W0211", f"`{where}` aggregates base bars, but its input ticks on "
                                       f"{', '.join(sorted(c.label for c in x.clocks - _BAR_SET))}", loc,
                              "a higher-timeframe value", [
                                  "a timeframe aggregates the base rows: `week.last(close)`, not "
                                  "`week.last(day.last(close))`"]))
            return _poison(loc)
        if x.ty.is_bool and kind in ("max", "min", "sum"):
            report(Diagnostic("W0302", f"`{where}` needs a numeric series, found a condition (bool)", loc, "bool",
                              ["use `where(cond, 1.0, 0.0)` to count how often a condition held"]))
            return _poison(loc)
        if kind == "sum":
            x = _as_float(x, loc)
        ty = Ratio if kind == "count" else x.ty
        return self._clock.node(kind, x, self._mode, ty, loc)

    def first(self, x) -> Expr:
        """The first non-NaN value of the bucket."""
        return self._agg("first", x, caller_loc())

    def last(self, x) -> Expr:
        """The last non-NaN value of the bucket (``day.last(close)``: the day's close)."""
        return self._agg("last", x, caller_loc())

    def max(self, x) -> Expr:
        return self._agg("max", x, caller_loc())

    def min(self, x) -> Expr:
        return self._agg("min", x, caller_loc())

    def sum(self, x) -> Expr:
        """The sum of the bucket's non-NaN values (NaN if it has none)."""
        return self._agg("sum", x, caller_loc())

    def count(self, x) -> Expr:
        """How many of the bucket's values are not NaN (a ratio)."""
        return self._agg("count", x, caller_loc())

    def ohlc(self, open, high, low, close) -> dict:
        """``{"open": first(open), "high": max(high), "low": min(low), "close": last(close)}``."""
        loc = caller_loc()
        return {"open": self._agg("first", open, loc), "high": self._agg("max", high, loc),
                "low": self._agg("min", low, loc), "close": self._agg("last", close, loc)}


class SoFar(_Accessors):
    """``day.so_far``: the developing bar, including the current row. Causal, on
    the base clock, NaN in a partial first bucket (design 0018, D6)."""

    _mode = SO_FAR

    def __repr__(self):
        return f"<so_far[{self._clock.label if self._clock else '?'}]>"


class Timeframe(_Accessors):
    """A higher timeframe declared inside a signal; see :func:`timeframe`."""

    _is_timeframe = True  # what `on=` accepts

    def __init__(self, clock: Clock | None):
        super().__init__(clock)
        self.so_far = SoFar(clock)

    def _field(self, kind):
        loc = caller_loc()
        return _poison(loc) if self._clock is None else self._clock.node(kind, loc=loc)

    @property
    def closed(self) -> Expr:
        """True on the rows where a bucket completed (a `Bool` on the base clock)."""
        return self._field("closed")

    @property
    def start(self) -> Expr:
        """The last completed bucket's start (a `Time`, on this timeframe's clock)."""
        return self._field("start")

    @property
    def end(self) -> Expr:
        """The last completed bucket's end (a `Time`, on this timeframe's clock)."""
        return self._field("end")

    @property
    def date(self) -> Expr:
        """The last completed bucket's date: days since 1970-01-01 of its start, in UTC."""
        return self._field("date")

    @property
    def fresh(self):
        raise NotImplementedError("`fresh` comes with panels, in phase 4 of design 0018")

    def __repr__(self):
        return f"<timeframe {self._clock.label if self._clock else '?'}>"


_DAYS = re.compile(r"^\s*(\d+)\s*([DdWw])\s*$")


def _w0212(message, loc, label, hints) -> None:
    report(Diagnostic("W0212", message, loc, label, hints))


def timeframe(spec, *, bar=None, calendar="24/7", tz="UTC", hours="regular", t=None) -> Timeframe:
    """Declare a higher timeframe (design 0018): buckets of the base rows.

    * ``spec``: a duration that divides a day (``"1min"`` to ``"12h"``),
      ``"1D"`` (UTC days, 00:00 to 00:00) or ``"1W"`` (weeks from Monday 00:00
      UTC).
    * ``bar``: the base bar length (``"15min"``, ``minutes(15)``), a
      declaration about the data. A bucket closes on the first row whose end
      reaches the bucket's end, ``t + bar >= end``, so its value is known at
      that row's close. A backtest checks that no two rows are closer than
      ``bar``; live checks each update.
    * ``calendar`` / ``tz`` / ``hours``: ``"24/7"`` in UTC in this release.
    * ``t``: the signal's ``Time`` input, optional when it has exactly one.

    Accessors: ``first``, ``last``, ``max``, ``min``, ``sum``, ``count``,
    ``ohlc`` (the last *completed* bucket's value, held until the next one
    completes), the same on ``so_far`` (the developing bucket), and
    ``closed``, ``start``, ``end``, ``date``."""
    loc = caller_loc()
    ok = True
    if not (isinstance(calendar, str) and calendar == "24/7"):
        _w0212(f"calendar {calendar!r} is not supported yet", loc, "calendar=",
               ['only the default `calendar="24/7"` (UTC) is built; exchange calendars, "FX" and `Calendar` '
                "objects come with phase 2 of design 0018"])
        ok = False
    if not (isinstance(tz, str) and tz == "UTC"):
        _w0212(f"tz={tz!r}: timeframes are in UTC in this release", loc, "tz=",
               ["local days and weeks (and their DST) come with calendars, in phase 2 of design 0018",
                "for now, buckets are UTC: days close at 00:00 UTC"])
        ok = False
    if not (isinstance(hours, str) and hours == "regular"):
        _w0212(f"hours={hours!r} needs a calendar with extended hours", loc, "hours=",
               ['"24/7" has no out-of-hours rows; leave `hours` out'])
        ok = False
    if bar is None:
        _w0212("`timeframe` needs `bar=`, the base bar length", loc, "no bar=",
               ['e.g. `timeframe("1D", bar="15min")`: a bucket closes on the bar whose end reaches it, which needs '
                "the bar's length; it can't be inferred without reading ahead"])
        return Timeframe(None)
    if not _is_duration(bar):
        _w0212(f"`bar=` must be a duration, found {bar!r}", loc, "bar=", ['e.g. `bar="15min"` or `bar=minutes(15)`'])
        return Timeframe(None)
    bar_us = _duration_us(bar, "timeframe", loc, "bar length")
    period, origin, label = None, 0.0, None
    m = _DAYS.match(spec) if isinstance(spec, str) else None
    if isinstance(spec, str) and spec.strip() in ("month", "1M", "M"):
        _w0212(f"{spec!r}: months come with calendars", loc, "spec", ["phase 2 of design 0018 builds month buckets"])
    elif m and m.group(2) in "Ww":
        if int(m.group(1)) == 1:
            period, origin, label = WEEK_US, WEEK_ORIGIN_US, "1W"
        else:
            _w0212(f"{spec!r}: multi-week periods are not supported", loc, "spec", ['use `"1W"`'])
    elif m:
        if int(m.group(1)) == 1:
            period, label = DAY_US, "1D"
        else:
            _w0212(f"{spec!r}: multi-day periods are not supported", loc, "spec",
                   ['they need an origin that pandas, exchanges and charting tools choose differently; '
                    'use `"1D"` or `"1W"`'])
    elif _is_duration(spec):
        period = _duration_us(spec, "timeframe", loc, "period")
        if period is not None:
            if period > DAY_US or DAY_US % period != 0.0:
                _w0212(f"timeframe {spec!r} doesn't divide a day evenly", loc, "spec",
                       ['use a duration that divides 24 hours ("1min" to "12h"), "1D" or "1W"'])
                period = None
            elif period == DAY_US:
                label = "1D"
            else:
                label = period_label(period)
    else:
        _w0212(f"timeframe spec must be a duration, \"1D\" or \"1W\", found {spec!r}", loc, "spec",
               ['e.g. `timeframe("1D", bar="15min")` or `timeframe("4h", bar="1h")`'])
    if period is None or bar_us is None:
        return Timeframe(None)
    if not bar_us < period:
        _w0212(f"timeframe {label} must be longer than `bar=` ({period_label(bar_us)})", loc, "bar=",
               ["a higher timeframe aggregates several base bars"])
        ok = False
    elif period % bar_us != 0.0:
        _w0212(f"timeframe {label} is not a whole number of {period_label(bar_us)} bars", loc, "bar=",
               ['on "24/7", a bucket must hold a whole number of base bars, e.g. `timeframe("1h", bar="15min")`'])
        ok = False
    ts = _time_input(t, "timeframe", loc)
    if ts is None or not ok:
        return Timeframe(None)
    return Timeframe(Clock(label, period, origin, bar_us, ts))


__all__ = ["timeframe", "Timeframe", "BAR"]
