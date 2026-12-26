"""Timestamps at the boundary (#3): conversion, validation and calendar fields.

Inside the engines a timestamp is an integer number of microseconds since the
Unix epoch, held in an ``f64`` (exact up to 2^53 us, i.e. until 2255), so both
engines subtract and compare timestamps exactly. Time zones never reach the
engines: calendar fields (``hour(t, tz)``, ``weekday(t, tz)``, ...) are computed
here, by one function for both schedules, and fed in as extra input columns.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import datetime as _dt
import math
import re

import numpy as np

MAX_US = 2.0 ** 53
# What whole numbers that aren't microseconds are usually mistaken for: (from, below, the unit, how pandas reads it,
# the first of 1990 and one day in it). As microseconds, all but nanoseconds would be in 1970.
_DATES = ((1.9e7, 2.2e7, "dates such as 20240101", "%Y%m%d"),
          (1.9e11, 2.2e11, "dates such as 202401010930", "%Y%m%d%H%M"),
          (1.9e13, 2.2e13, "dates such as 20240101093000", "%Y%m%d%H%M%S"))
_UNITS = ((0.0, 1e10, "seconds since 1970", 'unit="s"', 631_152_000.0, 86_400.0),
          (1e10, 4.2e12, "milliseconds since 1970", 'unit="ms"', 631_152_000_000.0, 86_400_000.0),  # up to 2103
          (1e17, math.inf, "nanoseconds since 1970", 'unit="ns"', 0.0, 0.0))


def unit_of(*times) -> tuple | None:
    """What whole-number ``times`` (of a column: its first and last) look like, as ``(the unit, the call that
    converts it)``, or None when they can be microseconds since 1970. Dates must read as dates at both ends.
    Seconds and milliseconds only when they give a date from 1990 on, and of a column only when its first isn't within
    a day of 0: microseconds counted from 0 pass through every size."""
    top = max(map(abs, times))
    for low, high, what, how in _DATES:
        if low <= top < high and _reads(top, how):
            # as text: pandas 3 warns that it will read whole numbers with a format as times since 1970
            call = f'pd.to_datetime(pd.Series(...).astype(str), format="{how}")'
            return (what, call) if all(_reads(x, how) for x in times) else None
    counted = len(times) > 1
    return next(((what, f"pd.to_datetime(..., {how})") for low, high, what, how, since, day in _UNITS
                 if low <= top < high and top >= since and not (counted and 0 <= times[0] < day)), None)


def _reads(x: float, how: str) -> bool:
    """Whether the digits of ``x`` are a date written as ``how``."""
    try:
        _dt.datetime.strptime(str(int(x)), how)
    except ValueError:
        return False
    return True


def check_timezone(tz) -> str | None:
    """An error message if ``tz`` is not a known IANA time zone, else None."""
    if not isinstance(tz, str):
        return f"the time zone must be a string, got `{type(tz).__name__}`"
    try:
        from zoneinfo import ZoneInfo
        ZoneInfo(tz)
    except Exception:
        return f"unknown time zone {tz!r}"
    return None


def to_us(values, name="t") -> np.ndarray:
    """Timestamps (datetime64, pandas datetimes, tz-aware or naive UTC, or
    integer microseconds) as float microseconds since the epoch."""
    import pandas as pd

    from .frames import one_column, time_values
    values = time_values(one_column(values, name))
    if isinstance(values, (pd.DatetimeIndex, pd.Series)) and isinstance(getattr(values, "dtype", None),
                                                                        pd.DatetimeTZDtype):
        # a Series' own tz_convert converts its index; its values convert through `.dt` (LUC-130)
        if isinstance(values, pd.Series):
            values = values.dt.tz_convert("UTC").dt.tz_localize(None)
        else:
            values = values.tz_convert("UTC").tz_localize(None)
    arr = one_column(np.asarray(values), name)
    if arr.dtype.kind == "M":
        if np.isnat(arr).any():
            raise ValueError(f"timestamp input `{name}` has missing values (NaT) at row {int(np.argmax(np.isnat(arr)))}")
        return arr.astype("datetime64[us]").astype(np.int64).astype(np.float64)
    if arr.dtype == object:  # datetime / Timestamp objects
        return np.array([scalar_us(v, name) for v in arr.ravel()], dtype=np.float64)
    arr = arr.astype(np.float64)
    bad = ~np.isfinite(arr) | (arr != np.floor(arr)) | (np.abs(arr) > MAX_US)
    if bad.any():
        i = int(np.argmax(bad))
        unit = unit_of(arr[i]) if math.isfinite(arr[i]) else None
        call = "" if unit is None else unit[1].replace(".astype(str)", '.astype("int64").astype(str)')
        hint = "" if unit is None else (
            f". They look like {unit[0]}: convert them with `{call}`")
        raise ValueError(f"timestamp input `{name}` must be whole microseconds since the epoch; "
                         f"row {i} is {arr[i]!r}{hint}")
    return arr


def scalar_us(v, name="t") -> float:
    """One timestamp (datetime, pd.Timestamp, np.datetime64 or integer us) as float us."""
    if isinstance(v, (float, int, np.floating, np.integer)) and not isinstance(v, np.timedelta64):
        # ``to_us``'s check on one value: finite, whole and within ±MAX_US; anything else takes it for its error
        x = float(v)
        if math.isfinite(x) and x == math.floor(x) and abs(x) <= MAX_US:
            return x
    import pandas as pd

    if isinstance(v, (_dt.datetime, np.datetime64, pd.Timestamp)):
        ts = pd.Timestamp(v)
        if ts is pd.NaT:
            raise ValueError(f"timestamp `{name}` is missing (NaT)")
        if ts.tzinfo is not None:
            ts = ts.tz_convert("UTC").tz_localize(None)
        try:
            return float(ts.value // 1000)  # ns -> us, flooring like datetime64[us]
        except OverflowError:  # a time past the nanosecond range (the year 2262): in us, as a column's
            return float(ts.asm8.astype("datetime64[us]").astype(np.int64))
    return float(to_us(np.array([v], dtype=np.float64), name)[0])


def time_index(index):
    """A pandas index of times of any type as a ``DatetimeIndex``: Arrow timestamps and dates, ``datetime`` and ``date``
    objects, and periods, which count from their start. Any other index, numbers and text among them, comes back as
    it is, and so does a ``DatetimeIndex``. Every table of bars goes through it once, where it comes in: what reads
    the times afterwards (the order of the rows, the clock, ``stats()``) knows a ``DatetimeIndex`` alone."""
    import sys
    pd = sys.modules.get("pandas")
    if pd is None or not isinstance(index, pd.Index) or isinstance(index, (pd.DatetimeIndex, pd.MultiIndex)):
        return index
    if isinstance(index, pd.PeriodIndex):
        return _started(index)
    if isinstance(index.dtype, getattr(pd, "ArrowDtype", ())) and index.dtype.kind == "M":
        from .frames import time_values
        zone = getattr(index.dtype.pyarrow_dtype, "tz", None)
        out = pd.DatetimeIndex(time_values(index.array.__arrow_array__()), name=index.name)  # in UTC, fast
        return out if zone is None else out.tz_localize("UTC").tz_convert(zone)
    if index.dtype != object:
        return index
    first = next((v for v in index if v is not None and v is not pd.NaT and v is not pd.NA), None)
    if not isinstance(first, (_dt.date, np.datetime64, pd.Period)):  # a datetime and a Timestamp are dates too
        return index
    values = np.asarray(index, dtype=object)
    if any(v is pd.NA for v in values):
        values = np.array([pd.NaT if v is pd.NA else v for v in values], dtype=object)
    try:
        if isinstance(first, pd.Period):
            return _started(pd.PeriodIndex(values, name=index.name))
        if not all(v is None or v is pd.NaT or isinstance(v, (_dt.date, np.datetime64)) for v in values):
            return index  # numbers or text among them
        zones = {getattr(v, "tzinfo", None) is not None for v in values if v is not None and v is not pd.NaT}
        if len(zones) > 1:
            return index  # some with a time zone and some without
        try:
            out = pd.to_datetime(pd.Index(values, dtype=object))
        except ValueError:  # offsets that change within the data, as a clock change makes them
            out = None
        if not isinstance(out, pd.DatetimeIndex):
            out = pd.to_datetime(pd.Index(values, dtype=object), utc=True)
        return pd.DatetimeIndex(out, name=index.name)
    except (ValueError, TypeError, OverflowError):  # out of pandas' range, say: as before
        return index


def _started(periods):
    """Each period's start."""
    return periods.to_timestamp(how="start").rename(periods.name)


def as_index(values, name="t"):
    """Times in any form a user may give them, as a pandas ``DatetimeIndex``: numbers are microseconds since 1970
    (UTC), as everywhere in Weir, where pandas alone takes them for nanoseconds. Text is read by pandas, and datetimes
    keep their time zone."""
    import pandas as pd

    values = time_index(values)
    if isinstance(values, pd.DatetimeIndex):
        return values
    given = values if isinstance(values, (pd.Series, pd.Index)) else pd.Index(values)
    kind = getattr(given.dtype, "kind", "O")
    if kind in "iuf" or (kind == "O" and any(isinstance(v, (int, float, np.number)) for v in given)):
        return pd.DatetimeIndex(pd.to_datetime(to_us(given, name).astype(np.int64), unit="us"))
    return pd.DatetimeIndex(pd.to_datetime(given))


def times_us(values, name="t") -> np.ndarray:
    """``as_index`` as float microseconds since the epoch; naive times are UTC."""
    return np.asarray(to_us(as_index(values, name), name), dtype=np.float64)


def dates_to_us(dates, tz: str, at: str = "end") -> np.ndarray:
    """Dates (``datetime64[D]``) as instants, float µs: with ``at="end"``, the end of each local day in ``tz``,
    i.e. the next local midnight (design 0023, D2). A midnight that doesn't exist (a DST change at midnight) is
    the first instant after the gap. The single implementation behind both schedules."""
    from . import calendars as cals

    if at != "end":
        raise ValueError(f"at={at!r}: only \"end\" is defined")
    days = np.asarray(dates).astype("datetime64[D]")
    z = cals.zone(tz)
    uniq, inv = np.unique(days, return_inverse=True)
    one = _dt.timedelta(days=1)
    ends = np.array([float(cals.instant(d.astype(_dt.date) + one, _dt.timedelta(0), z)) for d in uniq],
                    dtype=np.float64)
    return ends[inv.reshape(-1)] if len(days) else np.zeros(0)


def time_error(name: str, row: int | None, last: float, got: float) -> ValueError:
    """A timestamp that went backwards: ``got`` came after ``last``. ``row`` is the
    row of history, where row 0 is compared with the previous tick, or None for
    one live tick. The engines reject such ticks (both report them this way)."""
    if not row:
        return ValueError(f"timestamp `{name}` went backwards: {got:.0f} us is before the previous tick "
                          f"({last:.0f} us)")
    return ValueError(f"timestamp input `{name}` goes backwards at row {row} "
                      f"({got:.0f} us after {last:.0f} us); sort the data by time")


def time_nan_error(name: str, row: int | None) -> ValueError:
    return ValueError(f"timestamp `{name}` is missing (NaN)" + ("" if row is None else f" at row {row}"))


def check_order(us: np.ndarray, name="t", after: float | None = None) -> None:
    """Timestamps must never go backwards (equal values are fine)."""
    if after is not None and len(us) and us[0] < after:
        raise time_error(name, 0, after, us[0])
    if len(us) > 1:
        back = np.flatnonzero(np.diff(us) < 0)
        if len(back):
            i = int(back[0]) + 1
            raise time_error(name, i, us[i - 1], us[i])


def later(tz: str, us: float) -> str:
    """The name of the "zone" whose wall clock at ``t`` is ``tz``'s at ``t + us``: the local time a bar of ``us`` ends
    at, a clock change inside the bar included. To the engines, and in a saved file, it is a zone like any other:
    ``tz``'s offsets, each ``us`` more and in force ``us`` earlier."""
    return f"{tz}+{int(us)}us"


def zone_and_shift(name: str) -> tuple:
    """``(tz, us)`` of a name :func:`later` made; ``(name, 0)`` for a plain zone (no IANA name ends like that)."""
    m = _LATER.fullmatch(name)
    return (m.group(1), int(m.group(2))) if m else (name, 0)


_LATER = re.compile(r"(.+)\+(\d+)us")


def calendar_field(field: str, tz: str, us: np.ndarray) -> np.ndarray:
    """A calendar field of float-microsecond timestamps in time zone ``tz``.
    The single implementation behind both backtests and live updates."""
    import pandas as pd

    from zoneinfo import ZoneInfo

    if field in ("session_end", "to_session_end"):
        from .calendars import session_ends, session_table
        end = session_ends(session_table(tz), us)
        return end if field == "session_end" else end - np.asarray(us, dtype=np.float64)

    # always zoneinfo's rules (older pandas would pick pytz for a string), so every install agrees
    tz, shift = zone_and_shift(tz)
    local = pd.to_datetime(np.asarray(us, dtype=np.float64).astype(np.int64) + shift, unit="us", utc=True).tz_convert(
        ZoneInfo(tz))
    if field == "year":
        out = local.year
    elif field == "month":
        out = local.month
    elif field == "day_of_month":
        out = local.day
    elif field == "weekday":
        out = local.dayofweek
    elif field == "hour":
        out = local.hour
    elif field == "minute":
        out = local.minute
    elif field == "minute_of_day":
        out = local.hour * 60 + local.minute
    elif field == "time_of_day":  # microseconds since local midnight, on the wall clock
        h, m, sec, us_ = (np.asarray(x, dtype=np.int64) for x in (local.hour, local.minute, local.second,
                                                                   local.microsecond))
        out = ((h * 3600 + m * 60 + sec) * 1_000_000 + us_)
    elif field == "local_date":
        out = local.tz_localize(None).values.astype("datetime64[D]").astype(np.int64)
    else:
        raise ValueError(f"unknown calendar field {field!r}")
    return np.asarray(out, dtype=np.float64)
