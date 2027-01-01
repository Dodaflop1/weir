"""Where a run's bars come from (design 0034, D5). Phase 1 has one source, a file or a frame, replayed.

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import math
import os
from dataclasses import dataclass

import numpy as np

from .. import checks, clock, index_order
from .errors import DataError

TIME_COLUMNS = ("t", "time", "timestamp", "datetime", "date")
MISSING = ["", "nan", "NaN", "NA", "N/A", "null", "NULL", "None"]
DAY_US = 86_400_000_000
HOUR_US = 3_600_000_000
DEFAULTS = {"_delist": 0.0}  # an input a row may leave out: no delisting


@dataclass(slots=True)
class Bar:
    """One closed bar. ``t_us`` is its start, ``ends_us`` its end (its start, when the run doesn't know how long a bar
    is) and ``arrived_us`` when it was known, in µs since the epoch; ``values`` the program's inputs by name (a
    ``Time`` input only when the source gives it a column of its own). A connector leaves the last two out: the runner
    says them."""
    instrument: str
    t_us: int
    values: dict
    arrived_us: int | None = None
    ends_us: int | None = None


def exactly(pd) -> dict:
    """What makes ``read_csv`` read every number to its last digit: pandas does so by itself from 3.1, which deprecates
    the argument."""
    return {} if tuple(map(int, pd.__version__.split(".")[:2])) >= (3, 1) else {"float_precision": "round_trip"}


def check_name(name: str) -> str:
    """An instrument's name, on one line of a file."""
    if any(ord(c) < 32 or ord(c) in (127, 0x85, 0x2028, 0x2029) for c in name):
        raise DataError(f"the instrument's name {name!r} has a line break or a control character in it")
    return name


def iso(us) -> str:
    """µs since the epoch as UTC, ISO 8601 with microseconds."""
    return str(np.datetime64(int(us), "us")) + "Z"


class CsvBars:
    """Bars from a CSV file or a pandas DataFrame, replayed in the order they arrived.

    One row per bar: its start (a column ``t``, ``time``, ``timestamp``, ``datetime`` or ``date``, or the one named by
    ``time=``; or a frame's DatetimeIndex), a column per input of the strategy, and ``instrument`` when there are
    several (or a frame indexed by (timestamp, instrument)). Times without a zone are UTC; whole numbers are µs since
    the epoch. Numbers are read exactly (before pandas 3.1, its own default can be off in the last digit).

    A bar arrives when it ends, its start plus the run's ``bar=``, unless a column ``arrived`` says when it really
    came: then late bars are late in the replay too. Without ``arrived`` the rows may be in any order, and two rows of
    one instrument at one time are refused.

    ``tz`` is the time zone of times that name none, and the one whose days daily bars are. A daily bar ends when the
    next local day starts, 23 or 25 hours later when the clocks change (or at the same time of day, for bars that don't
    start at midnight). A frame's own zone is used when every bar starts a day in it. Daily bars with an ``arrived``
    column whose zone can't be told for certain are refused without ``tz``: when such a bar ended would be a guess.

    A bar whose end is still to come on the computer's clock isn't used, and neither is a file's last line without a
    line ending, which may be half written: ``Runner.left_out`` says so. The replay stops where that line's bar belongs,
    so that it isn't late when the next start has the whole line.

    The attributes ``arrived``, ``ended``, ``grid``, ``instrument``, ``live``, ``name``, ``path``, ``t``,
    ``time``, ``time_given``, ``torn``, ``unfinished``, ``unsure``, ``waits`` and ``zone``, and ``columns()``,
    ``given()``, ``poll()`` and ``subscribe()``, are private."""

    name, live = "csv", False  # not live: the bars say when they arrived
    ended = True
    grid = None  # the runner's calendar (``expected.Grid``), which says when each bar ends

    def __init__(self, data, *, time: str | None = None, tz: str | None = None):
        import pandas as pd
        problem = None if tz is None else clock.check_timezone(tz)
        if problem:
            raise ValueError(problem)
        self.tz, self.time_given = tz, time
        self.path, self.torn, self.waits = None, "", None
        if isinstance(data, (str, os.PathLike)):
            self.path = os.fspath(data)
            data, self.torn = self._read(self.path, pd)
        elif not isinstance(data, pd.DataFrame):
            raise TypeError(f"CsvBars takes a path or a pandas DataFrame, not {type(data).__name__}")
        self._cols = {str(c): data[c] for c in data.columns}
        idx = clock.time_index(data.index)
        if isinstance(idx, pd.MultiIndex):
            if idx.nlevels != 2:
                raise DataError("a frame of several instruments is indexed by (timestamp, instrument)")
            if time is not None or "instrument" in self._cols:
                raise DataError("the frame's index gives the times and the instruments: leave `time=` and an "
                                "`instrument` column out")
            try:
                order = index_order.refuse(idx, "the frame")
            except ValueError as e:
                raise DataError(str(e)) from None
            if order is not None:
                checks.warn(checks.wrong_way_round(order, "the frame", "data"))
            times, what = clock.time_index(idx.get_level_values(0)), "the timestamp level of the index"
            labels = idx.get_level_values(1)
            self.time = None
        else:
            self.time = time if time is not None else next((c for c in TIME_COLUMNS if c in self._cols), None)
            if self.time is None and isinstance(idx, pd.DatetimeIndex):
                times, what = idx, "the index"
            elif self.time in self._cols:
                times, what = self._cols[self.time], self.time
            else:
                raise DataError(f"the bars have no time column: name one of {', '.join(TIME_COLUMNS)}, or say "
                                "which one it is, with `time=\"NAME\"` in Python, or for `weir run` with a line "
                                "`time = \"NAME\"` under `[bars]` in the file you give with `--config`; the columns "
                                f"are {list(self._cols)}")
            labels = self._cols.get("instrument")
        self.zone = tz if tz is not None else self._zone_of(times)
        self._midnight = None  # why the first bar at a local midnight that comes twice, or never, can't be placed
        self.t = self._times(times, what, bars=True)
        self.instrument = None
        if labels is not None:
            self.instrument = np.asarray(labels, dtype=object)
            bad = next((i for i, x in enumerate(self.instrument) if not isinstance(x, str) or not x), None)
            if bad is not None:
                raise DataError(f"row {bad}: an instrument must be a name (text), not {self.instrument[bad]!r}")
            for x in set(self.instrument):
                check_name(x)
        self.arrived = self._times(self._cols["arrived"], "arrived") if "arrived" in self._cols else None
        self._rows = None

    @staticmethod
    def _read(path, pd):
        """The file as a frame, and its last line if that was left out for having no line ending."""
        try:
            torn = ""
            what = path  # a compressed file, which pandas opens: one cut short can't be read at all
            if not path.lower().endswith((".gz", ".bz2", ".zip", ".xz", ".zst", ".tar")):
                with open(path, "rb") as f:
                    data = f.read()
                end = max(data.rfind(b"\n"), data.rfind(b"\r")) + 1
                if 0 < end < len(data):  # it may be half a line, whose last number isn't whole
                    torn, data = data[end:].decode("utf-8", "replace").strip(), data[:end]
                what = io.BytesIO(data)
            head = pd.read_csv(what, nrows=0)
            if what is not path:
                what.seek(0)
            other = {c: MISSING for c in head.columns if c != "instrument"}
            return pd.read_csv(what, **exactly(pd), keep_default_na=False, na_values=other,
                               dtype={"instrument": str} if "instrument" in head.columns else None), torn
        except FileNotFoundError:
            raise
        except (ValueError, OSError) as e:  # pandas' parser errors are ValueErrors
            raise DataError(f"{path} can't be read as CSV: {e}") from None

    @staticmethod
    def _offsets(v):
        """Which times, as text, name their offset."""
        return v.astype(str).str.extract(r"\d:\d\d.*?(Z|[+-]\d\d(?::?\d\d)?)$", expand=False)

    def _zone_of(self, values) -> str | None:
        """The time zone the data itself gives: a frame's, UTC for times that name none, None when it can't be told
        (an offset is not a zone)."""
        import pandas as pd
        dtype = values.dtype
        if isinstance(dtype, pd.DatetimeTZDtype):
            name = str(dtype.tz)
            return name if clock.check_timezone(name) is None else None
        if pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_datetime64_any_dtype(dtype):
            return "UTC"
        named = set(self._offsets(pd.Series(np.asarray(values, dtype=object))).dropna())
        return "UTC" if named <= {"Z", "+00:00", "+0000", "+00", "-00:00"} else None

    def _times(self, values, what, bars=False) -> np.ndarray:
        """Times as whole µs (int64). ``bars``: the bars' starts, whose midnights ``_ends`` checks."""
        import pandas as pd
        v = values if isinstance(values, pd.Series) else pd.Series(np.asarray(values)
                                                                  if not isinstance(values, pd.Index) else values)
        v = v.reset_index(drop=True)
        try:
            if pd.api.types.is_numeric_dtype(v.dtype):
                self._check_unit(v, what)
            elif not pd.api.types.is_datetime64_any_dtype(v.dtype):
                naive = self.tz is not None and self._offsets(v).isna()
                if self.tz is not None and naive.any() and not naive.all():
                    raise ValueError(f"some times of `{what}` name an offset and some don't")
                local = self.tz is not None and naive.all()
                v = pd.to_datetime(v, utc=not local, format="ISO8601")
            if self.tz is not None and v.dtype.kind == "M" and not isinstance(v.dtype, pd.DatetimeTZDtype):
                if (v == v.dt.normalize()).all():  # dates: each is the first instant of its day in the zone
                    if bars:
                        self._midnight = self._clock_change(v)
                    return self._day_starts(v.dt.date)
                problem = self._clock_change(v)
                if problem:
                    raise ValueError(problem)
                from zoneinfo import ZoneInfo
                v = v.dt.tz_localize(ZoneInfo(self.tz))
            return clock.to_us(v, what).astype(np.int64)
        except DataError:
            raise
        except Exception as e:  # noqa: BLE001 - pandas' ambiguous and missing local times have classes of their own
            raise DataError(f"the bars' times can't be read: {str(e) or type(e).__name__}") from None

    def _clock_change(self, v) -> str | None:
        """Why the first of the local times ``v`` that a clock change repeats or skips can't be placed, or None."""
        from zoneinfo import ZoneInfo

        import pandas as pd
        zone = ZoneInfo(self.tz)
        bad = v.notna() & v.dt.tz_localize(zone, ambiguous="NaT", nonexistent="NaT").isna()
        if not bad.any():
            return None
        t = v[bad].iloc[0]
        first = v[bad].iloc[:1].dt.tz_localize(zone, ambiguous=np.array([True]), nonexistent="NaT").iloc[0]
        if first == first:
            return (f"{t:%Y-%m-%d %H:%M} happens twice in {self.tz}, where the clocks go back, so it can't say which bar "
                    f"it is: write all the feed's times with their offset from UTC, such as {t:%Y-%m-%d %H:%M}"
                    f"{str(first)[-6:]}, or in UTC with a Z")
        begins = ""
        if t == t.normalize():
            day = pd.Timestamp(int(self._day_starts([t.date()])[0]), unit="us", tz="UTC").tz_convert(zone)
            begins = f"; that day begins at {day:%H:%M}"
        return (f"{t:%Y-%m-%d %H:%M} never happens in {self.tz}: the clocks skip it{begins}. Correct the bar's time, or "
                "write all the feed's times with their offset from UTC, or in UTC with a Z")

    def _day_starts(self, dates) -> np.ndarray:
        """The first instant of each date in ``tz``: midnight, the first one when the clocks repeat it, and the end of
        the gap when they skip it."""
        from .. import calendars
        zone = calendars.zone(self.tz)
        start = {d: calendars.instant(d, _dt.timedelta(0), zone) for d in set(dates)}
        return np.array([start[d] for d in dates], dtype=np.int64)

    @staticmethod
    def _check_unit(v, what) -> None:
        """Whole numbers are µs: refuse the units they are usually mistaken for, all of which would be 1970."""
        x = np.abs(np.asarray(v, dtype=np.float64))
        top = np.nanmax(x) if len(x) and not np.isnan(x).all() else math.inf
        # 4.2e12: milliseconds up to 2103. As microseconds that is within 49 days of 1970, the only times given up
        unit = next((u for low, high, u in ((1.9e7, 2.2e7, "a date such as 20240101"),
                                            (0.0, 1e10, "seconds since 1970"),
                                            (1e10, 4.2e12, "milliseconds since 1970"),
                                            (1e17, math.inf, "nanoseconds since 1970")) if low <= top < high), None)
        if 1.9e11 <= top < 2.2e11 and clock._reads(top, "%Y%m%d%H%M"):
            unit = "a date such as 202401010930"
        if unit is not None:
            raise DataError(f"the times of `{what}` look like {unit}; whole numbers are microseconds since 1970. Write "
                            "them as dates and times (2024-01-31 09:30), which also works for times near 1970")

    def _ends(self, bar_us: int) -> np.ndarray:
        """When each bar ends. ``self.unsure`` is set for daily bars of a zone that can't be told."""
        self.unsure = False
        if self._midnight is not None and 0 < bar_us < DAY_US:  # not dates after all
            raise DataError(f"the bars' times can't be read: {self._midnight}")
        if self.grid is not None:
            return self.grid.ends(self.t)
        if bar_us < DAY_US or bar_us % DAY_US or not len(self.t):
            return self.t + bar_us
        ends = self._calendar_ends(bar_us // DAY_US)
        if ends is not None:
            return ends
        if self.arrived is not None:
            raise DataError("the bars are daily and say when they arrived, but not for certain in which time zone "
                            "their days are, so when each one ended can't be told (a day has 23 or 25 hours when the "
                            "clocks change): pass `tz=` (`--tz`), such as America/New_York, or UTC")
        self.unsure = True
        return self.t + bar_us

    def _calendar_ends(self, days: int):
        """Each bar's end, ``days`` calendar days after its start in the days' zone; None when the zone is a guess.
        A zone the data merely shows its times in is believed only if every bar starts a day there, and a day shorter
        than 24 hours only if a later bar starts a day too: until then UTC's days look the same."""
        from .. import calendars
        if self.zone is None:
            return None
        zone, more = calendars.zone(self.zone), _dt.timedelta(days=days)
        starts, inverse = np.unique(self.t, return_inverse=True)
        local = [calendars.local(us, zone) for us in starts.tolist()]
        midnight = all(calendars.instant(x.date(), _dt.timedelta(0), zone) == us
                       for x, us in zip(local, starts.tolist()))
        if not midnight and self.tz is None:
            return None
        tod = _dt.timedelta(0)
        if not midnight:
            if len({x.time() for x in local}) > 1:
                raise DataError(f"the bars are daily, but in {self.tz} they don't start at the same time of day, so "
                                "their days are in another time zone: name that one with `tz=` (`--tz`)")
            x = local[0]
            tod = _dt.timedelta(hours=x.hour, minutes=x.minute, seconds=x.second, microseconds=x.microsecond)
        ends = np.array([calendars.instant(x.date() + more, tod, zone) for x in local], dtype=np.int64)
        short = ends - starts < days * DAY_US
        if self.tz is None and (short & (ends > starts[-1])).any():
            return None
        return ends[inverse.reshape(-1)]

    def __len__(self) -> int:
        return len(self.t)

    @property
    def instruments(self) -> list:
        """The instruments in the data, sorted; empty when it names none."""
        return [] if self.instrument is None else sorted(set(self.instrument))

    def given(self, inputs) -> list:
        """The program inputs a bar carries, in the program's order: all but a ``Time`` input that takes the bar's own
        start. Raises ``DataError`` for one the data doesn't have."""
        out = []
        for name, ty in inputs:
            if ty.is_time:
                if name in self._cols and name != self.time:
                    out.append(name)
            elif name in self._cols or name in DEFAULTS:
                out.append(name)
            elif name == "_split":
                raise DataError("the strategy's broker applies splits, so the bars need a `_split` column: the new "
                                "shares per old on a split's first bar, 1 elsewhere (`weir.actions.split_rows` "
                                "derives it)")
            elif name == "_cash":
                raise DataError("the strategy's broker pays cash dividends, so the bars need a `_cash` column: the "
                                "dividend per share on its ex-date's first bar, 0 elsewhere (`weir.actions.cash_rows` "
                                "derives it)")
            else:
                raise DataError(f"the bars have no column `{name}`, an input of the strategy; the columns are "
                                f"{list(self._cols)}")
        return out

    def columns(self, inputs) -> dict:
        """``{name: values}`` for ``inputs``, ``[(name, is a time)]``: a time in µs, all as floats."""
        n = len(self.t)
        columns = {}
        for c, is_time in inputs:
            if c not in self._cols:
                if c not in DEFAULTS:
                    raise DataError(f"the bars have no column `{c}`")
                columns[c] = np.full(n, DEFAULTS[c])
            elif is_time:
                columns[c] = self._times(self._cols[c], c).astype(np.float64)
            else:
                try:
                    columns[c] = np.asarray(self._cols[c], dtype=np.float64)
                except (ValueError, TypeError):
                    raise DataError(f"the column `{c}` holds something that isn't a number (a Category takes "
                                    "whole-number codes)") from None
        return columns

    def subscribe(self, inputs, instruments=None, bar_us: int = 0, name: str | None = None,
                  now: int | None = None, whole: bool = False) -> None:
        """Lay out the replay: the ``inputs`` (``[(name, type)]``) of ``instruments`` (None: all), each bar arriving
        ``bar_us`` after its start unless the data says when. ``name`` is the instrument of bars that name none.
        The bars that end after ``now`` are left out: they are still being made, or haven't begun. ``whole``: leave
        the step of a last line without its end out altogether, where the runner would otherwise keep it open."""
        n = len(self.t)
        types = dict(inputs)
        columns = self.columns([(c, types[c].is_time) for c in self.given(inputs)])
        labels = self.instrument if self.instrument is not None else np.full(n, name, dtype=object)
        keep = np.arange(n)
        if instruments is not None:
            wanted = set(instruments)
            keep = np.array([i for i in range(n) if labels[i] in wanted], dtype=np.int64)
        ends = self._ends(bar_us)
        arrived = ends if self.arrived is None else self.arrived
        self.unfinished = []  # (instrument, start) of the bars left out, in the order of their starts
        if now is not None:
            closed = np.maximum(ends + (HOUR_US if self.unsure else 0), self.t)  # that day may have 25 hours
            ahead = keep[closed[keep] > now]
            self.unfinished = [(labels[i], int(self.t[i])) for i in ahead[np.argsort(self.t[ahead], kind="stable")]]
            keep = keep[closed[keep] <= now]
        if self.torn:
            alone = self.instrument is None or (instruments is not None and len(set(instruments)) == 1)
            keep = self._before_torn(keep, alone, whole)
        if self.arrived is None:
            seen = set()
            for i in keep.tolist():
                key = (labels[i], int(self.t[i]))
                if key in seen:
                    raise DataError(f"row {i} repeats the bar of {labels[i]!r} at {iso(self.t[i])}")
                seen.add(key)
        order = keep[np.lexsort((keep, self.t[keep], arrived[keep]))]
        self._names, self._columns = list(columns), [columns[c] for c in columns]
        self._labels, self._arrived, self._end = labels, arrived, ends
        self._rows = iter(order.tolist())

    def _before_torn(self, keep, alone, whole) -> np.ndarray:
        """The rows that come before the file's last line, which has no end: a bar after it would close its step, and it
        would be late when the next start has it. ``waits`` becomes the first step that isn't taken without it, if any
        bar is there for one. A line whose time isn't whole either comes after the line before it, if the file is in
        the order of time; if it isn't, nothing says where, and no row is safe."""
        t, at = self.t[keep], self._torn_at(self.time)
        order, by = (self.t, at) if self.arrived is None else (self.arrived, self._torn_at("arrived"))
        told = by is not None
        if not told:
            by = order[-1] if len(order) and (np.diff(order) >= 0).all() else -math.inf
        if self.arrived is not None:
            after = self.arrived[keep] >= by
        else:  # the other instruments' bars of its own step may be taken, as long as that stays open
            after = t >= by if whole and (told or not alone) else t > by
        waits = [int(x) for x in t[after]] + [int(x) for x in t if not alone and x == at]
        if self.arrived is None and not alone:
            waits += [int(x) for x in t if x == by]
        self.waits = min(waits, default=None)
        if whole and self.waits is not None:
            after |= t >= self.waits
        return keep[~after]

    def _torn_at(self, column) -> int | None:
        """A time of the last line without an end, or None if the cell isn't whole: one is when another follows it."""
        import pandas as pd
        try:
            cells, i = next(csv.reader([self.torn])), list(self._cols).index(column)
            if len(cells) <= i + 1:
                return None
            v = pd.Series([cells[i].strip()])
            if pd.api.types.is_numeric_dtype(self._cols[column].dtype):
                v = pd.to_numeric(v)
            return int(self._times(v, column)[0])
        except (ValueError, csv.Error, DataError):  # not a time after all
            return None

    def poll(self, timeout: float = 0.0) -> list:
        """The next bar to arrive, as a list of one; empty when the data has no more."""
        i = next(self._rows, None)
        if i is None:
            return []
        values = {c: float(v[i]) for c, v in zip(self._names, self._columns)}
        return [Bar(self._labels[i], int(self.t[i]), values, int(self._arrived[i]), int(self._end[i]))]
