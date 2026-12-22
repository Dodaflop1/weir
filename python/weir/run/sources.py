"""Where a run's bars come from (design 0034, D5). Phase 1 has one source, a file or a frame, replayed."""

from __future__ import annotations

import datetime as _dt
import math
import os
from dataclasses import dataclass

import numpy as np

from .. import clock
from .errors import DataError

TIME_COLUMNS = ("t", "time", "timestamp", "datetime", "date")
MISSING = ["", "nan", "NaN", "NA", "N/A", "null", "NULL", "None"]
DAY_US = 86_400_000_000
DEFAULTS = {"_delist": 0.0}  # an input a row may leave out: no delisting


@dataclass(slots=True)
class Bar:
    """One closed bar. ``t_us`` is its start, ``ends_us`` its end (its start, when the run doesn't know how long a bar
    is) and ``arrived_us`` when it was known, in µs since the epoch; ``values`` the program's inputs by name (a
    ``Time`` input only when the source gives it a column of its own)."""
    instrument: str
    t_us: int
    values: dict
    arrived_us: int
    ends_us: int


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
    the epoch. Numbers are read exactly (pandas' own default can be off in the last digit).

    A bar arrives when it ends, its start plus the run's ``bar=``, unless a column ``arrived`` says when it really
    came: then late bars are late in the replay too. Without ``arrived`` the rows may be in any order, and two rows of
    one instrument at one time are refused.

    ``tz`` is the time zone of times that name none, and the one whose days daily bars are. A daily bar ends a calendar
    day after it starts, which is 23 or 25 hours when the clocks change; a frame's own zone says so too. Daily bars with
    an ``arrived`` column whose zone can't be told (offsets such as ``-05:00``, or UTC times that aren't midnight) are
    refused without ``tz``: when such a bar ended would be a guess."""

    name = "csv"

    def __init__(self, data, *, time: str | None = None, tz: str | None = None):
        import pandas as pd
        problem = None if tz is None else clock.check_timezone(tz)
        if problem:
            raise ValueError(problem)
        self.tz = tz
        self.path = None
        if isinstance(data, (str, os.PathLike)):
            self.path = os.fspath(data)
            data = self._read(self.path, pd)
        elif not isinstance(data, pd.DataFrame):
            raise TypeError(f"CsvBars takes a path or a pandas DataFrame, not {type(data).__name__}")
        self._cols = {str(c): data[c] for c in data.columns}
        idx = data.index
        if isinstance(idx, pd.MultiIndex):
            if idx.nlevels != 2:
                raise DataError("a frame of several instruments is indexed by (timestamp, instrument)")
            if time is not None or "instrument" in self._cols:
                raise DataError("the frame's index gives the times and the instruments: leave `time=` and an "
                                "`instrument` column out")
            times, what = idx.get_level_values(0), "the timestamp level of the index"
            labels = idx.get_level_values(1)
            self.time = None
        else:
            self.time = time if time is not None else next((c for c in TIME_COLUMNS if c in self._cols), None)
            if self.time is None and isinstance(idx, pd.DatetimeIndex):
                times, what = idx, "the index"
            elif self.time in self._cols:
                times, what = self._cols[self.time], self.time
            else:
                raise DataError(f"the bars have no time column: name one of {', '.join(TIME_COLUMNS)}, or pass "
                                f"`time=`; the columns are {list(self._cols)}")
            labels = self._cols.get("instrument")
        self.zone = tz if tz is not None else self._zone_of(times)
        self.t = self._times(times, what)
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
        try:
            head = pd.read_csv(path, nrows=0)
            other = {c: MISSING for c in head.columns if c != "instrument"}
            return pd.read_csv(path, float_precision="round_trip", keep_default_na=False, na_values=other,
                               dtype={"instrument": str} if "instrument" in head.columns else None)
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

    def _times(self, values, what) -> np.ndarray:
        """Times as whole µs (int64)."""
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
                from zoneinfo import ZoneInfo
                v = v.dt.tz_localize(ZoneInfo(self.tz))
            return clock.to_us(v, what).astype(np.int64)
        except DataError:
            raise
        except Exception as e:  # noqa: BLE001 - pandas' ambiguous and missing local times have classes of their own
            raise DataError(f"the bars' times can't be read: {str(e) or type(e).__name__}") from None

    @staticmethod
    def _check_unit(v, what) -> None:
        """Whole numbers are µs: refuse the units they are usually mistaken for, all of which would be 1970."""
        x = np.abs(np.asarray(v, dtype=np.float64))
        top = np.nanmax(x) if len(x) and not np.isnan(x).all() else math.inf
        for low, high, unit in ((1.9e7, 2.2e7, "a date such as 20240101"), (1e8, 1e11, "seconds since 1970"),
                                (1e11, 1e14, "milliseconds since 1970"), (1e17, math.inf, "nanoseconds since 1970")):
            if low <= top < high:
                raise DataError(f"the times of `{what}` look like {unit}; whole numbers are microseconds since 1970. "
                                "Write them as dates and times, or convert them")
        if top < 1e14:
            raise DataError(f"the times of `{what}` are whole numbers, which are microseconds since 1970, and all of "
                            "them are before 1973: write them as dates and times")

    def _ends(self, bar_us: int) -> np.ndarray:
        """When each bar ends. ``self.unsure`` is set for daily bars of a zone that can't be told."""
        self.unsure = False
        if bar_us < DAY_US or bar_us % DAY_US:
            return self.t + bar_us
        if self.tz is None and (self.zone is None or (self.zone == "UTC" and (self.t % DAY_US).any())):
            if self.arrived is not None:
                raise DataError("the bars are daily and say when they arrived, but not in which time zone their days "
                                "are, so when each one ended can't be told (a day has 23 or 25 hours when the clocks "
                                "change): pass `tz=` (`--tz`), such as America/New_York, or UTC")
            self.unsure = True
            return self.t + bar_us
        if self.zone == "UTC":
            return self.t + bar_us
        from .. import calendars
        zone, days = calendars.zone(self.zone), _dt.timedelta(days=bar_us // DAY_US)
        starts, inverse = np.unique(self.t, return_inverse=True)
        ends = np.empty(len(starts), dtype=np.int64)
        for i, us in enumerate(starts.tolist()):
            local = calendars.local(us, zone)
            tod = _dt.timedelta(hours=local.hour, minutes=local.minute, seconds=local.second,
                                microseconds=local.microsecond)
            ends[i] = calendars.instant(local.date() + days, tod, zone)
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

    def subscribe(self, inputs, instruments=None, bar_us: int = 0, name: str | None = None) -> None:
        """Lay out the replay: the ``inputs`` (``[(name, type)]``) of ``instruments`` (None: all), each bar arriving
        ``bar_us`` after its start unless the data says when. ``name`` is the instrument of bars that name none."""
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

    def poll(self, timeout: float = 0.0) -> list:
        """The next bar to arrive, as a list of one; empty when the data has no more."""
        i = next(self._rows, None)
        if i is None:
            return []
        values = {c: float(v[i]) for c, v in zip(self._names, self._columns)}
        return [Bar(self._labels[i], int(self.t[i]), values, int(self._arrived[i]), int(self._end[i]))]
