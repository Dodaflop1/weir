"""Where a run's bars come from (design 0034, D5). Phase 1 has one source, a file or a frame, replayed."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from .. import clock
from .errors import DataError

TIME_COLUMNS = ("t", "time", "timestamp", "datetime", "date")
MISSING = ["", "nan", "NaN", "NA", "N/A", "null", "NULL", "None"]
DEFAULTS = {"_delist": 0.0}  # an input a row may leave out: no delisting


@dataclass(slots=True)
class Bar:
    """One closed bar. ``t_us`` is its start and ``arrived_us`` when it was known, in µs since the epoch; ``values``
    the program's inputs by name (a ``Time`` input only when the source gives it a column of its own)."""
    instrument: str
    t_us: int
    values: dict
    arrived_us: int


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
    one instrument at one time are refused."""

    name = "csv"

    def __init__(self, data, *, time: str | None = None):
        import pandas as pd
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
        self.t = self._times(times, what)
        self.instrument = None
        if labels is not None:
            self.instrument = np.asarray(labels, dtype=object)
            bad = next((i for i, x in enumerate(self.instrument) if not isinstance(x, str) or not x), None)
            if bad is not None:
                raise DataError(f"row {bad}: an instrument must be a name (text), not {self.instrument[bad]!r}")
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
    def _times(values, what) -> np.ndarray:
        """Times as whole µs (int64)."""
        import pandas as pd
        v = pd.Series(np.asarray(values)) if not isinstance(values, (pd.Series, pd.Index)) else values
        try:
            if not (pd.api.types.is_numeric_dtype(v.dtype) or pd.api.types.is_datetime64_any_dtype(v.dtype)):
                v = pd.to_datetime(v, utc=True, format="ISO8601")
            return clock.to_us(v, what).astype(np.int64)
        except (ValueError, TypeError) as e:
            raise DataError(f"the bars' times can't be read: {e}") from None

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
        arrived = self.t + bar_us if self.arrived is None else self.arrived
        if self.arrived is None:
            seen = set()
            for i in keep.tolist():
                key = (labels[i], int(self.t[i]))
                if key in seen:
                    raise DataError(f"row {i} repeats the bar of {labels[i]!r} at {iso(self.t[i])}")
                seen.add(key)
        order = keep[np.lexsort((keep, self.t[keep], arrived[keep]))]
        self._names, self._columns = list(columns), [columns[c] for c in columns]
        self._labels, self._arrived = labels, arrived
        self._rows = iter(order.tolist())

    def poll(self, timeout: float = 0.0) -> list:
        """The next bar to arrive, as a list of one; empty when the data has no more."""
        i = next(self._rows, None)
        if i is None:
            return []
        values = {c: float(v[i]) for c, v in zip(self._names, self._columns)}
        return [Bar(self._labels[i], int(self.t[i]), values, int(self._arrived[i]))]
