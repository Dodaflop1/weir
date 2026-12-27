"""Panel input: many instruments in one backtest (design 0004, phase 1: D1, D2).

A panel arrives as either

* a **long** pandas DataFrame indexed by a two-level ``MultiIndex`` of
  (timestamp, instrument), one column per input, or
* **wide** pandas DataFrames, one per input, indexed by timestamp with one
  column per instrument. A pandas Series indexed by instrument is a
  per-instrument constant, broadcast over time.

Both become the same long table (one row per (timestamp, instrument) pair)
and then a grid: one row per distinct timestamp, one *lane* per instrument.
The grid is kept sparse, as each long row's grid row and lane, and the
engines run on the long rows (LUC-57), so a backtest's memory grows with the
rows, not timestamps x instruments. Lanes are ordered by first timestamp, then
by name, the order live trading will use. The engine steps each lane only on
its present rows (D2), so a signal without ``cs_*`` ops gives each
instrument exactly what it gives on that instrument's own frame.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import decimal
import math
import numbers

import numpy as np

from . import clock, index_order
from . import frames as frames_

LONG, WIDE = "long", "wide"
_NUMBERS = (numbers.Real, decimal.Decimal, np.bool_)


def _pandas():
    import sys
    return sys.modules.get("pandas")


def kind(data, cols) -> str | None:
    """LONG, WIDE or None (single-instrument input). Never imports pandas."""
    pd = _pandas()
    if pd is None:
        return None
    if isinstance(data, pd.DataFrame):
        if isinstance(data.index, pd.MultiIndex):
            if data.index.nlevels != 2:
                raise ValueError(f"a long panel needs a MultiIndex of (timestamp, instrument); this one has "
                                 f"{data.index.nlevels} levels")
            return LONG
        if any(isinstance(v, pd.DataFrame) for v in cols.values()):
            raise TypeError("pass either one DataFrame per input (wide panel) or a single DataFrame, not both")
        return None
    values = list(cols.values()) + (list(data.values()) if isinstance(data, dict) else [])
    return WIDE if any(isinstance(v, pd.DataFrame) for v in values) else None


class Long:
    """One row per (timestamp, instrument) pair, in the order the result is returned.

    ``us`` (R,) float microseconds, the timestamp key; ``labels`` (R,) the
    timestamp labels as given (for error messages); ``instruments`` (R,) the
    instrument labels; ``src`` input name -> (R,) values; ``index`` the
    result's pandas index; ``level0`` the timestamp level / index values, for
    time inputs read from the index.

    ``codes``, if known, is ``(time codes (R,), the microseconds of each time
    code, instrument codes (R,), the label of each instrument code)``: a long
    frame's MultiIndex already holds them, so the grid is laid out from the
    codes and the per-row arrays above are only built when something asks for
    them (an error message, a time input read from the index)."""

    own = None    # the index as the data has it, where ``index`` is another: its times weren't a ``DatetimeIndex``
    order = None  # why its index may be the wrong way round (W0984): ``(index_order.Order, what, name)``

    def __init__(self, us, labels, instruments, src, index, level0, codes=None):
        self._us, self._labels, self._instruments, self._level0 = us, labels, instruments, level0
        self.src = src
        self.index = index
        self.codes = codes

    @property
    def own_index(self):
        """What a signal's output is indexed by, so that it lines up with the data."""
        return self.index if self.own is None else self.own

    @property
    def us(self) -> np.ndarray:
        if self._us is None:
            tc, level_us, _, _ = self.codes
            self._us = level_us[tc]
        return self._us

    @property
    def level0(self):
        if self._level0 is None:
            self._level0 = self.index.get_level_values(0)
        return self._level0

    @property
    def labels(self):
        if self._labels is None:
            self._labels = np.asarray(self.level0)
        return self._labels

    @property
    def instruments(self):
        if self._instruments is None:
            self._instruments = np.asarray(self.index.get_level_values(1), dtype=object)
        return self._instruments

    def __len__(self) -> int:
        return len(self.index)


def _time_us(values, what, data=None) -> np.ndarray:
    """``clock.to_us``. With ``data``, a wide input's name or ``""`` for a long panel, text that isn't a number is an
    error that names the index and says how to put it right."""
    try:
        return clock.to_us(values, what)
    except ValueError:
        text = next((v for v in values if isinstance(v, str) and not _number(v)), None)
        if text is None or data is None:
            raise
    fix = (f"{data}.index = pd.to_datetime({data}.index)" if data else
           "data.index = data.index.set_levels(pd.to_datetime(data.index.levels[0]), level=0)")
    raise ValueError(f"{what} holds text, such as {text!r}, not times. Turn it into times first: `{fix}`")


def _number(text) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def timed(idx):
    """A long panel's index with its times as a ``DatetimeIndex`` (``clock.time_index``); itself if they are one."""
    times = clock.time_index(idx.levels[0])
    return idx if times is idx.levels[0] else idx.set_levels(times, level=0, verify_integrity=False)


def long(data, cols: dict, ordered: bool = False) -> Long:
    """``from_long`` with the times of ``data`` and of the Series in ``cols`` as ``DatetimeIndex``."""
    pd = _pandas()
    index = timed(data.index)
    out = {}
    for name, v in cols.items():
        if isinstance(v, pd.Series) and v.index.nlevels == 2 and (theirs := timed(v.index)) is not v.index:
            v = v.set_axis(theirs)
        out[name] = v
    frame = data if index is data.index else data.set_axis(index)
    table = from_long(frame, out, ordered=True) if ordered else from_long(frame, out)
    table.own = None if index is data.index else data.index
    return table


def from_long(df, cols: dict, ordered: bool = False) -> Long:
    """``ordered``: the order of the index's levels has been checked."""
    pd = _pandas()
    idx = df.index
    order = None if ordered else index_order.refuse(idx)
    tc, ic = idx.codes[0], idx.codes[1]
    if len(ic) and ic.min() < 0:  # a missing instrument (only these are coded -1); the message needs the row
        insts = idx.get_level_values(1)
        if insts.hasnans:
            raise ValueError(f"the instrument level of the index has a missing value at row "
                             f"{int(np.argmax(np.asarray(insts.isna())))}")
    src = {c: df[c] for c in df.columns}
    for name, v in cols.items():
        if isinstance(v, pd.Series) and not v.index.equals(idx):
            if isinstance(v.index, pd.MultiIndex) and v.index.nlevels == 2:  # its rows would all be missing
                index_order.refuse(v.index, f"input `{name}`", name)
            v = v.reindex(idx)
        if len(v) != len(idx):
            raise ValueError(f"input `{name}` has {len(v)} rows, but the panel has {len(idx)}")
        src[name] = v
    what = "the timestamp level of the index"
    # Convert each distinct timestamp once (the level), not every row. Any
    # trouble (a missing timestamp, a bad value) goes the row-by-row way,
    # which reports the exact row.
    level_us = None
    if not len(tc) or tc.min() >= 0:
        try:
            level_us = _time_us(idx.levels[0], what)
        except ValueError:
            level_us = None
    if level_us is None:
        times = idx.get_level_values(0)
        us = _time_us(times, what, "")
        long = Long(us, None, None, src, idx, times)
    else:
        long = Long(None, None, None, src, idx, None,
                    codes=(tc, level_us, ic, np.asarray(idx.levels[1], dtype=object)))
    long.order = order and (order, "the panel", "data")
    return long


def _wide_times(given, g):
    """The cells of ``g`` (``given``, a wide input's frame, on the panel's rows and instruments) as ``datetime64[us]``
    in UTC, NaT where missing, when ``given`` holds datetimes; else None. Datetimes mustn't be read as plain numbers:
    those count in the column's own unit (seconds, ..., nanoseconds), and Weir's in microseconds (LUC-165)."""
    pd = _pandas()

    def dated(dtype):
        return isinstance(dtype, pd.DatetimeTZDtype) or getattr(dtype, "kind", "O") == "M"
    if not any(dated(d) for d in given.dtypes):
        return None
    out = np.full(g.shape, np.datetime64("NaT"), dtype="datetime64[us]")
    for j in range(g.shape[1]):
        s = g.iloc[:, j]
        if s.isna().all():
            continue  # an instrument the input doesn't have, or has no time for
        if not dated(s.dtype):
            raise TypeError("datetimes beside other values")  # read as objects, one by one
        if isinstance(s.dtype, pd.DatetimeTZDtype):
            s = s.dt.tz_convert("UTC").dt.tz_localize(None)
        out[:, j] = s.to_numpy().astype("datetime64[us]")
    return out


def from_wide(data, cols: dict, ordered: bool = False) -> Long:
    pd = _pandas()
    src = dict(data) if isinstance(data, dict) else {}
    src.update(cols)
    frames = {n: v for n, v in src.items() if isinstance(v, pd.DataFrame)}
    times = order = None
    insts: list = []
    seen = set()
    own = {}  # an index of times that isn't a ``DatetimeIndex``, and the same as one
    for name, f in frames.items():
        if isinstance(f.index, pd.MultiIndex):
            raise ValueError(f"wide input `{name}` must be indexed by timestamp alone, not a MultiIndex")
        if f.columns.has_duplicates:
            dup = f.columns[f.columns.duplicated()][0]
            raise ValueError(f"wide input `{name}` has instrument {dup!r} twice")
        found = None if ordered else index_order.refuse(f.index, f"wide input `{name}`", name, columns=f.columns)
        order = order or (found and (found, f"wide input `{name}`", name))
        as_times = clock.time_index(f.index)
        if as_times is not f.index:
            own[name] = (as_times, f.index)
            f = frames[name] = f.set_axis(as_times)
        us = _time_us(f.index, f"the index of `{name}`", name)
        back = np.flatnonzero(np.diff(us) < 0)
        if len(back):
            i = int(back[0]) + 1
            raise ValueError(f"the index of wide input `{name}` goes backwards at row {i} "
                             f"({f.index[i]} after {f.index[i - 1]}); sort it by time")
        dup = np.flatnonzero(np.diff(us) == 0)
        if len(dup):
            i = int(dup[0]) + 1
            raise ValueError(f"duplicate timestamp {f.index[i]} at row {i} of wide input `{name}`: each "
                             "(timestamp, instrument) pair may appear once")
        times = f.index if times is None else times.union(f.index)
        for c in f.columns:
            if c not in seen:
                seen.add(c)
                insts.append(c)
    times = times.sort_values()
    grids = {}
    present = np.zeros((len(times), len(insts)), dtype=bool)
    for name, f in frames.items():
        g = f.reindex(index=times, columns=insts)
        try:
            arr = _wide_times(f, g)
            if arr is None:
                arr = frames_.pandas_float64(g)
        except (TypeError, ValueError):
            arr = g.to_numpy(dtype=object)  # labels, e.g. a `Category` such as a sector name
        grids[name] = arr
        present |= ~np.asarray(pd.isna(arr), dtype=bool)
    for name, v in src.items():
        if name in frames:
            continue
        if isinstance(v, pd.Series):  # a per-instrument constant
            missing = [i for i in insts if i not in v.index]
            if missing:
                raise KeyError(f"per-instrument input `{name}` has no value for instrument {missing[0]!r}")
            row = v.reindex(insts)
            try:
                times_ = _wide_times(v.to_frame(), row.to_frame())
                row = frames_.pandas_float64(row) if times_ is None else times_[:, 0]
            except (TypeError, ValueError):
                row = row.to_numpy(dtype=object)  # labels, e.g. a `Category`
            grids[name] = np.broadcast_to(row, present.shape)
        else:
            raise TypeError(f"input `{name}` of a wide panel must be a DataFrame (timestamps x instruments) or a "
                            "Series indexed by instrument")
    # long rows: present cells, timestamp-major, instruments in column order
    ti, li = np.nonzero(present)
    times_us = _time_us(times, "timestamp")
    us = times_us[ti]
    tlabels = np.asarray(times)[ti]
    ilabels = np.empty(len(li), dtype=object)
    ilabels[:] = [insts[j] for j in li]
    index = pd.MultiIndex.from_arrays([times[ti], pd.Index(ilabels, dtype=object)],
                                      names=[times.name, None])
    long_src = {n: g[ti, li] for n, g in grids.items()}
    inst_labels = np.empty(len(insts), dtype=object)
    inst_labels[:] = insts
    long = Long(us, tlabels, ilabels, long_src, index, times[ti], codes=(ti, times_us, li, inst_labels))
    long.order = order
    if len(own) == len(frames):  # each has labels of its own: a time takes the first that names it
        (at, given), *more = own.values()
        for t, v in more:
            at, given = at.append(t), given.append(v)
        first = np.flatnonzero(~at.duplicated())
        labels = given[first][at[first].get_indexer(times)]
        long.own = pd.MultiIndex.from_arrays([labels[ti], index.get_level_values(1)], names=index.names)
    return long


class Grid:
    """The panel's grid, kept sparse: one row per distinct timestamp, one lane
    per instrument, but stored as the long rows' positions only, so its
    memory grows with the rows, not timestamps x instruments (LUC-57).

    ``t`` / ``lane`` (R,) each long row's grid row and lane; ``lanes`` the
    instrument label of each lane; ``times`` (T,) the float microseconds of
    each grid row. ``fast`` says the grid came from the codes' fast path.

    Dense views, built only when asked for (the live panel's warm-up, tests):
    ``presence`` (T, N) bool, ``rows`` (T, N) the long row of each present
    cell (-1 where absent), and ``flat`` (R,) each long row's cell
    ``lane * T + t`` in the lane-major (N, T) arrays behind them."""

    def __init__(self, t, lane, lanes, times, fast=False):
        self.t = np.asarray(t, dtype=np.intp)
        self.lane = np.asarray(lane, dtype=np.intp)
        self.lanes, self.times, self.fast = lanes, np.asarray(times, dtype=np.float64), fast
        self._cache: dict = {}

    @property
    def shape(self) -> tuple:
        """(T, N): grid rows and lanes."""
        return len(self.times), len(self.lanes)

    def _cached(self, key, build):
        if key not in self._cache:
            self._cache[key] = build()
        return self._cache[key]

    @property
    def flat(self) -> np.ndarray:
        return self._cached("flat", lambda: self.lane * len(self.times) + self.t)

    @property
    def presence(self) -> np.ndarray:
        """(T, N) bool, a view of a lane-major (N, T) array. Dense: only on request."""
        def build():
            T, N = self.shape
            present = np.zeros(N * T, dtype=bool)
            present[self.flat] = True
            return present.reshape(N, T).T
        return self._cached("presence", build)

    @property
    def rows(self) -> np.ndarray:
        """(T, N) the long row of each present cell, -1 where absent. Dense: only on request."""
        def build():
            T, N = self.shape
            rows = np.full(N * T, -1, dtype=np.int64)
            rows[self.flat] = np.arange(len(self.flat))
            return rows.reshape(N, T).T
        return self._cached("rows", build)

    @property
    def by_lane(self) -> np.ndarray:
        """(R,) the long rows lane after lane, each lane's in row order (= time order, once validated)."""
        return self._cached("by_lane", lambda: np.argsort(self.lane, kind="stable"))

    @property
    def lane_starts(self) -> np.ndarray:
        """(N + 1,) lane j's rows are ``by_lane[lane_starts[j]:lane_starts[j + 1]]``."""
        return self._cached("lane_starts", lambda: np.concatenate(
            [[0], np.cumsum(np.bincount(self.lane, minlength=len(self.lanes)))]).astype(np.intp))

    def lane_rows(self, j: int) -> np.ndarray:
        """Lane j's long rows, in time order."""
        s = self.lane_starts
        return self.by_lane[s[j]:s[j + 1]]

    @property
    def last(self) -> np.ndarray:
        """(N,) each lane's last grid row."""
        def build():
            last = np.full(len(self.lanes), -1, dtype=np.intp)
            np.maximum.at(last, self.lane, self.t)
            return last
        return self._cached("last", build)

    @property
    def first_rows(self) -> np.ndarray:
        """(T,) for each grid row, the long row of its lowest present lane."""
        def build():
            T, N = self.shape
            low = np.full(T, N, dtype=np.intp)
            np.minimum.at(low, self.t, self.lane)
            rows = np.flatnonzero(self.lane == low[self.t])
            out = np.empty(T, dtype=np.int64)
            out[self.t[rows]] = rows
            return out
        return self._cached("first_rows", build)

    @property
    def order(self) -> np.ndarray | None:
        """The long rows in timestamp-major order (the long engine layout), or
        None when they already are: rows sorted by time need no copy."""
        def build():
            t = self.t
            return None if (t[1:] >= t[:-1]).all() else np.argsort(t, kind="stable")
        return self._cached("order", build)


def grid(long: Long) -> Grid:
    """Validate the long table and lay out its grid (sparse: see ``Grid``).

    The fast path works from the index's codes and checks everything on the
    long rows; whenever a check fails (or the codes cannot be used), the
    reference path below runs instead, and it raises the precise error."""
    g = _grid_fast(long) if long.codes is not None else None
    return g if g is not None else _grid_reference(long)


def _grid_fast(long: Long) -> Grid | None:
    """The grid from the codes, or None if anything needs the reference path:
    a duplicate pair, an instrument's rows out of time order, labels that do
    not sort, or an empty panel. Memory and time grow with the rows."""
    tc, level_us, ic, level_names = long.codes
    R = len(tc)
    if R == 0:
        return None
    # timestamps: the distinct microseconds of the time codes in use
    used = np.zeros(len(level_us), dtype=bool)
    used[tc] = True
    times, inv = np.unique(level_us[used], return_inverse=True)
    T = len(times)
    to_row = np.zeros(len(level_us), dtype=np.intp)
    to_row[used] = np.asarray(inv, dtype=np.intp).reshape(-1)
    t = to_row[tc]
    # lanes: instrument codes in use, ordered by first grid row, then label
    first = np.full(len(level_names), T, dtype=np.intp)
    np.minimum.at(first, ic, t)
    codes_used = np.flatnonzero(first < T)
    names = level_names[codes_used]
    firsts = first[codes_used]
    n = len(codes_used)
    try:
        order = sorted(range(n), key=lambda j: (firsts[j], names[j]))
        keys = [(firsts[j], names[j]) for j in order]
        if any(not (a < b) for a, b in zip(keys, keys[1:])):
            return None  # labels that tie or do not order totally: the reference path decides
    except TypeError:
        return None
    lane_of = np.full(len(level_names), -1, dtype=np.intp)
    lane_of[codes_used[order]] = np.arange(n)
    lane = lane_of[ic]
    # (grid row, instrument code) keys: a frame sorted by its index has them increasing
    if not _no_duplicates(t.astype(np.int64) * len(level_names) + ic, R):
        return None
    g = Grid(t, lane, [names[j] for j in order], times, fast=True)
    if not _lanes_in_order(g):
        return None
    return g


def _no_duplicates(keys: np.ndarray, R: int) -> bool:
    """No (timestamp, instrument) pair twice: the R cell keys are distinct.
    Increasing keys (a frame sorted by its index) need no sort."""
    if len(keys) != R:
        return False
    if (keys[1:] > keys[:-1]).all():
        return True
    s = np.sort(keys)
    return not (s[1:] == s[:-1]).any()


def _lanes_in_order(g: Grid) -> bool:
    """Each instrument's rows come in time order. Rows sorted by time (the
    usual layout) do. Otherwise, lane by lane in row order, the grid rows
    must increase, except from one lane to the next."""
    t = g.t
    if (t[1:] >= t[:-1]).all():
        return True
    seq = t[g.by_lane]  # lane by lane, each lane's grid rows in long-row order
    bad = seq[1:] <= seq[:-1]
    ends = g.lane_starts[1:-1] - 1  # each lane's last position in `seq`
    bad[ends[ends < len(bad)]] = False
    return not bad.any()


def _grid_reference(long: Long) -> Grid:
    """The reference grid: every check row by row, with the precise errors.
    Sparse like the fast path: nothing here is timestamps x instruments."""
    import pandas as pd

    us, R = long.us, len(long.us)
    codes, uniques = pd.factorize(pd.Index(long.instruments, dtype=object), sort=False)
    times, t = np.unique(us, return_inverse=True)
    t = np.asarray(t, dtype=np.int64).reshape(-1)
    n = len(uniques)
    # duplicate (timestamp, instrument) pairs; the first, in row order, is reported
    if R:
        keys = np.sort(t * max(n, 1) + codes)
        if (keys[1:] == keys[:-1]).any():
            dup = np.flatnonzero(pd.MultiIndex.from_arrays([us, codes]).duplicated())
            r = int(dup[0])
            raise ValueError(f"duplicate (timestamp, instrument) pair ({long.labels[r]}, {long.instruments[r]!r}) "
                             f"at row {r}; each instrument may have one row per timestamp")
    first = np.full(n, np.inf)
    np.minimum.at(first, codes, us)

    def name_key(names):
        try:
            return sorted(range(n), key=lambda j: (first[j], names[j]))
        except TypeError:
            return sorted(range(n), key=lambda j: (first[j], str(names[j])))

    order = name_key(list(uniques))
    lane_of = np.empty(n, dtype=np.int64)
    lane_of[order] = np.arange(n)
    lane = lane_of[codes] if R else np.zeros(0, dtype=np.int64)
    # each instrument's timestamps must not go backwards in row order (the
    # exact error comes from check_per_instrument)
    if R > 1 and not (t[1:] >= t[:-1]).all():
        by_lane = np.argsort(lane, kind="stable")
        seq = t[by_lane]
        bad = seq[1:] < seq[:-1]
        bad &= lane[by_lane][1:] == lane[by_lane][:-1]
        if bad.any():
            check_per_instrument(us, codes, long.instruments, long.labels)
    return Grid(t, lane, [uniques[j] for j in order], times)


def check_time_input(g: Grid, values, instruments, labels, name: str) -> None:
    """A timestamp input must not go backwards within an instrument. Checked on
    the long rows lane by lane (each lane's rows are already in time order);
    on a failure, ``check_per_instrument`` finds the precise error.
    ``instruments`` and ``labels`` are called only then."""
    seq = np.asarray(values)[g.by_lane]  # lane by lane, in time (= row) order
    if len(seq) < 2:
        return
    bad = seq[1:] < seq[:-1]
    ends = g.lane_starts[1:-1] - 1
    bad[ends[ends < len(bad)]] = False
    if bad.any():
        check_per_instrument(values, g.lane, instruments(), labels(), name)


def check_per_instrument(values, codes, instruments, labels, name: str | None = None) -> None:
    """Each instrument's ``values`` (timestamps) must be non-decreasing in row order."""
    R = len(values)
    if R < 2:
        return
    order = np.lexsort((np.arange(R), codes))  # by instrument, then row
    v, c = values[order], codes[order]
    back = np.flatnonzero((np.diff(v) < 0) & (c[1:] == c[:-1]))
    if len(back):
        rs = order[back + 1]
        k = int(np.argmin(rs))
        r, prev = int(rs[k]), int(order[back[k]])
        who = "timestamps" if name is None else f"timestamp input `{name}`"
        raise ValueError(f"the {who} of instrument {instruments[r]!r} go backwards at row {r} "
                         f"({labels[r]} after {labels[prev]} at row {prev}); sort each instrument's rows by time")


def lay_out(g: Grid, values: np.ndarray) -> np.ndarray:
    """(R,) long values -> (T, N) dense grid, NaN where absent: a (T, N) view
    of a lane-major (N, T) array, the layout ``batch_panel`` reads without a
    copy. Backtests no longer build it (``to_engine`` / ``batch_panel_long``)."""
    T, N = g.shape
    out = np.full(N * T, np.nan)
    out[g.flat] = values
    return out.reshape(N, T).T


def named(names, name) -> np.ndarray:
    """Which of ``names`` (an array or an Index of instruments) are ``name``. A tuple is compared as one name: numpy
    would compare its parts with the array's elements."""
    if isinstance(name, tuple):
        return np.fromiter((isinstance(v, tuple) and v == name for v in names), dtype=bool, count=len(names))
    return np.asarray(names == name)


def labels_array(names) -> np.ndarray:
    """Instruments as a (N,) object array (numpy would make a table of a list of tuples)."""
    out = np.empty(len(names), dtype=object)
    for i, v in enumerate(names):
        out[i] = v
    return out


def text_dtype():
    """The type pandas gives a table's column of text: ``str`` from pandas 3 on, ``object`` before. An empty column of
    objects stays ``object``, so a table without rows needs it said."""
    import pandas as pd
    return pd.DataFrame({"text": np.array(["x"], dtype=object)})["text"].dtype


def with_instrument(df, name):
    """``df`` with a column ``instrument`` that is ``name`` on every row (pandas would spread a tuple over them)."""
    if isinstance(name, tuple):
        import pandas as pd
        name = pd.Series([name] * len(df), index=df.index, dtype=object)
    return df.assign(instrument=name)


def gather(g: Grid, out: np.ndarray) -> np.ndarray:
    """(k, T, N) dense engine outputs -> (k, R): each long row's cell."""
    lm = out.transpose(0, 2, 1)
    if lm.flags.c_contiguous and lm.shape[1:] == (len(g.lanes), g.shape[0]):
        return np.take(lm.reshape(len(lm), -1), g.flat, axis=1)
    return out[:, g.t, g.lane]


def to_engine(g: Grid, arrays: list) -> tuple:
    """The long engine layout (LUC-57): ``(columns, t, lane, cells)`` with the
    rows timestamp-major. Rows already sorted by time are passed as they are;
    otherwise they are reordered, and ``cells`` (R,) gives each engine row's
    long row (None: the same row)."""
    order = g.order
    if order is None:
        return arrays, g.t, g.lane, None
    return [np.asarray(a)[order] for a in arrays], g.t[order], g.lane[order], order


def from_engine(out: np.ndarray, cells) -> np.ndarray:
    """(k, R) engine outputs, timestamp-major -> (k, R) in the long rows' order."""
    if cells is None:
        return out
    res = np.empty_like(out)
    res[:, cells] = out
    return res


LIVE_LABEL = ("live, a Category takes whole-number codes. A backtest numbers labels over the whole history, which live "
              "can't know, so map the labels to fixed codes (e.g. sectors 0..10) for both")


def category_error(name: str, row: int, value) -> ValueError:
    return ValueError(f"Category input `{name}` must hold whole-number codes or labels; row {row} is "
                      f"{np.float64(value)!r}")


def unwrapped(arr: np.ndarray) -> np.ndarray:
    """An object column with each 0-d numpy array (``np.array(1.0)``) as the one value it holds, as live reads it."""
    if arr.dtype != object or not any(isinstance(v, np.ndarray) and v.ndim == 0 for v in arr):
        return arr
    out = arr.copy()
    for i, v in enumerate(arr):
        if isinstance(v, np.ndarray) and v.ndim == 0:
            out[i] = v[()]
    return out


def plain_numbers(arr: np.ndarray, name: str) -> np.ndarray:
    """An object column holding only numbers (``True`` and ``Decimal`` too, not text) and blanks as float64, the codes
    live reads in the same values; any other column, one with a label in it included, unchanged. A number float64
    would round is refused: two codes must not become one."""
    if arr.dtype != object:
        return arr
    arr = unwrapped(arr)
    import pandas as pd
    blank = np.asarray(pd.isna(arr), dtype=bool)
    if not all(isinstance(v, _NUMBERS) and not isinstance(v, np.timedelta64) for v in arr[~blank]):
        return arr
    out = np.full(len(arr), np.nan)
    for i in np.flatnonzero(~blank).tolist():
        v = int(arr[i]) if isinstance(arr[i], numbers.Integral) else arr[i]
        try:
            x = float(v)
        except OverflowError:
            x = math.inf
        if v != x and (math.isinf(x) or x == math.floor(x)):  # Python compares its own numbers exactly, not rounded
            raise ValueError(f"Category input `{name}` has a number at row {i} that a float can't hold exactly, so it "
                             "could be taken for another code: use smaller codes, or text labels")
        out[i] = x
    return out


def category_codes(values, name: str) -> np.ndarray:
    """A `Category` input as float codes: whole numbers as given, or labels
    (strings and other objects) numbered in sorted order, or as they come when they have none. Missing is NaN."""
    values = frames_.one_column(values, name)
    arr = frames_.one_column(np.asarray(values.to_numpy() if hasattr(values, "to_numpy") else values), name)
    arr = plain_numbers(arr, name)
    if arr.dtype.kind in "biuf":
        out = arr.astype(np.float64)
        bad = np.flatnonzero(np.isfinite(out) & (out != np.round(out)) | np.isinf(out))
        if len(bad):
            raise category_error(name, int(bad[0]), out[bad[0]])
        return out
    import pandas as pd
    try:
        codes, _ = pd.factorize(pd.Series(arr, dtype=object), sort=True)
    except TypeError:  # types with no order between them, such as a date beside a number: as they come
        try:
            codes, _ = pd.factorize(pd.Series(arr, dtype=object), sort=False)
        except TypeError:  # labels that can't be hashed: number them by their text
            codes, _ = pd.factorize(pd.Series([None if pd.isna(v) else str(v) for v in arr], dtype=object), sort=True)
    out = codes.astype(np.float64)
    out[codes < 0] = np.nan
    return out


def category_code(value, name: str, row: int) -> float:
    """One live `Category` value as ``category_codes`` takes a column of codes, with its error for ``row``. A label
    is refused: a backtest numbers labels over the whole history, which live can't know."""
    if value.__class__ is float and value % 1.0 == 0.0:  # NaN for an infinite value
        return value
    if value is None:
        return math.nan
    if isinstance(value, (str, bytes)):
        raise TypeError(f"Category input `{name}` is the label {value!r}: {LIVE_LABEL}")
    x = float(value)
    if x != x or (abs(x) < math.inf and x == math.floor(x)):
        return x
    raise category_error(name, row, x)


# W0901: a long history in which no instrument ever delists is probably survivor-only data.
SURVIVOR_MIN_INSTRUMENTS = 50
SURVIVOR_MIN_YEARS = 3.0
_YEAR_US = 365.25 * 86_400_000_000


def survivor_only(g: Grid, us: np.ndarray | None = None) -> str | None:
    """The W0901 message if the panel looks survivor-only, else None.

    The check is cheap and deliberately coarse: at least 50 instruments, at
    least 3 years between the first and last timestamp, and no instrument
    whose last row comes before the final 1% of the panel's timestamps (a
    missing last bar or two is not a delisting)."""
    T, N = g.shape
    if N < SURVIVOR_MIN_INSTRUMENTS or T == 0:
        return None
    if us is None:  # the grid's timestamps, sorted: the same span
        years = (float(g.times[-1]) - float(g.times[0])) / _YEAR_US
    else:
        years = (float(us.max()) - float(us.min())) / _YEAR_US
    if years < SURVIVOR_MIN_YEARS:
        return None
    if np.any(g.last < T - 1 - max(1, T // 100)):  # each lane's last present grid row
        return None
    return (f"W0901: probably survivor-only data: none of the {N} instruments delists over {years:.1f} years. "
            "A universe chosen with knowledge of the future (today's index members, instruments with a complete "
            "history) is lookahead along the instrument axis and inflates backtests. Include the instruments that "
            "delisted, and select the universe with a causal `among=` filter.")
