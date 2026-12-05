"""Panel input: many instruments in one backtest (design 0004, phase 1: D1, D2).

A panel arrives as either

* a **long** pandas DataFrame indexed by a two-level ``MultiIndex`` of
  (timestamp, instrument), one column per input, or
* **wide** pandas DataFrames, one per input, indexed by timestamp with one
  column per instrument. A pandas Series indexed by instrument is a
  per-instrument constant, broadcast over time.

Both become the same long table (one row per (timestamp, instrument) pair)
and then a dense grid: one row per distinct timestamp, one *lane* per
instrument, and a presence mask. Lanes are ordered by first timestamp, then
by name, the order live trading will use. The engine steps each lane only on
its present rows (D2), so a signal without ``cs_*`` ops gives each
instrument exactly what it gives on that instrument's own frame.
"""

from __future__ import annotations

import numpy as np

from . import clock

LONG, WIDE = "long", "wide"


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

    def __init__(self, us, labels, instruments, src, index, level0, codes=None):
        self._us, self._labels, self._instruments, self._level0 = us, labels, instruments, level0
        self.src = src
        self.index = index
        self.codes = codes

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


def _time_us(values, what) -> np.ndarray:
    return clock.to_us(values, what)


def from_long(df, cols: dict) -> Long:
    pd = _pandas()
    idx = df.index
    tc, ic = idx.codes[0], idx.codes[1]
    if len(ic) and ic.min() < 0:  # a missing instrument (only these are coded -1); the message needs the row
        insts = idx.get_level_values(1)
        if insts.hasnans:
            raise ValueError(f"the instrument level of the index has a missing value at row "
                             f"{int(np.argmax(np.asarray(insts.isna())))}")
    src = {c: df[c] for c in df.columns}
    for name, v in cols.items():
        if isinstance(v, pd.Series) and not v.index.equals(idx):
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
        us = _time_us(times, what)
        return Long(us, None, None, src, idx, times)
    return Long(None, None, None, src, idx, None,
                codes=(tc, level_us, ic, np.asarray(idx.levels[1], dtype=object)))


def from_wide(data, cols: dict) -> Long:
    pd = _pandas()
    src = dict(data) if isinstance(data, dict) else {}
    src.update(cols)
    frames = {n: v for n, v in src.items() if isinstance(v, pd.DataFrame)}
    times = None
    insts: list = []
    seen = set()
    for name, f in frames.items():
        if isinstance(f.index, pd.MultiIndex):
            raise ValueError(f"wide input `{name}` must be indexed by timestamp alone, not a MultiIndex")
        if f.columns.has_duplicates:
            dup = f.columns[f.columns.duplicated()][0]
            raise ValueError(f"wide input `{name}` has instrument {dup!r} twice")
        us = _time_us(f.index, f"the index of `{name}`")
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
            arr = g.to_numpy(dtype=np.float64)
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
                row = row.to_numpy(dtype=np.float64)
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
    return Long(us, tlabels, ilabels, long_src, index, times[ti],
                codes=(ti, times_us, li, inst_labels))


class Grid:
    """The dense grid: one row per distinct timestamp, one lane per instrument.

    ``presence`` (T, N) bool; ``rows`` (T, N) the long row of each present
    cell, -1 where absent; ``t`` / ``lane`` (R,) each long row's grid row and
    lane; ``lanes`` the instrument label of each lane; ``times`` (T,) the
    float microseconds of each grid row; ``flat`` (R,), if set, each long
    row's cell ``lane * T + t`` in the lane-major (N, T) arrays behind
    ``presence`` and ``rows`` (the engine's own layout). ``rows`` is built
    on first use when ``flat`` is set."""

    def __init__(self, presence, rows, t, lane, lanes, times=None, flat=None):
        self.presence, self._rows, self.t, self.lane, self.lanes = presence, rows, t, lane, lanes
        self.times, self.flat = times, flat

    @property
    def rows(self) -> np.ndarray:
        if self._rows is None:
            T, N = self.presence.shape
            rows = np.full(N * T, -1, dtype=np.int64)
            rows[self.flat] = np.arange(len(self.flat))
            self._rows = rows.reshape(N, T).T
        return self._rows

    @rows.setter
    def rows(self, value) -> None:
        self._rows = value


def grid(long: Long) -> Grid:
    """Validate the long table and lay it out on the dense grid.

    The fast path works from the index's codes and checks everything on the
    grid; whenever a check fails (or the codes cannot be used), the reference
    path below runs instead, and it raises the precise error."""
    g = _grid_fast(long) if long.codes is not None else None
    return g if g is not None else _grid_reference(long)


def _grid_fast(long: Long) -> Grid | None:
    """The grid from the codes, or None if anything needs the reference path:
    a duplicate pair, an instrument's rows out of time order, labels that do
    not sort, or an empty panel.

    The grid is built lane-major ((N, T), each lane's cells contiguous, the
    engine's own layout); ``presence`` and ``rows`` are (T, N) views of it."""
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
    flat = lane * T + t
    present = np.zeros(n * T, dtype=bool)
    present[flat] = True
    if not _no_duplicates(present, R):
        return None
    g = Grid(present.reshape(n, T).T, None, t, lane, [names[j] for j in order], times, flat)
    if not _lanes_in_order(g):
        return None
    return g


def _no_duplicates(present: np.ndarray, R: int) -> bool:
    """No (timestamp, instrument) pair twice: the R rows fill R distinct cells."""
    return np.count_nonzero(present) == R


def _lanes_in_order(g: Grid) -> bool:
    """Each instrument's rows come in time order. Rows sorted by time (the
    usual layout) do. Otherwise, lane by lane in time order, the long rows
    must increase, except from one lane to the next."""
    t = g.t
    if (t[1:] >= t[:-1]).all():
        return True
    seq = g.rows.T[g.presence.T]  # lane-major: each lane's long rows in time order
    bad = seq[1:] < seq[:-1]
    ends = np.cumsum(np.bincount(g.lane, minlength=len(g.lanes)))[:-1] - 1  # each lane's last position in `seq`
    bad[ends] = False
    return not bad.any()


def _grid_reference(long: Long) -> Grid:
    """The reference grid: every check row by row, with the precise errors."""
    import pandas as pd

    us, R = long.us, len(long.us)
    codes, uniques = pd.factorize(pd.Index(long.instruments, dtype=object), sort=False)
    times, t = np.unique(us, return_inverse=True)
    t = np.asarray(t, dtype=np.int64).reshape(-1)
    n = len(uniques)
    # duplicate (timestamp, instrument) pairs: counted on the grid; the first, in row order, is reported
    if R and np.bincount(t * n + codes, minlength=len(times) * n).max() > 1:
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
    presence = np.zeros((len(times), n), dtype=bool)
    rows = np.full((len(times), n), -1, dtype=np.int64)
    presence[t, lane] = True
    rows[t, lane] = np.arange(R)
    # each instrument's timestamps must not go backwards in row order: on the
    # grid, each lane's long rows must increase with time (an O(cells) check;
    # the exact error comes from check_per_instrument)
    if R > 1:
        later = np.maximum.accumulate(rows, axis=0)
        if (presence[1:] & (rows[1:] < later[:-1])).any():
            check_per_instrument(us, codes, long.instruments, long.labels)
    return Grid(presence, rows, t, lane, [uniques[j] for j in order], times)


def check_time_input(g: Grid, values, instruments, labels, name: str) -> None:
    """A timestamp input must not go backwards within an instrument. Checked on
    the grid (each lane's rows are already in row order); on a failure,
    ``check_per_instrument`` finds the precise error. ``instruments`` and
    ``labels`` are called only then."""
    lm = lay_out(g, values).T  # (N, T)
    seq = lm[g.presence.T]  # lane by lane, in time (= row) order
    if len(seq) < 2:
        return
    bad = seq[1:] < seq[:-1]
    ends = np.cumsum(g.presence.sum(axis=0))[:-1] - 1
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
    """(R,) long values -> (T, N) grid, NaN where absent. With the fast grid
    the result is a (T, N) view of a lane-major (N, T) array, the layout the
    Rust engine reads without a copy."""
    if g.flat is not None:
        T, N = g.presence.shape
        out = np.full(N * T, np.nan)
        out[g.flat] = values
        return out.reshape(N, T).T
    out = np.full(g.presence.shape, np.nan)
    out[g.t, g.lane] = values
    return out


def gather(g: Grid, out: np.ndarray) -> np.ndarray:
    """(k, T, N) engine outputs -> (k, R): each long row's cell."""
    lm = out.transpose(0, 2, 1)
    if g.flat is not None and lm.flags.c_contiguous and lm.shape[1:] == (len(g.lanes), g.presence.shape[0]):
        return np.take(lm.reshape(len(lm), -1), g.flat, axis=1)
    return out[:, g.t, g.lane]


def category_codes(values, name: str) -> np.ndarray:
    """A `Category` input as float codes: whole numbers as given, or labels
    (strings and other objects) numbered in sorted order. Missing is NaN."""
    arr = np.asarray(values.to_numpy() if hasattr(values, "to_numpy") else values)
    if arr.dtype.kind in "biuf":
        out = arr.astype(np.float64)
        bad = np.flatnonzero(np.isfinite(out) & (out != np.round(out)) | np.isinf(out))
        if len(bad):
            raise ValueError(f"Category input `{name}` must hold whole-number codes or labels; row {int(bad[0])} "
                             f"is {out[bad[0]]!r}")
        return out
    import pandas as pd
    try:
        codes, _ = pd.factorize(pd.Series(arr, dtype=object), sort=True)
    except TypeError:  # labels of mixed types: number them by their text
        codes, _ = pd.factorize(pd.Series([None if pd.isna(v) else str(v) for v in arr], dtype=object), sort=True)
    out = codes.astype(np.float64)
    out[codes < 0] = np.nan
    return out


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
    T, N = g.presence.shape
    if N < SURVIVOR_MIN_INSTRUMENTS or T == 0:
        return None
    if us is None:  # the grid's timestamps, sorted: the same span
        years = (float(g.times[-1]) - float(g.times[0])) / _YEAR_US
    else:
        years = (float(us.max()) - float(us.min())) / _YEAR_US
    if years < SURVIVOR_MIN_YEARS:
        return None
    last = T - 1 - np.argmax(g.presence[::-1], axis=0)  # each lane's last present grid row
    if np.any(last < T - 1 - max(1, T // 100)):
        return None
    return (f"W0901: probably survivor-only data: none of the {N} instruments delists over {years:.1f} years. "
            "A universe chosen with knowledge of the future (today's index members, instruments with a complete "
            "history) is lookahead along the instrument axis and inflates backtests. Include the instruments that "
            "delisted, and select the universe with a causal `among=` filter.")
