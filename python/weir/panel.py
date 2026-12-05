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

from dataclasses import dataclass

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


@dataclass
class Long:
    """One row per (timestamp, instrument) pair, in the order the result is returned."""
    us: np.ndarray        # (R,) float microseconds: the timestamp key
    labels: object        # (R,) timestamp labels as given, an array or a pandas Index (for error messages)
    instruments: object   # (R,) instrument labels
    src: dict             # input name -> (R,) values
    index: object         # the result's pandas index
    level0: object        # the timestamp level / index values, for time inputs read from the index


def _time_us(values, what) -> np.ndarray:
    return clock.to_us(values, what)


def from_long(df, cols: dict) -> Long:
    pd = _pandas()
    idx = df.index
    times = idx.get_level_values(0)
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
    us = _time_us(times, "the timestamp level of the index")
    return Long(us, times, np.asarray(insts, dtype=object), src, idx, times)  # labels: only for messages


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
    us = _time_us(times, "timestamp")[ti]
    tlabels = np.asarray(times)[ti]
    ilabels = np.empty(len(li), dtype=object)
    ilabels[:] = [insts[j] for j in li]
    index = pd.MultiIndex.from_arrays([times[ti], pd.Index(ilabels, dtype=object)],
                                      names=[times.name, None])
    long_src = {n: g[ti, li] for n, g in grids.items()}
    return Long(us, tlabels, ilabels, long_src, index, times[ti])


@dataclass
class Grid:
    presence: np.ndarray  # (T, N) bool
    rows: np.ndarray      # (T, N) long row of each present cell, -1 where absent
    t: np.ndarray         # (R,) grid row of each long row
    lane: np.ndarray      # (R,) lane of each long row
    lanes: list           # instrument label of each lane


def grid(long: Long) -> Grid:
    """Validate the long table and lay it out on the dense grid."""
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
    return Grid(presence, rows, t, lane, [uniques[j] for j in order])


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
    """(R,) long values -> (T, N) grid, NaN where absent."""
    out = np.full(g.presence.shape, np.nan)
    out[g.t, g.lane] = values
    return out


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


def survivor_only(g: Grid, us: np.ndarray) -> str | None:
    """The W0901 message if the panel looks survivor-only, else None.

    The check is cheap and deliberately coarse: at least 50 instruments, at
    least 3 years between the first and last timestamp, and no instrument
    whose last row comes before the final 1% of the panel's timestamps (a
    missing last bar or two is not a delisting)."""
    T, N = g.presence.shape
    if N < SURVIVOR_MIN_INSTRUMENTS or T == 0:
        return None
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
