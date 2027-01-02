"""Tracked datasets and the trial ledger (design 0027).

``weir.dataset(path, track=True, ...)`` opens a data file and keeps a record
next to it, in ``<path>.weir/``, of every backtest and sweep run on it:

    manifest.json      the declaration: the dataset's id and seed, its period grid, its fingerprints, its holdout
    ledger.jsonl       one line per run, append-only; each line holds the hash of the one before it
    ledger-last.json   the number and the hash of the last line, so that lines cut from the end are missed
    runs/<id>.npz      a sweep's rows, one per setting, and its parameters
    maxima/<pool>.f32  the pooled null maxima of every trial recorded so far, one file per measure
    unlocked/<fp>.weir-ir  the programs the holdout was unlocked for

The statistics of design 0017 (the deflated Sharpe ratio, the effective
number of trials, the max-statistic p-value) can then count every trial made
on the data, not one sweep's. A trial's returns are not kept: its Sharpe
ratio, its moments and its part of the pooled maxima are enough (§4.6).

The entry points (``backtest``, ``weir.sweep``) call ``enter`` at their top,
which gives the rows to run and a recorder, and ``done`` before they return.
The rows are exactly ``ds.frame()``'s, so the results are the same bits.
Nothing here is read by an engine, and nothing leaves the machine.

A **holdout** is the rows from a declared time on. While it is locked, a
``Dataset`` drops them as it loads the file, before anything can run on them;
``ds.unlock(program, reason=)`` reads them once, and the ledger says so.

**Recognition** (§4.7): while a tracked dataset is open in the process, a plain
frame passed to ``backtest`` or ``weir.sweep`` is compared with sampled rows of
it. A frame that holds them is recorded as a run on the dataset, and one that
holds rows of a locked holdout warns W0927 and is recorded as an untracked
look. ``weir.ledger.recognise(False)`` turns that off.

Public here: ``recognise``. The rest is private (design 0042, D2), and may
change in any release; ``dataset`` and ``Dataset`` are in ``weir``.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import hashlib
import io
import json
import math
import os
import pickle
import re
import secrets
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import clock, frames, index_order, panel
from .diagnostics import WeirWarning

__all__ = ["recognise"]

FORMAT = 1
READS_AGAIN = 25      # looks at the ledger, at most, by a reader that can't take the lock
NEXT = ".next"        # a file written before the ledger line that names it; it takes its place after the line
DRAWS = 10_000        # the multiplier draws, B in design 0027 §4.6
RETURNS = "returns"   # the pool of strategies and portfolios; a scored signal's is named after its score
COMPARED = 64         # sampled rows compared with a frame's
SAMPLED = 1024        # rows of a part of the data that stand for it, in this process
MARKS = 16            # and in the manifest: so few, and at least
APART = 250           # so many of the data's times apart, too far to follow most prices from mark to mark (§13)
CHANGES = 64          # rows that differ from the one before, below which no fingerprint is kept (``_Rows.told``)
_UNSET = object()     # an argument that wasn't given, where None means something
_CACHED = 6_500       # periods whose multipliers a process keeps (40 KB each)
_COLUMNS = 512        # trials per matrix product
_ACK = ("the counts may be low. `ds.ledger.acknowledge(reason=...)` records that you have seen this and stops the "
        "warning")


def _warn(text: str) -> None:
    from .engine_py import _user_stacklevel
    warnings.warn(text, WeirWarning, stacklevel=_user_stacklevel())


# ----------------------------------------------------------------------------- times
def _iso(us) -> str:
    return str(np.datetime64(int(us), "us")) + "Z"


def _us(text: str) -> int:
    return int(np.datetime64(text.removesuffix("Z"), "us").astype(np.int64))


def _moment(value, what: str) -> int:
    """A time the user gives, read as ``backtest`` reads index values (design 0003): naive is UTC."""
    try:
        return int(clock.times_us([value], what)[0])
    except (ValueError, TypeError) as e:
        raise ValueError(f"{what} must be a timestamp, not {value!r}: {e}") from None


def _short(us) -> str:
    """A time for a message: the date alone at midnight."""
    text = str(np.datetime64(int(us), "us").astype("datetime64[s]"))
    return text.removesuffix("T00:00:00").replace("T", " ")


# ----------------------------------------------------------------------------- the rows of a frame
class _Rows:
    """A frame with its rows' times (int64 µs, UTC) and, for a panel, its rows' instruments."""

    def __init__(self, frame, us, instruments=None, time_column=None, untimed: bool = False):
        self.frame, self.us, self.instruments, self.time_column = frame, us, instruments, time_column
        self.untimed = untimed or frames.frame_kind(frame) is not None  # a result's index doesn't hold the times

    @classmethod
    def of(cls, frame, name: str) -> "_Rows":
        import pandas as pd

        kind = frames.frame_kind(frame)
        if kind is not None:
            return cls._native(frame, kind, name)
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{name} loads as a {type(frame).__name__}, not a pandas, Polars or Arrow frame; give "
                            "weir.dataset a loader= that returns one")
        index = frame.index
        if isinstance(index, pd.MultiIndex) and index.nlevels == 2:
            index_order.refuse(index)  # (instrument, time): said as a backtest says it
            index = panel.timed(index)
        if isinstance(index, pd.MultiIndex):
            if index.nlevels != 2:
                raise ValueError(f"{name}: a long panel needs an index of (timestamp, instrument); this one has "
                                 f"{index.nlevels} levels")
            return cls(frame, _index_us(index.get_level_values(0), name),
                       np.asarray(index.get_level_values(1), dtype=object))
        if isinstance(index, pd.RangeIndex):
            raise ValueError(f"{name} has no timestamps: its rows must be indexed by time, or by (timestamp, "
                             "instrument). Give weir.dataset a loader= that sets the index")
        return cls(frame, _index_us(index, name))

    @classmethod
    def _native(cls, frame, kind, name) -> "_Rows":
        """A Polars or Arrow frame has no index: its one timestamp column is its rows' time."""
        cols = frames.frame_columns(frame, kind)
        times = [n for n, c in cols.items() if _is_time(c, kind)]
        if len(times) != 1:
            raise ValueError(f"{name} needs exactly one timestamp column to be a dataset; it has "
                             f"{', '.join(times) if times else 'none'}. Give weir.dataset a loader= that returns one")
        return cls(frame, clock.to_us(frames.time_values(cols[times[0]]), times[0]).astype(np.int64),
                   time_column=times[0])

    def __len__(self) -> int:
        return len(self.us)

    def cut(self, keep) -> "_Rows":
        """The rows where ``keep``; this object when that is all of them."""
        if keep.all():
            return self
        kind = frames.frame_kind(self.frame)
        if kind == frames.POLARS:
            import polars as pl
            frame = self.frame.filter(pl.Series(keep))
        elif kind == frames.ARROW:
            import pyarrow as pa
            frame = self.frame.filter(pa.array(keep))
        else:
            frame = self.frame[keep]
            if self.instruments is not None:  # a slice keeps every label of the whole index, the dropped rows' too
                frame.index = frame.index.remove_unused_levels()
        return _Rows(frame, self.us[keep], None if self.instruments is None else self.instruments[keep],
                     self.time_column)

    def _pairs(self) -> list:
        """``(name, column)`` of every column, also of two that share a name."""
        kind = frames.frame_kind(self.frame)
        if kind == frames.ARROW:
            pairs = zip(self.frame.schema.names, self.frame.columns)
        elif kind is not None:
            pairs = frames.frame_columns(self.frame, kind).items()
        else:
            pairs = ((c, self.frame.iloc[:, j]) for j, c in enumerate(self.frame.columns))
        return [(str(n), c) for n, c in pairs if n != self.time_column]

    def columns(self) -> dict:
        return dict(self._pairs())

    @property
    def last(self) -> int:
        return int(self.us.max())

    @property
    def first(self) -> int:
        return int(self.us.min())

    def fingerprint(self) -> str:
        """The sha256 of the rows' content (design 0027, §4.1): each part after its length in 8 bytes."""
        h = hashlib.sha256()

        def part(data) -> None:
            h.update(len(data).to_bytes(8, "little"))
            h.update(data)

        part(self.us.astype("<i8").tobytes())
        if self.instruments is not None:
            labels, codes = np.unique(np.array([_text(x) for x in self.instruments], dtype=object), return_inverse=True)
            part(codes.reshape(-1).astype("<i4").tobytes())
            part(b"".join(labels))
        for name, column in sorted(self._pairs(), key=lambda kv: kv[0]):
            part(name.encode())
            part(_bits(column))
        return h.hexdigest()

    def told(self, fp: str | None = None) -> str | None:
        """The fingerprint (``fp`` if it is known) as the files keep it: None for rows with so few changes that whoever
        holds the files could find their values by trying. Each change is a bit or more to guess."""
        changed = np.zeros(max(len(self) - 1, 0), dtype=bool)
        for _, column in self._pairs():
            x = _values(column)
            if x is None:
                x = np.array([_text(v) for v in (column.to_list() if hasattr(column, "to_list") else
                                                 column.to_pylist())], dtype=object)
                changed |= x[1:] != x[:-1]
            else:
                changed |= (x[1:] != x[:-1]) & ~(np.isnan(x[1:]) & np.isnan(x[:-1]))
            if np.count_nonzero(changed) >= CHANGES:
                return fp or self.fingerprint()
        return None


def _index_us(index, name) -> np.ndarray:
    try:  # times of any type, as a backtest reads them: the same times have the same fingerprint
        return clock.to_us(clock.time_index(index), "the index").astype(np.int64)
    except (ValueError, TypeError) as e:
        raise ValueError(f"{name}: its rows must be indexed by time, or by (timestamp, instrument): {e}. Give "
                         "weir.dataset a loader= that sets the index") from None


def _is_time(column, kind) -> bool:
    if kind == frames.POLARS:
        import polars as pl
        return column.dtype == pl.Date or isinstance(column.dtype, pl.Datetime)
    import pyarrow as pa
    return pa.types.is_timestamp(column.type) or pa.types.is_date(column.type)


def _values(column) -> np.ndarray | None:
    """A column as Weir reads it (float64, one NaN), or None if it can't."""
    t = _times(column)
    if t is not None:  # whole µs, as the engines get it, whatever type holds the times
        t = t if t.tz is None else t.tz_convert("UTC").tz_localize(None)
        out = t.to_numpy().astype("datetime64[us]").astype(np.int64).astype(np.float64)
        out[np.asarray(t.isna())] = np.nan
        return out
    try:
        x = np.array(frames.as_float64(column, ""), dtype="<f8")
    except (TypeError, ValueError):
        return None
    x[np.isnan(x)] = np.nan
    return x


def _times(column):
    """A column of times as a ``DatetimeIndex``, or None if it holds something else."""
    import pandas as pd

    kind = getattr(getattr(column, "dtype", None), "kind", "")
    if not isinstance(column, pd.Series):  # a Polars or Arrow column
        lib = frames._lib(column)
        if lib is None or not _is_time(column, lib):
            return None
        return pd.DatetimeIndex(frames.time_values(column))
    if kind not in "MO":
        return None
    t = clock.time_index(pd.Index(column))
    return t if isinstance(t, pd.DatetimeIndex) else None


def _bits(column) -> bytes:
    x = _values(column)
    if x is not None:
        return x.tobytes()
    return b"".join(map(_text, column.to_list() if hasattr(column, "to_list") else column.to_pylist()))


def _text(v) -> bytes:
    """One value of a column that isn't numbers, so that no two columns have the same bytes: ``-`` for a missing one;
    else ``s`` for text or ``o`` for another object (as its text), the text's length in 8 bytes, and its UTF-8."""
    import pandas as pd

    if v is None or v is pd.NA or v is pd.NaT or (isinstance(v, (float, np.floating)) and v != v):
        return b"-"
    data = str(v).encode("utf-8", "surrogatepass")
    return (b"s" if isinstance(v, str) else b"o") + len(data).to_bytes(8, "little") + data


def _load(path):
    import pandas as pd

    ext = os.path.splitext(str(path))[1].lower()
    if ext in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if ext == ".csv":
        return pd.read_csv(path, index_col=0, parse_dates=True, float_precision="round_trip")
    raise ValueError(f"weir.dataset reads .parquet files and .csv files whose first column is the timestamps; for "
                     f"{os.path.basename(str(path))!r}, give loader=, a function from the path to a frame")


# ----------------------------------------------------------------------------- a run's returns on the grid
class _Grid:
    """How a run's equity becomes per-period returns on the dataset's grid: ``stats()``'s own resampling (0017 D6),
    with the bins anchored where the dataset's first tracked rows put them, so a view's periods are the grid's.
    Sent to a sweep's workers when the sweep's own periods are other ones."""

    def __init__(self, freq, origin, times=None, cut=None):
        self.freq, self.origin = freq, origin
        self.cut = cut  # the first holdout's start: the ledger's periods end before it, unlocked or not
        self.times = times  # the rows' times, for a frame without an index (Polars, Arrow)
        self._bins = None  # the last index's bins: every run on the same rows has it

    def _timed(self, series):
        import pandas as pd

        times = clock.time_index(series.index)  # a signal's output keeps its data's own index
        if times is not series.index:
            series = series.set_axis(times)
        if self.times is not None and not isinstance(series.index, pd.DatetimeIndex) and len(series) == len(self.times):
            return pd.Series(series.to_numpy(), index=pd.DatetimeIndex(self.times.astype("datetime64[us]")))
        return series

    def _before(self, series):
        """The series before the holdout: what a run on the rows it may read has, bit for bit."""
        series = self._timed(series)
        if self.cut is None:
            return series
        try:
            us = clock.to_us(series.index)
        except (ValueError, TypeError):
            return series
        return series if not len(us) or us.max() < self.cut else series[us < self.cut]

    def _resample(self, series, how: str):
        """``relative.resampled``, Weir's own periods, but for bins that count from the first row's day: those count
        from the dataset's."""
        import pandas as pd

        from .relative import resampled

        return resampled(series, self.freq, how, pd.Timestamp(self.origin, unit="us"))

    def _last(self, e):
        """``self._resample(e, "last")``, with the bins of the last index kept (as ``sweep._Last`` keeps them)."""
        from .sweep import _Last

        key = (len(e), e.index[0], e.index[-1])
        if self._bins is None or self._bins[0] != key:
            self._bins = (key, _Last(self.freq, self._resample))
        return self._bins[1](e)

    def returns(self, equity) -> tuple:
        """``(period starts, returns)`` of an equity curve: the finite ones."""
        import pandas as pd

        e = self._before(equity).astype(float)
        if not len(e):
            return np.zeros(0, np.int64), np.zeros(0)
        binned = isinstance(e.index, pd.DatetimeIndex) and bool(self.freq)
        r = (self._last(e) if binned else e).ffill().pct_change()
        gone = e <= 0.0
        if gone.any():  # a ruined account: -100% in the period of its ruin, 0 after it (sweep._ruin_returns)
            p = int(np.flatnonzero((self._resample(gone.astype(float), "max") if binned else gone).to_numpy() > 0)[0])
            r.iloc[p], r.iloc[p + 1:] = -1.0, 0.0
        return self.series(r)

    def score(self, r) -> tuple:
        """The same of a signal's score, which is per period already."""
        return self.series(self._before(r))

    def series(self, r) -> tuple:
        """The same of returns that are on the grid already."""
        r = self._timed(r)
        values = r.to_numpy(dtype=np.float64)
        try:
            us = clock.to_us(r.index).astype(np.int64)
        except (ValueError, TypeError):  # no times: positions
            us = np.arange(len(values), dtype=np.int64)
        ok = np.isfinite(values)
        return us[ok], values[ok] + 0.0  # -0.0 is 0.0

    def labels(self, us, tz=None) -> np.ndarray:
        """The starts of the periods that rows at ``us`` make, in order."""
        import pandas as pd

        distinct = np.unique(us)
        if not self.freq:
            return distinct
        index = pd.DatetimeIndex(distinct.astype("datetime64[us]"))
        index = index if tz is None else index.tz_localize("UTC").tz_convert(tz)
        got = self._resample(pd.Series(0.0, index=index), "last").index
        return clock.to_us(got).astype(np.int64)

    def first_whole(self, us, start: int, tz=None) -> int:
        """The position, in the sorted times ``us``, of the first row of the first period that has no row before
        ``start``; ``len(us)`` if there is none."""
        import pandas as pd

        i = int(np.searchsorted(us, start))
        if not self.freq or i in (0, len(us)):
            return i
        index = pd.DatetimeIndex(us.astype("datetime64[us]"))
        index = index if tz is None else index.tz_localize("UTC").tz_convert(tz)
        firsts = self._resample(pd.Series(np.arange(len(us), dtype=float), index=index), "min").dropna().to_numpy()
        k = int(np.searchsorted(firsts, i))
        return int(firsts[k]) if k < len(firsts) else len(us)


# ----------------------------------------------------------------------------- the multipliers
class _Multipliers:
    """Design 0027 §4.6: ``DRAWS`` standard normals per block of the grid, from a generator keyed by the dataset's
    seed and the block's start. A block's numbers depend on nothing else, so a longer grid changes none of them.
    A process keeps the ones it has made, up to ``_CACHED`` blocks."""

    def __init__(self, seed: int):
        self.seed = seed
        self.at: dict = {}
        self.made = None
        self.lock = threading.Lock()

    def draw(self, start: int, out) -> None:
        key = np.array([self.seed, int(start) & 0xFFFF_FFFF_FFFF_FFFF], dtype=np.uint64)
        np.random.Generator(np.random.Philox(key=key)).standard_normal(dtype=np.float32, out=out)

    def _fill(self, starts, out) -> None:
        """Draw each start's row, on every core when there are many: a row depends on nothing but its start."""
        def some(k):
            for j in range(k, min(k + 64, len(starts))):
                self.draw(starts[j], out[j])
        if len(starts) <= 256 or (os.cpu_count() or 1) < 2:
            for k in range(0, len(starts), 64):
                some(k)
            return
        with ThreadPoolExecutor(min(8, os.cpu_count())) as pool:
            list(pool.map(some, range(0, len(starts), 64)))

    def rows(self, starts) -> np.ndarray:
        """One row of draws per block start."""
        from .sums import aligned

        starts = [int(s) for s in starts]
        with self.lock:
            new = [s for s in starts if s not in self.at][:_CACHED - len(self.at)]
            if new:
                have, need = len(self.at), len(self.at) + len(new)
                if self.made is None or need > len(self.made):
                    more = aligned((min(max(need, 2 * have), _CACHED), DRAWS), np.float32)
                    if have:
                        more[:have] = self.made[:have]
                    self.made = more
                self._fill(new, self.made[have:need])
                self.at.update(zip(new, range(have, need)))
            at = np.array([self.at.get(s, -1) for s in starts], dtype=np.int64)
            kept = at >= 0
            if kept.all():
                if len(at) and at[-1] - at[0] == len(at) - 1 and (np.diff(at) == 1).all():
                    return self.made[at[0]:at[-1] + 1]
                return self.made[at]
            out = aligned((len(starts), DRAWS), np.float32)  # more periods than are kept: the rest is drawn each time
            rest = np.flatnonzero(~kept)
            if kept.any():
                out[kept] = self.made[at[kept]]
                drawn = aligned((len(rest), DRAWS), np.float32)
                self._fill([starts[j] for j in rest], drawn)
                out[rest] = drawn
            else:
                self._fill(starts, out)
            return out


_MULTIPLIERS: dict = {}


def _multipliers(seed: int) -> _Multipliers:
    got = _MULTIPLIERS.get(seed)
    if got is None:
        got = _Multipliers(seed)
    else:
        del _MULTIPLIERS[seed]
    _MULTIPLIERS[seed] = got  # the last used is last
    return got


def _forget_multipliers() -> None:
    """Keep the datasets used last, while together they are no more than one may have: 40 KB for each block."""
    while len(_MULTIPLIERS) > 1 and sum(len(m.at) for m in list(_MULTIPLIERS.values())) > _CACHED:
        _MULTIPLIERS.pop(next(iter(_MULTIPLIERS)), None)


def _block_starts(us, block: int, grid, first: int) -> np.ndarray:
    """The start of each period's block: blocks of ``block`` periods of the grid, counted from the first period the
    dataset was tracked from."""
    if block <= 1:
        return us
    p0 = int(np.searchsorted(grid, first))
    p = np.searchsorted(grid, us, side="right") - 1
    k = p0 + (p - p0) // block * block
    step = int(grid[1] - grid[0]) if len(grid) > 1 else 1  # a block that starts before the grid
    return np.where(k >= 0, grid[np.maximum(k, 0)], grid[0] + k * step)


def _maxima(trials, seed: int, block: int, grid=None, first: int = 0) -> np.ndarray:
    """A run's own null maxima: over its trials (``(period starts, returns)`` of each), the largest projection in
    each draw."""
    from .overfitting import _grid_projections, _moments

    out = np.full(DRAWS, -np.inf, dtype=np.float32)
    mult = _multipliers(seed)
    for a in range(0, len(trials), _COLUMNS):
        part = trials[a:a + _COLUMNS]
        keys = [_block_starts(us, block, grid, first) for us, _ in part]
        starts = np.unique(np.concatenate(keys))
        Z = np.zeros((len(starts), len(part)))
        for n, (key, (_, r)) in enumerate(zip(keys, part)):
            mean, sd = _moments(r[:, None])
            z = (r - mean[0]) / (sd[0] * math.sqrt(len(r) * (len(r) - 1)))
            if block <= 1:
                Z[np.searchsorted(starts, key), n] = z
            else:
                np.add.at(Z[:, n], np.searchsorted(starts, key), z)
        np.maximum(out, _grid_projections(Z, starts, mult.rows, _CACHED).max(axis=0), out=out)
    _forget_multipliers()
    return out


# ----------------------------------------------------------------------------- trials
_ROW = np.dtype([("program", "<u8"), ("key", "u1", 32), ("returns", "u1", 32), ("sharpe", "<f8"), ("skew", "<f8"),
                 ("kurtosis", "<f8"), ("periods", "<i4"), ("trades", "<i4"), ("counted", "?"), ("failed", "?")])


def _row(fp, key, returns=None, trades: int = 0, failed: bool = False):
    """One trial's record. ``returns``: its ``(period starts, returns)`` on the grid, None when it has none (a signal
    without a score, a setting that failed). It is counted when it has a Sharpe ratio: at least two periods, and not
    flat."""
    from .overfitting import _moments, _skew_kurt

    row = np.zeros((), dtype=_ROW)
    row["sharpe"] = row["skew"] = row["kurtosis"] = np.nan
    row["program"] = 0 if fp is None else fp
    if key is not None:
        row["key"] = np.frombuffer(key, dtype=np.uint8)
    row["trades"], row["failed"] = trades, failed
    if returns is not None:
        r = returns[1]
        row["periods"] = len(r)
        if len(r) != 1 or not r.any():  # a single return has few likely values: its hash would give it away
            row["returns"] = np.frombuffer(hashlib.sha256(r.astype("<f8").tobytes()).digest(), dtype=np.uint8)
        if len(r) > 1:
            mean, sd = _moments(r[:, None])
            if sd[0] > 0:
                row["sharpe"], row["counted"] = mean[0] / sd[0], True
                row["skew"], row["kurtosis"] = _skew_kurt(r)
    return row


def _number(x):
    x = float(x)
    return x if math.isfinite(x) else None


def _inline(row) -> dict:
    return {"program": f"{int(row['program']):016x}", "key": row["key"].tobytes().hex(),
            "returns": row["returns"].tobytes().hex(), "sharpe": _number(row["sharpe"]), "skew": _number(row["skew"]),
            "kurtosis": _number(row["kurtosis"]), "periods": int(row["periods"]), "trades": int(row["trades"]),
            "counted": bool(row["counted"])}


def _outline(d: dict):
    row = np.zeros((), dtype=_ROW)
    row["program"] = int(d["program"], 16)
    for k in ("key", "returns"):
        row[k] = np.frombuffer(bytes.fromhex(d[k]), dtype=np.uint8)
    for k in ("sharpe", "skew", "kurtosis"):
        row[k] = np.nan if d[k] is None else d[k]
    for k in ("periods", "trades", "counted"):
        row[k] = d[k]
    return row


# ----------------------------------------------------------------------------- the sidecar directory
def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _replace(path: str, data: bytes) -> None:
    """Write a whole file at once: a reader sees the old one or the new one."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    _rename(tmp, path)


def _rename(old: str, new: str) -> None:
    """``os.replace``; on Windows, tried for a second while another program (a virus scanner, a backup) has the file."""
    for wait in (0.02, 0.05, 0.1, 0.2, 0.3, 0.4) if os.name == "nt" else ():
        try:
            os.replace(old, new)
            return
        except PermissionError:
            time.sleep(wait)
    os.replace(old, new)


def _pool_file(pool: str) -> str:
    """The pool's file: its name, made safe, with a hash when that changed it."""
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", pool)[:60]
    return (safe if safe == pool else f"{safe}-{_sha(pool.encode())[:8]}") + ".f32"


class _Store:
    """The files of one sidecar directory. Everything that writes holds its lock."""

    def __init__(self, path: str):
        self.dir = path
        self.manifest_path = os.path.join(path, "manifest.json")
        self.pending_path = self.manifest_path + NEXT  # a new one, until its line is written
        self.broken: list = []  # the last ``read``'s signs that lines are gone or can't be read, acknowledged or not
        self.extra: list = []  # and the files that no line names
        self.lines_path = os.path.join(path, "ledger.jsonl")
        self.last_path = os.path.join(path, "ledger-last.json")  # before ledger.jsonl by name: copied first
        self.held = threading.local()
        self._mark = None  # the manifest last seen on disk, and the file's time and size
        self._runs: dict = {}  # a run's rows, once read: file name -> (sha256, rows, errors)

    def __getstate__(self) -> str:
        return self.dir

    def __setstate__(self, path: str) -> None:
        self.__init__(path)

    @contextlib.contextmanager
    def lock(self):
        """One writer at a time, across processes and threads. The operating system drops the lock with the process."""
        if getattr(self.held, "depth", 0):
            yield
            return
        with open(os.path.join(self.dir, ".lock"), "a+b") as f:
            if os.name == "nt":
                import msvcrt
                while True:
                    try:
                        f.seek(0)
                        msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)  # tries for ten seconds, then raises
                        break
                    except OSError:
                        continue
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            self.held.depth = 1
            try:
                yield
            finally:
                self.held.depth = 0
                if os.name == "nt":
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)

    @contextlib.contextmanager
    def _reading(self):
        """The lock, so no line is half written (True); without it where the directory can't be written (False)."""
        try:
            ctx = self.lock()
            ctx.__enter__()
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            ctx.__exit__(None, None, None)

    # --- the manifest ---------------------------------------------------------------------
    def _manifest_bytes(self) -> bytes | None:
        """The manifest as the ledger has it. A new one waits in ``manifest.json.next`` while its line is written, and
        then replaces the old one; if that last step didn't happen (a crash, a file in use), it is done here."""
        if os.path.exists(self.pending_path):
            with self._reading():
                data = _contents(self.pending_path)
                if data is not None and _sha(data) == self._recorded_manifest():
                    with contextlib.suppress(OSError):
                        _rename(self.pending_path, self.manifest_path)
                    return data
        return _contents(self.manifest_path)

    def _file(self, name: str, sha: str | None) -> bytes | None:
        """A file as the ledger has it: ``sha`` is its recorded hash. As for the manifest, one whose last step didn't
        happen is still under its other name, and that step is done here."""
        path = os.path.join(self.dir, *name.split("/"))
        data = _contents(path)
        if sha is not None and (data is None or _sha(data) != sha):
            waiting = _contents(path + NEXT)
            if waiting is not None and _sha(waiting) == sha:
                with contextlib.suppress(OSError):
                    _rename(path + NEXT, path)
                return waiting
            data = _contents(path)  # a writer may have moved it in between
        return data

    def _recorded_manifest(self) -> str | None:
        """The sha256 of the manifest that the ledger's last word on it names."""
        for piece in reversed(self._raw().split(b"\n")):
            line = _parse(piece)
            if line is not None and "manifest" in line:
                return line["manifest"]
        return None

    def manifest(self) -> dict | None:
        data = self._manifest_bytes()
        if data is None:
            return None
        try:
            m = json.loads(data)
        except ValueError as e:
            raise ValueError(f"{self._name('manifest.json')} is damaged: {e}") from None
        if m.get("format") != FORMAT:
            raise ValueError(f"{self._name('manifest.json')} is in format {m.get('format')}; this Weir reads format "
                             f"{FORMAT}")
        return m

    def manifest_if_changed(self, manifest) -> dict | None:
        """The manifest on disk if it isn't ``manifest``, else None. Its time and size say when to read it again."""
        if os.path.exists(self.pending_path):
            now = self.manifest()
            return None if now == manifest else now
        try:
            st = os.stat(self.manifest_path)
        except FileNotFoundError:
            return None
        mark = (st.st_mtime_ns, st.st_size, st.st_ino)
        if self._mark is None or self._mark[0] != mark:
            self._mark = (mark, self.manifest())
        return None if self._mark[1] == manifest else self._mark[1]

    def _name(self, file: str) -> str:
        return f"{os.path.basename(self.dir)}/{file}"

    @staticmethod
    def text(manifest: dict) -> bytes:
        return (json.dumps(manifest, indent=1, ensure_ascii=False) + "\n").encode()

    # --- the ledger's lines ---------------------------------------------------------------
    def _raw(self) -> bytes:
        try:
            with open(self.lines_path, "rb") as f:
                return f.read()
        except FileNotFoundError:
            return b""

    def _cut(self, ids: dict, data: bytes | None) -> str | None:
        """What ``ledger-last.json`` says is wrong with the lines, or None. ``ids``: each line's number and sha256 (the
        last one alone will do). ``data``: the file, read before the lines, since a run may be written in between. It
        is written after each line, so it can be behind (a process that died in between, a file in use), which is no
        sign of anything; it is never ahead. It is made before the first line, so it is never missing either."""
        if data is None:
            return "ledger-last.json is missing, so lines may have been cut from the ledger's end"
        try:
            said = json.loads(data)
            n, sha = int(said["line"]), said["sha256"]
        except (ValueError, KeyError, TypeError):
            return "ledger-last.json is damaged, so lines may have been cut from the ledger's end"
        top = max(ids, default=0)
        if n > top:
            return f"the ledger ends at line {top}, and had {n}: lines were cut from its end"
        if ids.get(n, sha) not in (None, sha):  # None: a line that can't be read, which is said of it already
            return f"the ledger's line {n} isn't the one that was written: lines were cut from its end and others added"
        return None

    def _note_last(self, n: int, sha: str) -> None:
        _replace(self.last_path, json.dumps({"line": n, "sha256": sha}).encode() + b"\n")

    def _tail(self) -> tuple:
        """``(the last whole line, or b"", the size up to its end, the bytes torn off after it)``."""
        try:
            size = os.path.getsize(self.lines_path)
        except FileNotFoundError:
            return b"", 0, 0
        with open(self.lines_path, "rb") as f:
            step, data = 1 << 16, b""
            while len(data) < size:
                n = min(size, len(data) + step)
                f.seek(size - n)
                data = f.read(n)
                end = data.rfind(b"\n")
                start = data.rfind(b"\n", 0, max(end, 0))
                if start >= 0:
                    break
                step *= 4
        end = data.rfind(b"\n")
        if end < 0:
            return b"", 0, size
        start = data.rfind(b"\n", 0, end)
        return data[start + 1:end], size - (len(data) - end - 1), len(data) - end - 1

    def read(self) -> tuple:
        """``(lines, problems)``: every line that can be read, and what is wrong with the files, as text. Without the
        lock, a run may be written meanwhile: then a problem is one only if a second look at the same lines has it."""
        before = None
        for wait in range(READS_AGAIN):
            with self._reading() as alone:
                raw, lines, problems = self._read()
            if alone or not problems or before == (raw, problems):
                break
            before = raw, list(problems)
            time.sleep(0.002 * (wait + 1))
        return lines, problems

    def _read(self) -> tuple:
        with self._reading():
            last = _contents(self.last_path)  # these before the lines, which are written before them
            names = {f"{d}/{n}" for d, end in (("runs", ".npz"), ("maxima", ".f32")) for n in self._listing(d)
                     if n.endswith(end)}
            raw = self._raw()
            ids = {}
            for n, piece in enumerate(raw.split(b"\n")[:-1], 1):
                line = _parse(piece)
                if line is not None:  # one that can't be read is said below
                    ids[line["id"]] = _sha(piece)
                else:
                    ids.setdefault(n, None)
            manifest = self._manifest_bytes()
            manifest = None if manifest is None else _sha(manifest)
            # a manifest is written after the first line, so with one there were lines
            cut = self._cut(ids, last) if ids or last is not None or manifest is not None else None
        whole, _, torn = raw.rpartition(b"\n")
        pieces = whole.split(b"\n") if whole else []
        lines, problems, broken = [], [], []
        prev, at, said, held = "", 0, None, {}
        for n, piece in enumerate(pieces, 1):
            line = _parse(piece)
            if line is None:
                broken.append(f"the ledger's line {n} was edited or damaged")
                problems.append(broken[-1])
            else:
                if line.get("prev") != prev:
                    broken.append(f"the ledger's line {n} doesn't follow line {n - 1}: lines were edited, removed "
                                  "or reordered" if n > 1 else "the ledger's first lines are missing")
                    problems.append(broken[-1])
                problems += line.get("problems", ())
                broken += line.get("broken", ())
                names.discard(line.get("runs"))
                for name in line.get("extra", ()):
                    names.discard(name)
                if line.get("kind") == "acknowledge" and line.get("ledger") == _sha(raw[:at]):
                    problems = []  # seen, and nothing before it has changed since
                said = line.get("manifest", said)
                held = line.get("maxima", {})
                line["n"] = n
                lines.append(line)
            prev, at = _sha(piece), at + len(piece) + 1
        if cut is not None:
            broken.append(cut)
            problems.append(cut)
        if torn:
            problems.append(f"the ledger's last line was cut off ({len(torn)} bytes) and is left out")
        if manifest != said:
            problems.append("the manifest isn't the one the ledger recorded")
        with self._reading():
            for n in sorted(held):
                names.discard(f"maxima/{n}")
                data = self._file(f"maxima/{n}", held[n])
                if (None if data is None else _sha(data)) != held[n]:  # edited, or the lines of later runs are gone
                    broken.append(f"the pooled maxima in maxima/{n} aren't the ones the ledger recorded")
                    problems.append(broken[-1])
        self.extra = sorted(names)
        if names:
            broken.append(f"no line of the ledger names {self.extra[0]}"
                          + (f" and {len(names) - 1} more" if len(names) > 1 else "") + ": lines were removed")
            problems.append(broken[-1])
        self.broken = broken
        return raw, lines, problems

    def _listing(self, folder: str) -> list:
        try:
            return os.listdir(os.path.join(self.dir, folder))
        except FileNotFoundError:
            return []

    def _sha_of(self, name: str) -> str | None:
        try:
            with open(os.path.join(self.dir, *name.split("/")), "rb") as f:
                return _sha(f.read())
        except FileNotFoundError:
            return None

    def append(self, line: dict, *, rows=None, maxima=None, manifest=None, files=None) -> dict:
        """Write one line, and first the files it speaks of: ``rows`` (a sweep's, ``(rows, errors, settings)``), then
        ``maxima`` (``{pool: a run's own maxima}``, pooled here), then ``files`` (name -> bytes), then ``manifest``, a
        new one. They are written under other names, and take their places after the line, so a run that is cut short
        before its line changes nothing. If a write fails, they are removed and the error is raised. Once the line is written, nothing raises: the run is
        recorded, so its result must be given."""
        made: list = []
        staged: list = []

        def put(name: str, data: bytes, now: bool = False) -> str:
            path = os.path.join(self.dir, *name.split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            if now:  # a program's text: the same program has the same one
                if not os.path.exists(path):
                    made.append(path)
                    _replace(path, data)
                return _sha(data)
            made.append(path + NEXT)
            staged.append(path)
            with open(path + NEXT, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            return _sha(data)

        with self.lock():
            last, size, torn = self._tail()
            before = _parse(last)
            if before is None:  # none yet, or edited (its reader says so): the numbering still goes on
                before = {"id": self._raw()[:size].count(b"\n"), "maxima": self._held_now()} if last else {}
            problems, broken = [], []
            if torn:
                problems.append(f"the ledger's line {before.get('id', 0) + 1} was cut off ({torn} bytes) and was "
                                "dropped")
            n = before.get("id", 0) + 1
            cut = self._cut({n - 1: "" if not last else None if _parse(last) is None else _sha(last)},
                            _contents(self.last_path))
            if cut is not None:  # said here, before this line's number takes its place
                broken.append(cut)
            line = {"id": n, "time": _now(), **line}
            line["weir"] = _version()
            held = {**before.get("maxima", {}), **line.get("maxima", {})}  # every pool's file, by its hash
            try:
                if rows is not None:
                    name = f"runs/{n:06d}.npz"
                    if os.path.exists(os.path.join(self.dir, *name.split("/"))):
                        broken.append(f"{name} was there before the ledger's line {n}: lines were removed")
                    line["runs"], line["runs_sha256"] = name, put(name, _pack(*rows))
                for pool, own in (maxima or {}).items():
                    file = _pool_file(pool)
                    pooled, sha = self._pooled(file, held.get(file))
                    if sha != held.get(file):  # said here, before this line vouches for the file
                        broken.append(f"the pooled maxima in maxima/{file} weren't the ones the ledger recorded")
                    now = np.maximum(pooled, own).astype("<f4").tobytes()
                    held[file] = sha if sha is not None and _sha(now) == sha else put(f"maxima/{file}", now)
                for name, data in (files or {}).items():
                    put(name, data, now=True)
                if manifest is not None:
                    line["manifest"] = put("manifest.json", self.text(manifest))
                problems += broken
                if problems:
                    line["problems"] = problems
                if broken:
                    line["broken"] = [*line.get("broken", ()), *broken]
                line["maxima"] = held
                line["prev"] = _sha(last) if last else ""
                text = _seal(line)
                fd = os.open(self.lines_path, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o666)
                try:
                    if torn:
                        os.ftruncate(fd, size)
                    os.lseek(fd, size, os.SEEK_SET)
                    try:
                        if os.write(fd, text) != len(text):
                            raise OSError(28, "the line was only partly written (is the disk full?)")
                        os.fsync(fd)
                    except BaseException:
                        os.ftruncate(fd, size)
                        raise
                finally:
                    os.close(fd)
            except BaseException as e:
                for path in made:
                    with contextlib.suppress(OSError):
                        os.remove(path)
                if isinstance(e, OSError):
                    raise OSError(e.errno, f"the ledger in {os.path.basename(self.dir)} couldn't be written, so "
                                           f"nothing is returned: {e.strerror or e}") from e
                raise
            with contextlib.suppress(OSError):  # then it is a line behind, until the next one
                self._note_last(n, _sha(text[:-1]))
            for path in staged:
                with contextlib.suppress(OSError):  # ``_file`` and ``_manifest_bytes`` read the new one, and try again
                    _rename(path + NEXT, path)
        for p in problems if line["kind"] != "acknowledge" else ():
            _warn(f"W0926: {p}; {_ACK}")
        return line

    def _held_now(self) -> dict:
        return {n: self._sha_of(f"maxima/{n}") for n in sorted(self._listing("maxima")) if n.endswith(".f32")}

    def _pooled(self, file: str, sha: str | None = None) -> tuple:
        """``(the pooled maxima, the file's sha256)``; nothing pooled yet, or a file of another size, is -inf."""
        data = self._file(f"maxima/{file}", sha)
        if data is None:
            return np.full(DRAWS, -np.inf, dtype=np.float32), None
        if len(data) != 4 * DRAWS:
            return np.full(DRAWS, -np.inf, dtype=np.float32), _sha(data)
        return np.frombuffer(data, dtype="<f4").astype(np.float32), _sha(data)

    # --- a run's trials -------------------------------------------------------------------
    def trials(self, line: dict) -> tuple:
        """``(rows, errors, problem)`` of one line: its trials' records, and each one's error or None."""
        if "trial" in line or "trials" in line:
            rows = np.array([_outline(d) for d in line.get("trials", [line.get("trial")])], dtype=_ROW)
            return rows, [None] * len(rows), None
        if "runs" not in line:
            return np.zeros(0, dtype=_ROW), [], None
        data = self._file(line["runs"], line["runs_sha256"]) or b""
        if _sha(data) != line["runs_sha256"]:
            return np.zeros(0, dtype=_ROW), [], (f"{line['runs']} {'was edited' if data else 'is missing'}: the "
                                                 f"trials of the ledger's line {line['n']} are left out")
        got = self._runs.get(line["runs"])
        if got is None or got[0] != line["runs_sha256"]:
            with np.load(io.BytesIO(data), allow_pickle=False) as z:
                errors = [e or None for e in z["errors"].tolist()]
                got = self._runs[line["runs"]] = (line["runs_sha256"], z["rows"], errors)
        return got[1], got[2], None


def _contents(path: str) -> bytes | None:
    """The file's bytes, or None without one. On Windows a file that is being replaced can't be opened for a moment."""
    for wait in (0.01, 0.02, 0.05, 0.1, 0.2, None):
        try:
            with open(path, "rb") as f:
                return f.read()
        except FileNotFoundError:
            return None
        except PermissionError:
            if wait is None or os.name != "nt":
                raise
            time.sleep(wait)


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _version() -> str:
    from . import __version__
    return __version__


_SEAL = b',"sha256":"'


def _seal(line: dict) -> bytes:
    """A line's bytes: its JSON, its own sha256 as the last field, and the newline."""
    body = json.dumps(line, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    return body[:-1] + _SEAL + _sha(body).encode() + b'"}\n'


def _parse(piece: bytes) -> dict | None:
    """A line as a dict, or None if it isn't as it was written."""
    cut = piece.rfind(_SEAL)
    if cut < 0 or piece[cut + len(_SEAL):] != _sha(piece[:cut] + b"}").encode() + b'"}':
        return None
    try:
        got = json.loads(piece)
    except ValueError:
        return None
    return got if isinstance(got, dict) else None


def _pack(rows, errors, settings) -> bytes:
    """A sweep's file: its trials' records, their errors, and the parameter table (values as JSON text)."""
    names = list(dict.fromkeys(k for s in settings for k in s))

    def text(v) -> str:
        v = v.item() if isinstance(v, np.generic) else v
        v = _no_folders(v) if isinstance(v, str) else v
        got = json.dumps(v if isinstance(v, (bool, int, float, str, type(None))) else f"<{type(v).__name__}>")
        return got if len(got) <= 200 else got[:197] + "..."

    table = np.array([[text(s[k]) if k in s else "" for k in names] for s in settings], dtype=np.str_)
    out = io.BytesIO()
    np.savez_compressed(out, rows=rows, errors=np.array([_said(e) for e in errors], dtype=np.str_),
                        parameters=np.array([str(n) for n in names], dtype=np.str_), settings=table)
    return out.getvalue()


# the folders of an absolute path: file:///a/b/, /a/b/, C:\a\b\ or \\server\share\, and not those of a web address
_PATHS = re.compile(r"""file:/+(?:[^\\/\n'\":,;()]+[\\/])*"""
                    r"""|(?<![\w./\\])(?<!:(?=//))(?:[A-Za-z]:)?[\\/]{1,2}(?:[^\\/\n'\":,;()]+[\\/])+""")


_RELATIVE = re.compile(r"(?<![\w:/\\.~-])(?:[\w.~-]+[\\/])+(?=[\w.-]*\.[A-Za-z]\w{0,4}\b)")  # a/b/ of a/b/c.csv
_FROM_ROOT = re.compile(r"\s*(?:file:|~|\.{1,2}[\\/]|[\\/]|[A-Za-z]:[\\/])")
_FILE = re.compile(r"[^\\/]*\.[A-Za-z]\w{0,4}\s*$")
_QUOTED = re.compile(r"'([^'\n]*)'|\"([^\"\n]*)\"")


def _no_folders(text: str) -> str:
    """A setting or a message without the folders of any path in it (design 0027, D2). A text that is a path (it starts
    like one, or it has slashes and ends in a file name) is cut to its last part, whatever its folders are called."""
    last = re.split(r"[\\/]", text.rstrip("\\/ "))[-1]
    if _FROM_ROOT.match(text) or ("://" not in text and _FILE.fullmatch(last) and last != text.strip()):
        return last
    return _RELATIVE.sub("", _PATHS.sub("", text))


def _said(error) -> str:
    """A setting's error as the file keeps it: its first line (a Weir report's next lines quote the source)."""
    lines = [x.strip() for x in (error or "").split("\n") if x.strip()]
    text = " ".join(lines[:2]) if lines and lines[0].endswith(":") else "".join(lines[:1])
    text = _QUOTED.sub(lambda m: m[0][0] + _no_folders(m[0][1:-1]) + m[0][0], text)  # as Python quotes a file's name
    return _RELATIVE.sub("", _PATHS.sub("", text))[:300]


# ----------------------------------------------------------------------------- the dataset
def _who(who) -> str:
    who = who if who is not None else os.environ.get("WEIR_WHO")
    if not isinstance(who, str) or not who.strip():
        raise ValueError("say who is doing this: who=\"...\", or the environment variable WEIR_WHO (any name, handle "
                         "or initials; it is written in the ledger)")
    return who


def dataset(path, *, track: bool = False, holdout=None, freq=_UNSET, periods=None, block=None, who=None, tag=None,
            loader=None, ledger_dir=None) -> "Dataset":
    """Open a data file, and with ``track=True`` keep a record of every
    backtest and sweep run on it (design 0027).

    ``path``: a Parquet file, a CSV file (its first column the
    timestamps), or any file with ``loader=``, a function from the path to a
    pandas, Polars or Arrow frame. The rows are one instrument's, indexed by
    time, or a long panel's, indexed by (timestamp, instrument).

    A ``loader=`` sees the whole file, the holdout included: a column it
    computes over all rows, such as a z-score or a back-adjusted price,
    carries the holdout into the rows before it, so compute each row from
    its own past, or in the program.

    ``track=True`` creates ``<path>.weir/`` next to the file, which holds the
    ledger. Once it exists, ``weir.dataset(path)`` is enough: every run on the
    dataset is recorded, and ``ds.ledger.stats()`` and ``sw.report()`` count
    every trial made on this data. While it is open, a plain frame of its rows
    is recorded too (``weir.ledger.recognise``). Without a ledger, the dataset
    is a plain loader and nothing is written. ``ledger_dir=`` puts the record
    in another directory, for data that can't be written next to. **Give it
    every time you open the file:** without it, Weir can't know of that
    ledger, and opens the file untracked, with the holdout's rows.

    ``holdout=``: a time from which every row, on every instrument, is locked
    away, now and as the file grows. No run and no frame of this dataset
    holds one until ``ds.unlock(program, reason=)``, which happens once and is
    recorded. Declare it at the start: a holdout is refused if a recorded run
    has read any of its rows. It can't be moved. Weir can't stop you from
    reading the file yourself; it makes sure no backtest or sweep does so by
    accident, or without a record.

    ``freq``, ``periods``: the period grid of the ledger's statistics, as
    ``stats()`` takes them (default ``"B"`` and 252; ``freq=None``: each row
    is a period). Beyond about 6,500 periods, each run takes longer to record,
    up to seconds. ``block``: periods per
    multiplier block, for returns that depend on their neighbours (default 1).
    They are fixed when tracking starts. ``who``: your name, handle or
    initials, written in the ledger when tracking starts or a holdout is
    declared (or set ``WEIR_WHO``). ``tag``: a label for the runs made through
    this object.

    Pass the dataset where a frame goes: ``strategy.backtest(ds)``,
    ``weir.sweep(make, ds, ...)``. Results are the same as on ``ds.frame()``,
    bit for bit."""
    path = os.fspath(path)
    name = os.path.basename(os.path.normpath(path))
    if tag is not None and (not isinstance(tag, str) or not tag):
        raise TypeError(f"tag= must be a non-empty string, not {tag!r}")
    side = os.path.join(os.fspath(ledger_dir), name + ".weir") if ledger_dir is not None else path + ".weir"
    store = _Store(side)
    manifest = store.manifest()
    if manifest is None and not track:
        given = [k for k, v in (("holdout", holdout), ("freq", None if freq is _UNSET else freq), ("periods", periods),
                                ("block", block),
                                ("who", who), ("tag", tag), ("ledger_dir", ledger_dir)) if v is not None]
        if given:
            raise ValueError(f"{given[0]}= is for a tracked dataset, and {name} isn't tracked: add track=True")
    read = _load if loader is None else loader
    load = _Load(read, path, name)
    rows = load()
    if not len(rows):
        raise ValueError(f"{name} has no rows")
    if manifest is None and not track:
        return Dataset._make(name, rows, None, None, None)
    start = None if holdout is None else _moment(holdout, "holdout=")
    if manifest is None:
        manifest = _declare(store, name, rows, "B" if freq is _UNSET else freq, 252 if periods is None else periods,
                            1 if block is None else block, _who(who), start)
        long = len(_Grid(manifest["freq"], _us(manifest["origin"])).labels(rows.us, _zone(rows))) // manifest["block"]
        if long > _CACHED:
            print(f"{name} has {long:,} periods, more than Weir keeps random numbers for ({_CACHED:,}), so each "
                  "recorded run draws the rest again, which can take seconds. A longer period (freq=\"D\") is faster")
        said = start is not None
    else:
        for k, v in (("freq", freq), ("periods", _UNSET if periods is None else periods),
                     ("block", _UNSET if block is None else block)):
            if v is not _UNSET and v != manifest[k]:
                raise ValueError(f"{name} is tracked with {k}={manifest[k]!r}, not {v!r}: it was fixed when tracking "
                                 f"started, on {manifest['time'][:10]}")
        manifest = _settle(store, manifest, rows)
        starts = [_us(h["start"]) for h in manifest["holdouts"]]
        said = start is not None and not starts
        if start is not None and starts and start not in starts:
            raise ValueError(f"{name}'s holdout starts at {_short(starts[-1])}, not {_short(start)}: it can't be moved")
        manifest = _reopen(store, manifest, name, _visible(rows, manifest), ledger_dir is not None)
        if said:
            manifest = _lock_away(store, manifest, name, rows, start, _who(who))
    ds = Dataset._make(name, _visible(rows, manifest), store, manifest, tag, read=load)
    _register(ds, rows)
    if said:
        print(ds)
    return ds


class _Load:
    """The file, read again: what ``unlock`` needs."""

    def __init__(self, read, path, name):
        self.read, self.path, self.name = read, path, name

    def __call__(self) -> _Rows:
        return _Rows.of(self.read(self.path), self.name)


# ----------------------------------------------------------------------------- the holdout
def _locked(manifest) -> dict | None:
    """The holdout that is locked now, if there is one."""
    last = manifest["holdouts"][-1] if manifest["holdouts"] else None
    return last if last is not None and last["state"] == "locked" else None


def _visible(rows, manifest) -> _Rows:
    """The rows a run may read: those before a locked holdout."""
    held = _locked(manifest)
    if held is None:
        return rows
    keep = rows.us < _us(held["start"])
    if not keep.any():
        raise ValueError(f"every row of {manifest['name']} is in its holdout, which starts at "
                         f"{_short(_us(held['start']))}")
    return rows.cut(keep)


def _hold(manifest, rows, start: int, declared: str | None = None) -> dict:
    """The manifest with the rows from ``start`` on locked away."""
    name = manifest["name"]
    held = rows.us >= start
    if held.all():
        raise ValueError(f"a holdout from {_short(start)} would hold every row of {name}, which starts at "
                         f"{_short(rows.first)}")
    away = rows.cut(held) if held.any() else None
    periods = 0
    if away is not None:
        grid, us, tz = _Grid(manifest["freq"], _us(manifest["origin"])), np.unique(rows.us), _zone(rows)
        at = grid.first_whole(us, start, tz)
        periods = len(grid.labels(us[at:], tz)) if at < len(us) else 0
    entry = {"start": _iso(start), "state": "locked", "declared": declared or _now(), "rows": int(held.sum()),
             "to": None if away is None else _iso(away.last), "periods": periods,
             "fingerprint": None if away is None else away.told()}
    seen = rows.cut(~held)
    manifest = {**manifest, "holdouts": [*manifest["holdouts"], entry], "to": _iso(rows.last),
                "rows": {"visible": len(seen), "holdout": entry["rows"]},
                "fingerprints": {"visible": seen.told(), "holdout": entry["fingerprint"],  # one of all the rows would
                                 "all": None if away is not None and entry["fingerprint"] is None else rows.told()},
                "sample": _marked(seen, manifest["id"], manifest.get("sample"))}  # give a short holdout away
    return manifest


def _last_read(lines) -> int | None:
    """The time of the last row that a recorded run read."""
    return max((_us(x["to"]) for x in lines if x["kind"] in READS), default=None)


def _lock_away(store, manifest, name, rows, start: int, who: str) -> dict:
    """Declare a holdout on a dataset that is tracked already: only on rows that no recorded run has read (D6)."""
    with store.lock():
        now = store.manifest()
        if len(now["holdouts"]) != len(manifest["holdouts"]):
            raise ValueError(f"another process has just changed {name}'s holdout: open the dataset again")
        lines = store.read()[0]
        last = _last_read(lines)
        gone = store.broken + [p for p in (store.trials(x)[2] for x in lines) if p]
        if gone:
            raise ValueError(f"a holdout is refused: {gone[0]}, so what was read of {name} isn't known. Restore "
                             f"{os.path.basename(store.dir)} from a backup or from git first")
        if last is not None and start <= last:
            raise ValueError(f"a holdout from {_short(start)} is refused: a recorded run has read {name} up to "
                             f"{_short(last)}, so those rows are not unseen. It can start after that row")
        manifest = _hold(manifest, rows, start)
        seen = _visible(rows, manifest)
        store.append({"kind": "declare", "who": who, **_about(seen, manifest["fingerprints"]["visible"]),
                      "holdout": manifest["holdouts"][-1]}, manifest=manifest)
    return manifest


def _spend(manifest, time: str, last: str) -> dict:
    """The manifest once its holdout has been unlocked."""
    spent = {**manifest["holdouts"][-1], "state": "spent", "unlocked": time, "last": last}
    return {**manifest, "holdouts": [*manifest["holdouts"][:-1], spent]}


def _settle(store, manifest, rows=None) -> dict:
    """The manifest with every holdout the ledger declares and every unlock it records, should ``manifest`` have
    missed one (an older copy of the file was put back): what is locked stays locked, and a look stays the only one."""
    before = manifest
    for line in store.read()[0]:
        entry = line.get("holdout")
        starts = [h["start"] for h in manifest["holdouts"]]
        if line["kind"] == "declare" and entry is not None and entry["start"] not in starts:
            whole = None
            if rows is not None:
                with contextlib.suppress(ValueError):
                    whole = _hold(manifest, rows, _us(entry["start"]), entry["declared"])
            if whole is None or _sha(store.text(whole)) != line.get("manifest"):  # the file has changed since
                whole = {**manifest, "holdouts": [*manifest["holdouts"], entry]}
            manifest = whole
        elif line["kind"] == "unlock" and _locked(manifest) and starts[-1] == entry["start"]:
            manifest = _spend(manifest, line["time"], line["to"])
    if manifest is not before:
        with store.lock(), contextlib.suppress(OSError):
            _replace(store.manifest_path, store.text(manifest))
    return manifest


def _power(entry, periods: int) -> str:
    """The smallest Sharpe ratio a holdout can tell from zero (Lo 2002, normal returns; §4.4)."""
    n = entry["periods"]
    if not n:
        return "no rows yet"
    return (f"with {n:,} holdout period{'' if n == 1 else 's'}, an annualised Sharpe ratio below about "
            f"{1.96 * math.sqrt(periods / n):.2f} can't be told from zero at 95%")


def _declare(store, name, rows, freq, periods, block, who, start=None) -> dict:
    """Start tracking: the directory, the manifest and the ledger's first line."""
    import pandas as pd

    if freq is not None:
        try:
            off = pd.tseries.frequencies.to_offset(freq)
        except ValueError:
            off = None
            with contextlib.suppress(ValueError, AttributeError):  # "BH", which pandas 3 doesn't know
                off = pd.tseries.frequencies.to_offset(freq.lower())
            if not isinstance(off, pd.offsets.BusinessHour):
                raise ValueError(f"freq= must be a pandas frequency such as \"D\", as stats() takes it, or None, not "
                                 f"{freq!r}") from None
        if isinstance(off, pd.offsets.BusinessHour):  # its bins begin where the rows do, whatever they count from
            raise ValueError(f"freq={freq!r} counts business hours, and those periods would differ between the data "
                             "and a part of it. Use hours (\"h\") or business days (\"B\")")
        if not isinstance(freq, str):
            raise TypeError(f"freq= must be a string such as \"D\", not {freq!r}")
    for what, v in (("periods", periods), ("block", block)):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1:
            raise ValueError(f"{what}= must be a whole number of at least 1, not {v!r}")
    os.makedirs(store.dir, exist_ok=True)
    with store.lock():
        with open(os.path.join(store.dir, ".gitattributes"), "wb") as f:
            f.write(b"* -text\n")  # git on Windows would change the files' line ends, and so their hashes
        if store.manifest() is not None:
            raise ValueError(f"another process has just started tracking {name}: open the dataset again")
        lines = store.read()[0]
        if [x["kind"] for x in lines] not in ([], ["declare"]) or store.broken:
            raise ValueError(f"{store._name('ledger.jsonl')} has records but no manifest.json beside it: put it back, "
                             "or move the directory away to start a new ledger")
        store._note_last(0, "")  # before there is a line to miss
        if os.path.exists(store.lines_path):  # a declaration cut short, in its line or before its manifest: again
            os.remove(store.lines_path)
        tz = _zone(rows)
        origin = _start_of_day(rows.first, tz)
        fp = rows.told()
        manifest = {
            "format": FORMAT, "weir": _version(), "time": _now(), "name": name, "id": secrets.token_hex(8),
            "seed": f"{secrets.randbits(64):016x}", "freq": freq, "periods": int(periods), "block": int(block),
            "origin": _iso(origin), "first": _iso(_Grid(freq, origin).labels(rows.us[rows.us < rows.first + 1], tz)[0]),
            "from": _iso(rows.first), "to": _iso(rows.last), "rows": {"visible": len(rows)},
            "fingerprints": {"visible": fp, "holdout": None, "all": fp},
            "holdouts": [],
        }
        manifest["sample"] = _marked(rows, manifest["id"])
        if start is not None:
            manifest = _hold(manifest, rows, start)
        seen = _visible(rows, manifest)
        store.append({"kind": "declare", "who": who, **_about(seen, manifest["fingerprints"]["visible"]),
                      **({} if start is None else {"holdout": manifest["holdouts"][-1]})}, manifest=manifest)
    return manifest


def _zone(rows):
    import pandas as pd

    if not isinstance(rows.frame, pd.DataFrame):
        return None
    index = rows.frame.index
    return getattr(clock.time_index(index.levels[0] if isinstance(index, pd.MultiIndex) else index), "tz", None)


def _start_of_day(us: int, tz) -> int:
    import pandas as pd

    from .relative import _day_start

    t = pd.Timestamp(int(us), unit="us", tz="UTC")
    if tz is None:
        return int(clock.scalar_us(t.tz_localize(None).normalize()))
    return int(clock.scalar_us(_day_start(t.tz_convert(tz).tz_localize(None).normalize(), tz)))  # clocks may skip it


def _about(rows, fp: str | None) -> dict:
    """What a line says of the rows it speaks of: their fingerprint (``told``), their number and their time range."""
    return {"data": fp, "rows": len(rows), "from": _iso(rows.first), "to": _iso(rows.last)}


def _spaced(rows) -> np.ndarray:
    """The positions of up to ``SAMPLED`` rows, evenly spaced in time."""
    order = np.argsort(rows.us, kind="stable")
    return order[np.unique(np.linspace(0, len(order) - 1, min(SAMPLED, len(order))).astype(np.int64))]


def _marked(rows, salt: str, old: dict | None = None) -> dict:
    """What the manifest keeps of the visible rows, to tell a revised file from another one: a few rows' times and
    instruments, the names of the columns, and one mark for each row (``_marks``). Nothing of a holdout's.

    At most ``MARKS`` rows, at least ``APART`` times apart, so short data has fewer, down to one. ``old``: what was kept
    before. Its rows that are still here are marked again, and others are added only far from all of its, so that the
    manifest's older versions (in git, say) don't add up to more."""
    times = np.unique(rows.us)
    want = min(MARKS, max(1, len(times) // APART))
    at, near = [], np.zeros(0, dtype=np.int64)
    if old is not None:
        at = [i for _, i in _found(rows, old)]
        near = np.searchsorted(times, np.asarray(old["t"], dtype=np.int64))
    for j, i in enumerate(((np.arange(want) + 0.5) / want * len(times)).astype(np.int64)):
        if len(at) < want and (np.abs(near - i) >= APART).all():
            there = np.flatnonzero(rows.us == times[i])
            at.append(there[j % len(there)])  # of a panel, another instrument each time
    at = np.array(sorted(at, key=lambda i: rows.us[i]), dtype=np.int64)
    names = sorted(rows.columns())
    out = {"t": rows.us[at].tolist(), "columns": names, "marks": _marks(rows, at, names, salt)}
    if rows.instruments is not None:
        out["instrument"] = [str(x) for x in rows.instruments[at]]
    return out


def _found(rows, sample: dict) -> list:
    """``(which of the sample, its position in the rows)`` of each sampled row that is here, by time and instrument."""
    if (rows.instruments is not None) != ("instrument" in sample):
        return []
    keys = zip(sample["t"], sample["instrument"]) if "instrument" in sample else ((t,) for t in sample["t"])
    near = np.flatnonzero(np.isin(rows.us, np.asarray(sample["t"], dtype=np.int64)))
    where = {(int(rows.us[i]), *(() if rows.instruments is None else (str(rows.instruments[i]),))): i for i in near}
    return [(j, where[k]) for j, k in enumerate(keys) if k in where]


def _marks(rows, at, names, salt: str) -> str:
    """One hexadecimal digit for each of the rows ``at``: 4 bits of a salted hash of its values in the columns
    ``names``, all together. So few bits on purpose. The salt is beside them, so anyone can try values against a mark,
    and a price has few likely ones; but one in sixteen of all values has any given mark, so trying them alone
    doesn't tell which it was. Of other data one row in sixteen agrees, never half of many. Numbers are read as 32-bit
    floats, so a file kept in those, or with noise in the last digits, has the same marks."""
    parts = []
    columns = rows.columns()
    for name in names:
        x = _values(columns[name])
        if x is not None:
            with np.errstate(over="ignore"):
                parts.append([v.tobytes() for v in x[at].astype("<f4")])
        else:
            values = columns[name].to_list() if hasattr(columns[name], "to_list") else columns[name].to_pylist()
            parts.append([_text(values[i]) for i in at])
    key = salt.encode()
    return "".join(hashlib.blake2b(b"".join(row), digest_size=8, key=key).hexdigest()[0]
                   for row in (zip(*parts) if parts else [()] * len(at)))


def _same_data(rows, sample: dict, salt: str) -> bool:
    """Whether these rows are the marked ones, some of them revised: at least half of the marked rows that are here, by
    time and instrument, have the same mark. Columns that were added don't count. If one of the marked columns is gone,
    the marks can't be made again, and at least half of the marked rows must be here."""
    found = _found(rows, sample)
    if not found:
        return False
    if not set(sample["columns"]) <= set(rows.columns()):
        return 2 * len(found) >= len(sample["t"])
    now = _marks(rows, np.array([i for _, i in found]), sample["columns"], salt)
    return 2 * sum(a == sample["marks"][j] for a, (j, _) in zip(now, found)) >= len(found)


def _sample(rows, salt: str) -> dict:
    """Up to ``SAMPLED`` rows, evenly spaced in time: their times, instruments and each column's 64-bit hashes. Kept in
    this process only, to recognise frames with: a value can be found again by trying the likely ones."""
    at = _spaced(rows)
    out = {"t": rows.us[at].tolist(), "columns": {n: h for n, h in _hashes(rows, at, salt).items()}}
    if rows.instruments is not None:
        out["instrument"] = [str(x) for x in rows.instruments[at]]
    return out


def _hashes(rows, at, salt: str, names=None) -> dict:
    """Column name -> the 64-bit hash of its value on each of the rows ``at`` (numeric columns). Salted with the
    dataset's id, so equal values in two datasets don't look alike."""
    out = {}
    for name, column in rows.columns().items():
        if (names is not None and name not in names) or _times(column) is not None:
            continue  # a time says when, not what
        x = _values(column)
        if x is not None:
            key = salt.encode()
            out[name] = [hashlib.blake2b(v.tobytes(), digest_size=8, key=key).hexdigest() for v in x[at]]
    return out


def _matches(rows, sample: dict, salt: str, telling: bool = False) -> tuple:
    """``(sampled rows found in these rows by time and instrument, how many of them hold the same values)``, of up to
    ``COMPARED`` of them, evenly spaced. Columns
    are compared by name; one that is constant over the sample says nothing, and is left out. ``telling``: a column whose sampled values are mostly different must be among them."""
    told = {n: h for n, h in sample["columns"].items() if len(set(h)) > 1}
    shared = [n for n in rows.columns() if n in told]
    if telling and not any(2 * len(set(told[n])) > len(told[n]) for n in shared):
        return 0, 0  # flags, hours, ranks: other data can hold the same ones by chance, or by the calendar
    if not shared or (rows.instruments is not None) != ("instrument" in sample):
        return 0, 0
    t = np.asarray(sample["t"], dtype=np.int64)
    at = np.minimum(np.searchsorted(t, rows.us), len(t) - 1)  # the sample is in time order
    near = np.flatnonzero(t[at] == rows.us)
    if rows.instruments is None:
        where = {(int(rows.us[i]),): i for i in near}
        keys = [(int(x),) for x in t]
    else:
        where = {(int(rows.us[i]), str(rows.instruments[i])): i for i in near}
        keys = [(int(x), i) for x, i in zip(t, sample["instrument"])]
    found = [(j, where[k]) for j, k in enumerate(keys) if k in where]
    if not found:
        return 0, 0
    found = found[::(len(found) - 1) // COMPARED + 1]  # enough to tell
    got = _hashes(rows, np.array([i for _, i in found]), salt, shared)
    same = sum(all(got[n][m] == told[n][j] for n in got) for m, (j, _) in enumerate(found)) if got else 0
    return len(found), same


def _is(rows, fp: str | None, known: dict) -> bool:
    """Whether these are the rows a line speaks of. Without a fingerprint, their number and time range must do."""
    return _about(rows, fp) == {k: known[k] for k in ("data", "rows", "from", "to")}


def _reopen(store, manifest, name, rows, elsewhere: bool) -> dict:
    """An existing ledger against the data as it is now: unchanged, rows added at the end, or revised (W0925).
    Gives the manifest, with the rows marked as they are now."""
    fp = rows.told()
    with store.lock() if os.access(store.dir, os.W_OK) else contextlib.nullcontext():
        lines, problems = store.read()
        known = next((x for x in reversed(lines) if x["kind"] in ("declare", "revise", "unlock")), None)
        if known is not None and not _is(rows, fp, known):
            old = rows.us <= _us(known["to"])
            part = rows.cut(old) if old.any() and not old.all() else None
            grown = part is not None and _is(part, None if known["data"] is None else part.fingerprint(), known)
            was, now = (f"fingerprint {x['data'][:16]}" if x["data"] is not None else
                        f"{x['rows']:,} rows, {_short(_us(x['from']))} to {_short(_us(x['to']))}"
                        for x in (known, _about(rows, fp)))
            if not grown and elsewhere and not _same_data(rows, manifest["sample"], manifest["id"]):
                raise ValueError(f"the ledger in {os.path.basename(store.dir)} may be of other data: it was made for "
                                 f"data with {was}, and {name} has {now}. Of the few rows it compares, most have "
                                 "other values or are gone")
            sample = _marked(rows, manifest["id"], manifest["sample"])  # so that the next revision is told from this one
            after = {**manifest, "sample": sample}
            store.append({"kind": "revise", "change": "appended" if grown else "revised", "was": known["data"],
                          **_about(rows, fp)}, manifest=None if after == manifest else after)
            manifest = after
            if not grown:
                _warn(f"W0925: the data in {name} changed since {known['time'][:10]} ({was} is now "
                      f"{now.removeprefix('fingerprint ')}): trials on both are counted")
    for p in problems:
        _warn(f"W0926: {p}; {_ACK}")
    return manifest


class Dataset:
    """A data file opened with ``weir.dataset`` (design 0027). Pass it where a
    frame goes: ``strategy.backtest(ds)``, ``weir.sweep(make, ds, ...)``.

    With a holdout, its rows are the visible ones, before the holdout's start,
    until ``unlock``. ``name``: the file's name. ``tracked``: whether its runs are recorded.
    ``ledger``: the record of them. ``fingerprint``: the first 16 digits of the
    sha256 of its rows' content, which a change of file format keeps and a
    change of one value doesn't."""

    def __init__(self):
        raise TypeError("a Dataset is made by weir.dataset(...)")

    @classmethod
    def _make(cls, name, rows, store, manifest, tag, whole=None, read=None) -> "Dataset":
        self = object.__new__(cls)
        self._rows, self._store, self._manifest = rows, store, manifest
        self._whole = rows if whole is None else whole  # a view's grid is the whole dataset's
        self._name, self._tag, self._fp, self._read, self._grid_ = name, tag, None, read, None
        self._kept = None  # (``_told``,), once made
        return self

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        try:
            pickle.dumps(self._read)
        except Exception:  # noqa: BLE001 - a loader= defined in a function: the copy can do all but unlock
            state["_read"] = None
        return state

    @property
    def name(self) -> str:
        return self._name

    @property
    def tracked(self) -> bool:
        return self._store is not None

    @property
    def fingerprint(self) -> str:
        return self._sha()[:16]

    def _told(self) -> str | None:
        """The fingerprint as the ledger keeps it: None for rows that it would give away."""
        if self._kept is None:
            self._kept = (self._rows.told(self._fp),)
        return self._kept[0]

    @property
    def ledger(self) -> "Ledger":
        if self._store is None:
            raise ValueError(f"{self._name} isn't tracked: open it with weir.dataset(path, track=True)")
        return Ledger(self._store, self._manifest)

    def _sha(self) -> str:
        if self._fp is None:
            self._fp = self._rows.fingerprint()
        return self._fp

    def frame(self):
        """The rows, as the file loads (pandas, Polars or Arrow): a copy, which you may change."""
        f = self._rows.frame
        return f.copy() if frames.frame_kind(f) is None else f

    def between(self, start, end) -> "Dataset":
        """The rows from ``start`` up to, not including, ``end``, as a dataset
        on the same ledger. Naive times are UTC, as in ``backtest``."""
        a, b = _moment(start, "start"), _moment(end, "end")
        keep = (self._rows.us >= a) & (self._rows.us < b)
        if not keep.any():
            raise ValueError(f"{self._name} has no rows from {_short(a)} up to {_short(b)}")
        return Dataset._make(self._name, self._rows.cut(keep), self._store, self._manifest, self._tag, self._whole)

    # --- the grid ---------------------------------------------------------------------------
    def _grid(self) -> _Grid:
        if self._grid_ is None:
            self._grid_ = _Grid(self._manifest["freq"], _us(self._manifest["origin"]),
                                self._rows.us if self._rows.untimed else None, self._cut())
        return self._grid_

    def _cut(self) -> int | None:
        """Where the ledger's periods end: at the first holdout, even once it is spent (§4.4)."""
        held = self._manifest["holdouts"]
        return _us(held[0]["start"]) if held else None

    def _blocks(self, pool: str, block: int) -> dict:
        """``_maxima``'s grid arguments, needed only for blocks of several periods."""
        if block <= 1:
            return {}
        us, cut = self._whole.us, self._cut()
        if cut is not None:
            us = us[us < cut]
        if pool != RETURNS:  # a score's periods are its own: the rows' distinct times
            return {"grid": np.unique(us), "first": _us(self._manifest["from"])}
        return {"grid": self._grid().labels(us, _zone(self._whole)), "first": _us(self._manifest["first"])}

    # --- the holdout ------------------------------------------------------------------------
    def holdout_frame(self):
        """The holdout's rows, once it is unlocked. Before that, an error."""
        held = self._manifest["holdouts"] if self.tracked else []
        if not held:
            raise ValueError(f"{self._name} has no holdout")
        if held[-1]["state"] == "locked":
            raise ValueError(f"{self._name}'s holdout, from {_short(_us(held[-1]['start']))}, is locked: "
                             "ds.unlock(program, reason=...) reads it, once")
        keep = (self._rows.us >= _us(held[-1]["start"])) & (self._rows.us <= _us(held[-1]["last"]))
        f = self._rows.cut(keep).frame
        return f.copy() if frames.frame_kind(f) is None else f

    def _whole_only(self, what: str) -> None:
        if not self.tracked:
            raise ValueError(f"{self._name} isn't tracked, so it has no holdout")
        if self._whole is not self._rows:
            raise ValueError(f"{what} is for the whole dataset, not a view of it")
        if self._read is None:
            raise ValueError(f"{what} reads the file again, and this copy of the dataset came from another process "
                             "without its loader=: open it with weir.dataset(path, loader=...)")

    def unlock(self, programs, *, reason: str, who=None) -> "Unlock":
        """Read the holdout, once: how ``programs`` do on it (design 0027, §4.4).

        ``programs``: a ``@strategy`` or ``@portfolio``, or a short list of
        them chosen before looking. Each runs on every row, so its indicators
        are warm when the holdout starts, and is judged on the holdout's
        periods alone. ``reason``: why this one, and why now. ``who``: your
        name, handle or initials (or set ``WEIR_WHO``).

        **This can't be undone.** The ledger records who, when, why, the
        programs (with their saved text), the ledger's figures for them
        before the look, and the result. The holdout is then spent: its rows
        join ``ds.frame()``, and a run that reads them warns W0928, since
        whatever is chosen from now on has seen them. If a program fails,
        or the ledger can't be written, nothing is recorded, nothing is shown
        and the holdout stays locked: the programs' warnings come after the
        record, and an error from the holdout's rows doesn't quote them.

        Returns an object with ``stats`` (``stats()`` over the holdout's
        periods: a dict, or a list of them for a list of programs), ``p_max``
        (for several programs, the max-statistic p-value among them on the
        holdout, else None) and ``record`` (the ledger's line)."""
        from .sweep import _kind

        self._whole_only("unlock")
        many = isinstance(programs, (list, tuple))
        chosen = list(programs) if many else [programs]
        if not chosen:
            raise ValueError("unlock needs the program to test: ds.unlock(program, reason=...)")
        for p in chosen:
            if not hasattr(p, "program_text"):
                raise TypeError(f"unlock takes a @strategy or @portfolio, or a list of them, not {type(p).__name__}")
            if _kind(p) == "signal":
                raise TypeError(f"`{p.name}` is a @signal, which has no equity to judge: unlock the holdout for the "
                                "strategy or portfolio that trades it")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason= must say why this program, and why now")
        who = _who(who)
        store = self._store
        with store.lock():
            manifest = _settle(store, store.manifest())
            if not manifest["holdouts"]:
                raise ValueError(f"{self._name} has no holdout to unlock: declare one with weir.dataset(path, "
                                 "holdout=...)")
            held = manifest["holdouts"][-1]
            if held["state"] == "spent":
                raise ValueError(f"{self._name}'s holdout was unlocked on {held['unlocked'][:10]}: it can be read as "
                                 "unseen data only once. ds.declare_next_holdout() locks the rows still to come")
            start = _us(held["start"])
            rows = self._read()
            if rows.last < start:
                raise ValueError(f"{self._name} has no rows from {_short(start)} on yet, so there is nothing to test; "
                                 "the holdout stays locked")
            manifest = _reopen(store, manifest, self._name, _visible(rows, manifest), False)
            with _held_back() as caught:
                line, stats, p_max, trials, files = _look(self.ledger, manifest, rows, chosen, start)
            now = _now()
            after = _spend(manifest, now, _iso(rows.last))
            counted = [t for row, t in trials if row["counted"]]
            maxima = None
            if counted:
                ds = Dataset._make(self._name, _visible(rows, manifest), store, manifest, None)
                block = manifest["block"]
                maxima = {RETURNS: _maxima(counted, int(manifest["seed"], 16), block, **ds._blocks(RETURNS, block))}
            with _held_back(caught):
                line = store.append({"kind": "unlock", "time": now, "who": who, "reason": reason,
                                     **_about(rows, rows.told()), "measure": RETURNS,
                                     "block": manifest["block"], **line,
                                     "trials": [_inline(row) for row, _ in trials]},
                                    maxima=maxima, files=files, manifest=after)
                self._become(rows, after, rows)
        for text, category in dict.fromkeys(caught):  # it is on the record: now they can be said
            with contextlib.suppress(Warning):  # a filter that makes errors of them can't take the result away
                warnings.warn(text, category, stacklevel=2)
        return Unlock._make(self._name, stats if many else stats[0], p_max, line)

    def declare_next_holdout(self, *, who=None) -> None:
        """Lock the rows still to come: those after the last one present at
        the unlock, or after the last one a recorded run has read, if that is
        later. They did not exist when the program was chosen, so they are
        the strongest test there is."""
        self._whole_only("declare_next_holdout")
        who = _who(who)
        store = self._store
        with store.lock():
            manifest = _settle(store, store.manifest())
            if not manifest["holdouts"]:
                raise ValueError(f"{self._name} has no holdout yet: declare one with weir.dataset(path, holdout=...)")
            held = manifest["holdouts"][-1]
            if held["state"] == "locked":
                raise ValueError(f"{self._name}'s holdout, from {_short(_us(held['start']))}, is still locked")
            rows = self._read()
            manifest = _reopen(store, manifest, self._name, rows, False)
            last = _last_read(store.read()[0])
            start = max(_us(held["last"]), last if last is not None else _us(held["last"])) + 1
            manifest = _lock_away(store, manifest, self._name, rows, start, who)
            self._become(_visible(rows, manifest), manifest, rows)
        print(self)

    def _become(self, rows, manifest, everything) -> None:
        self._rows = self._whole = rows
        self._manifest, self._fp, self._kept, self._grid_ = manifest, None, None, None
        _register(self, everything)

    def _check_current(self) -> None:
        """A holdout declared since this object was opened, over rows it holds: a run on them would be a look."""
        now = self._store.manifest_if_changed(self._manifest)
        held = None if now is None else _locked(now)
        if held is not None and self._rows.last >= _us(held["start"]):
            raise ValueError(f"a holdout from {_short(_us(held['start']))} was declared on {self._name} after this "
                             "dataset was opened, and it holds rows of it: open it again with weir.dataset(path)")

    def _spent(self) -> dict | None:
        """The holdout whose rows, unlocked, are among these."""
        if not self.tracked:
            return None
        return next((h for h in reversed(self._manifest["holdouts"]) if h["state"] == "spent"
                     and self._rows.last >= _us(h["start"])), None)

    def __len__(self) -> int:
        return len(self._rows)

    def __repr__(self) -> str:
        r = self._rows
        state = "tracked" if self.tracked else "not tracked"
        out = (f"weir dataset {self._name}: {len(r):,} rows, {_short(r.first)} to {_short(r.last)}, fingerprint "
               f"{self.fingerprint}, {state}")
        for h in self._manifest["holdouts"] if self.tracked else ():
            start = _short(_us(h["start"]))
            if h["state"] == "spent":
                out += f"; holdout from {start}, spent on {h['unlocked'][:10]}"
            else:
                rows = f"{h['rows']:,} row{'' if h['rows'] == 1 else 's'}" if h["rows"] else "no rows yet"
                if h["fingerprint"] is not None:
                    rows += f" (fingerprint {h['fingerprint'][:16]})"
                out += f"; holdout from {start}, locked, {rows}"
                if h["rows"]:
                    out += f"; {_power(h, self._manifest['periods'])}"
        return f"<{out}>"


@contextlib.contextmanager
def _held_back(into: list | None = None):
    """Keep the warnings given in here, as ``(text, category)``, and show none: what a run on the holdout says of it
    waits until the unlock is recorded. If it fails, they are dropped."""
    into = [] if into is None else into
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield into
        into += [(str(w.message), w.category) for w in caught]


def _rehearse(programs, rows) -> None:
    """Run the programs on the rows before the holdout, for nothing but their errors: a missing input, say. They are
    about rows anyone may see, so they are raised as they are."""
    with inside(), _held_back():
        for p in programs:
            p.backtest(rows.frame)


def _look(ledger, manifest, rows, programs, start: int) -> tuple:
    """``_judge``, after a run on the visible rows. An error that comes only with the holdout's rows can speak of them
    (a value, a time, an account): it is raised without its text, and without the error it came from."""
    _rehearse(programs, _visible(rows, manifest))
    at: list = []
    try:
        return _judge(ledger, manifest, rows, programs, start, at)
    except Exception as e:  # noqa: BLE001 - whatever it is
        if not at:  # the ledger's files, before any program ran
            raise
        kind = type(e).__name__
    raise ValueError(f"`{at[-1]}` runs on the rows before the holdout, but not on the holdout's ({kind}). The error's "
                     f"text is held back, since it can speak of those rows. Nothing is recorded, and the holdout stays "
                     f"locked")


def _judge(ledger, manifest, rows, programs, start: int, at: list) -> tuple:
    """Run the programs (``at``: the names of those begun) on every row and judge them on the holdout: ``(what the line says, each one's stats, the
    p-value among several, their trials before the holdout, the IR files)``."""
    import pandas as pd

    from . import overfitting
    from .sweep import _kind

    held = manifest["holdouts"][-1]
    native = rows.us if rows.untimed else None
    before = _Grid(manifest["freq"], _us(manifest["origin"]), native, _us(manifest["holdouts"][0]["start"]))
    whole = _Grid(manifest["freq"], _us(manifest["origin"]), native)
    read = ledger._read(quiet=True)
    known = {k.tobytes() for tr, _ in read[1] for k in tr["key"]}
    stats, told, trials, files, columns = [], [], [], {}, {}
    for j, p in enumerate(programs):
        at.append(p.name)
        with inside():
            res = p.backtest(rows.frame)
        st, part = _holdout_stats(res, whole, start, rows, manifest["periods"])
        us, r = whole.returns(part)
        if part.iloc[0] <= 0.0:
            r = np.zeros(len(r))  # ruined before the holdout: nothing was earned or lost in it
        columns[j] = pd.Series(r, index=us)
        fp, key = _program_key(p, {})
        trial = before.returns(res.equity)
        row = _row(fp, key, trial, int((_exit_times(res, rows) < start).sum()))
        text = p.program_text()
        name = None if text is None else f"unlocked/{fp:016x}.weir-ir"
        if name is not None:
            files[name] = text.encode()
        figures = ledger._stats(read, measure=RETURNS, chosen=row)
        told.append({"program": f"{fp:016x}" if fp is not None else None, "kind": _kind(p), "ir": name,
                     "seen": key is not None and key in known, "holdout": _plain(st), "ledger": _plain(figures)})
        stats.append(st)
        trials.append((row, trial))
    p_max = None
    if len(programs) > 1:
        try:
            p_max = overfitting.deflated_sharpe(pd.DataFrame(columns), block=manifest["block"])["p_max"]
        except ValueError:  # too few periods, or none of them trades
            p_max = math.nan
    there = rows.cut(rows.us >= start)
    declared = None if held["to"] is None else there.us <= _us(held["to"])
    same = None
    if declared is not None:
        n = int(declared.sum())
        if n != held["rows"] or held["fingerprint"] is not None:
            same = n > 0 and there.cut(declared).fingerprint() == held["fingerprint"]
    line = {"holdout": {"start": held["start"], "to": _iso(there.last), "rows": len(there),
                        "data": there.told(), "declared": held["fingerprint"], "as_declared": same},
            "programs": told, "p_max": None if p_max is None else _plain(p_max)}
    return line, stats, p_max, trials, files


def _exit_times(res, rows) -> np.ndarray:
    """When each closed trade closed, in µs."""
    t = res.trades
    if not len(t):
        return np.zeros(0, dtype=np.int64)
    if "exit_time" in t:
        return clock.to_us(t["exit_time"], "exit_time").astype(np.int64)
    return rows.us[t["exit_bar"].to_numpy(dtype=np.int64)]


def _holdout_stats(res, grid, start: int, rows, periods: int) -> tuple:
    """``(stats() over the holdout's periods, the equity they come from)``: the equity from the last bar before the
    holdout, whose close the first holdout period's return starts from, and the trades closed in it. Its return is
    against that close. A period that began before the holdout is not one of its periods."""
    from .research import _stats

    e = grid._timed(res.equity).astype(float).ffill()
    us = clock.to_us(e.index).astype(np.int64)
    order = np.argsort(us, kind="stable")
    e, us = e.iloc[order], us[order]
    at = grid.first_whole(us, start, getattr(e.index, "tz", None))
    part = e.iloc[max(at - 1, 0):].copy()
    before = e.iloc[:max(at, 1)]
    if (before <= 0.0).any():
        part.iloc[0] = min(part.iloc[0], 0.0)  # ruined, for good: as ``_ruin_returns`` and ``stats()`` count it
    elif np.isnan(part.iloc[0]):
        part.iloc[0] = res.capital  # no price before the holdout: the account opens it with its capital
    pnl = np.zeros(0)
    if at < len(us) and len(res.trades):
        pnl = res.trades["pnl"].to_numpy(dtype=float)[_exit_times(res, rows) >= us[at]]
    capital = float(part.iloc[0]) if part.iloc[0] > 0 else math.nan  # where the drawdown starts too (``from_opening``)
    return _stats(part, pnl, capital, periods=periods, freq=grid.freq,
                  last=lambda x: grid._resample(x, "last")), part


def _plain(x):
    """A value as JSON holds it: no NaN, no numpy, no timestamps."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if x is None or isinstance(x, (str, bool, int)):
        return x
    if isinstance(x, (float, np.floating, np.integer)):
        return (int(x) if isinstance(x, np.integer) else _number(x))
    return str(x)


class Unlock:
    """What ``ds.unlock`` found (design 0027): ``stats``, ``p_max`` and ``record``."""

    @classmethod
    def _make(cls, name, stats, p_max, record) -> "Unlock":
        self = object.__new__(cls)
        self.stats, self.p_max, self.record, self._name = stats, p_max, record, name
        return self

    def __repr__(self) -> str:
        h = self.record["holdout"]
        rows = []
        for st in self.stats if isinstance(self.stats, list) else [self.stats]:
            rows.append(f"Sharpe {st['sharpe']:.2f} ({st['sharpe_lo']:.2f} to {st['sharpe_hi']:.2f})")
        changed = "; its rows are NOT the ones that were locked" if h["as_declared"] is False else ""
        return (f"<weir unlock of {self._name}'s holdout, {_short(_us(h['start']))} to {_short(_us(h['to']))}: "
                f"{', '.join(rows)}{changed}>")


# ----------------------------------------------------------------------------- the ledger's figures
class Ledger:
    """The record of the runs made on a tracked dataset (``ds.ledger``;
    design 0027). ``entries()``: one row per line of the ledger. ``trials()``:
    one row per recorded trial. ``stats()``: how the best of them reads once
    every one is counted. ``acknowledge(reason=)``: record that a damaged
    ledger (W0926) has been seen."""

    def __init__(self, store, manifest):
        self._store, self._manifest = store, manifest

    def _read(self, quiet: bool = False) -> tuple:
        """``(lines, each line's (rows, errors), problems)``, with W0926 for each problem."""
        lines, problems = self._store.read()
        seen: set = set()
        for line in reversed(lines):
            if line["kind"] == "acknowledge":
                seen.update(line.get("without", ()))
        got = []
        for line in lines:
            rows, errors, problem = self._store.trials(line)
            if problem and line["runs"] not in seen:
                problems.append(problem)
            got.append((rows, errors))
        if not quiet:
            for p in problems:
                _warn(f"W0926: {p}; {_ACK}")
        return lines, got, problems

    def entries(self):
        """A DataFrame, one row per line of the ledger, in order."""
        import pandas as pd

        lines, got, _ = self._read()
        rows = []
        for line, (tr, _) in zip(lines, got):
            rows.append({"time": pd.Timestamp(line["time"]), "kind": line["kind"], "data": (line.get("data") or "")[:16],
                         "rows": line.get("rows"), "from": _stamp(line.get("from")), "to": _stamp(line.get("to")),
                         "measure": line.get("measure"), "trials": len(tr), "counted": int(tr["counted"].sum()),
                         "spent": bool(line.get("spent", False)), "tag": line.get("tag"), "who": line.get("who"),
                         "reason": line.get("reason"),
                         "weir": line.get("weir")})
        out = pd.DataFrame(rows, index=pd.Index([x["id"] for x in lines], name="entry"),
                           columns=["time", "kind", "data", "rows", "from", "to", "measure", "trials", "counted",
                                    "spent", "tag", "who", "reason", "weir"])
        out["rows"] = out["rows"].astype("Int64")
        for c in ("measure", "tag", "who", "reason"):
            out[c] = out[c].astype(object).where(out[c].notna(), None)
        return out

    def trials(self):
        """A DataFrame, one row per recorded trial, repeats included:
        ``entry`` (the ledger's line), ``program`` (its fingerprint),
        ``returns`` (the first 16 digits of its returns' sha256), ``sharpe``
        (per period), ``periods``, ``trades``, ``counted`` (whether the
        statistics count it), ``error``, ``measure`` and ``tag``."""
        import pandas as pd

        lines, got, _ = self._read()
        parts = []
        for line, (tr, errors) in zip(lines, got):
            if not len(tr):
                continue
            sha = [r.tobytes().hex()[:16] if r.any() else None for r in tr["returns"]]
            parts.append(pd.DataFrame({
                "entry": line["id"], "program": [f"{int(p):016x}" if p else None for p in tr["program"]],
                "returns": sha, "sharpe": tr["sharpe"], "periods": tr["periods"].astype(np.int64),
                "trades": tr["trades"].astype(np.int64), "counted": tr["counted"],
                "error": pd.Series(errors, dtype=object), "measure": line.get("measure"), "tag": line.get("tag")}))
        columns = ["entry", "program", "returns", "sharpe", "periods", "trades", "counted", "error", "measure", "tag"]
        return pd.concat(parts, ignore_index=True)[columns] if parts else pd.DataFrame(columns=columns)

    def acknowledge(self, *, reason: str) -> None:
        """Record that the damage W0926 names has been seen, and why it is
        there. The warning stops, until something else changes. What was lost
        stays lost: the counts may still be low."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason= must say what happened to the ledger")
        store = self._store
        with store.lock():
            lines, _, problems = self._read(quiet=True)
            broken, extra = store.broken, store.extra
            raw = store._raw()
            whole = raw[:raw.rfind(b"\n") + 1]
            store.append({"kind": "acknowledge", "reason": reason, "seen": problems, **({"broken": broken} if broken else {}),
                          **({"extra": extra} if extra else {}), "ledger": _sha(whole),
                          "manifest": _sha(store._manifest_bytes() or b""),
                          "maxima": {**dict.fromkeys(lines[-1].get("maxima", {}) if lines else {}),
                                     **store._held_now()},
                          "without": [x["runs"] for x in lines if "runs" in x and store.trials(x)[2]]})

    def stats(self, program=None, *, tag: str | None = None, measure: str | None = None) -> dict:
        """The deflated Sharpe ratio, the effective number of trials and the
        max-statistic p-value of one trial, against every trial recorded on
        the dataset (design 0027, §4.6).

        ``program``: whose trial (the one over the most periods, if it ran on
        several ranges); by default the trial with the best Sharpe ratio.
        ``measure``: ``"returns"`` for strategies and portfolios (the
        default), or a signal score's name; trials of different measures are
        never compared.

        - ``n_ledger``: the distinct trials counted (those that trade
          identically are one; a flat one is none). ``n_all``: every
          distinct run recorded, counted or not.
        - ``dsr_ledger``: the deflated Sharpe ratio with that count, and the
          spread of those trials' Sharpe ratios.
        - ``p_max_ledger``: the probability that the best of all these trials
          would do this well if none had an edge. **It is valid for one
          look.** Read after every sweep, and acted on at the first good
          one, it is not: ``looks`` is how many runs there have been.
        - ``n_eff_ledger``, ``dsr_eff_ledger``: the effective number of
          independent trials, and the deflated Sharpe ratio at it.

        Where trials come in blocks of several periods (``block=``, or a
        score with a horizon), these three are NaN, with W0977, for a trial
        shorter than ten blocks, as in ``deflated_sharpe``.

        Also ``program`` (its fingerprint), ``sharpe`` (per period),
        ``periods``, ``measure``, ``tag``, ``since`` (the first run's time)
        ``V_ledger`` (the variance of the trials' Sharpe ratios) and
        ``holdout`` (``"locked"``, ``"spent"`` or None), and ``untracked``:
        how many runs read rows of a locked holdout from a plain frame
        (W0927). Any at all means the holdout is not unseen. Once a holdout is
        spent, runs that read it still count, on the periods before it.

        ``tag=`` counts only the runs made with that tag. That is a subset
        of the search, so it reads better than it is; the pooled maxima can't
        be split, so what needs them (``p_max_ledger``, ``n_eff_ledger``,
        ``dsr_eff_ledger``) is NaN."""
        return self._stats(self._read(), program=program, tag=tag, measure=measure)

    def _stats(self, read, program=None, tag=None, measure=None, chosen=None) -> dict:
        from .overfitting import _first_best, _ledger_statistics, _too_few_blocks

        lines, got, _ = read
        runs = [(x, tr) for x, (tr, _) in zip(lines, got) if len(tr) and (tag is None or x.get("tag") == tag)]
        if tag is not None and not runs:
            raise ValueError(f"no run in the ledger has the tag {tag!r}")
        pools = list(dict.fromkeys(x["measure"] for x, tr in runs if x.get("measure") and tr["counted"].any()))
        if measure is None:
            measure = RETURNS if RETURNS in pools or not pools else pools[0]
        elif measure not in pools and chosen is None:
            raise ValueError(f"no counted trial in the ledger has the measure {measure!r}"
                             + (f"; it has {', '.join(map(repr, pools))}" if pools else ""))
        mine = [(x, tr) for x, tr in runs if x.get("measure") == measure]
        every = np.concatenate([tr for _, tr in mine]) if mine else np.zeros(0, dtype=_ROW)
        ok = np.flatnonzero(every["counted"])
        _, first = np.unique(every["returns"][ok].copy().view("S32").reshape(-1), return_index=True)
        C = every[ok[np.sort(first)]]
        if chosen is not None:
            row = None if isinstance(chosen, tuple) else chosen  # (): no trial to judge, the counts alone
        else:
            pick = ok
            if program is not None:
                fp, key = _program_key(program, {})
                pick = pick[(every["key"][pick] == np.frombuffer(key or bytes(32), dtype=np.uint8)).all(axis=1)
                            | ((every["program"][pick] == fp) if fp is not None else False)]
                if not len(pick):
                    raise ValueError(f"the ledger has no counted trial of `{program.name}` with the measure "
                                     f"{measure!r}")
                pick = pick[every["periods"][pick] == every["periods"][pick].max()][-1:]
            row = every[pick[_first_best(every["sharpe"][pick])]] if len(pick) else None  # the first of ties
        M = None
        if tag is None:
            file = _pool_file(measure)
            pooled, _ = self._store._pooled(file, lines[-1].get("maxima", {}).get(file) if lines else None)
            M = pooled.astype(np.float64) if np.isfinite(pooled).all() else None
        looks = [x for x in lines if x["kind"] in LOOKS and (tag is None or x.get("tag") == tag)]
        out = {"program": None, "sharpe": math.nan, "periods": 0, "measure": measure, "tag": tag}
        if row is not None:
            out.update(program=f"{int(row['program']):016x}" if row["program"] else None, sharpe=float(row["sharpe"]),
                       periods=int(row["periods"]))
        out.update(_ledger_statistics(C["sharpe"], M, None if row is None else (
            float(row["sharpe"]), int(row["periods"]), float(row["skew"]), float(row["kurtosis"]))))
        block = max((x.get("block", 1) for x, _ in mine), default=1)
        if M is not None and row is not None and _too_few_blocks(int(row["periods"]), block, "p_max_ledger, "
                                                                 "n_eff_ledger and dsr_eff_ledger are"):
            out.update(p_max_ledger=math.nan, n_eff_ledger=math.nan, dsr_eff_ledger=math.nan)
        out["n_all"] = _distinct_runs(runs)
        out["looks"] = len(looks)
        out["since"] = None if not looks else _stamp(looks[0]["time"])
        out["untracked"] = sum(x["kind"] == "untracked" for x in lines)
        held = self._manifest["holdouts"]
        out["holdout"] = held[-1]["state"] if held else None
        return out

    def __repr__(self) -> str:
        lines, got, _ = self._read()
        looks = sum(x["kind"] in LOOKS for x in lines)
        n = _distinct_runs([(x, tr) for x, (tr, _) in zip(lines, got) if len(tr)])
        return f"<weir ledger of {self._manifest['name']}: {n:,} trials in {looks:,} runs>"


LOOKS = ("backtest", "sweep")  # the lines that are a look at the data
READS = ("backtest", "sweep", "unlock", "untracked")  # and those of any run that read rows


def _stamp(text):
    import pandas as pd

    return pd.NaT if text is None else pd.Timestamp(text)


def _distinct_runs(runs) -> int:
    """How many different (program, rows) the lines hold: a repeat is one. A trial without a program's hash (a setting
    that failed, a program without a text) is told apart by its returns, or counts alone."""
    seen = set()
    for x, tr in runs:
        data = x.get("data") or (x.get("rows"), x.get("from"), x.get("to"))
        for j, (key, sha) in enumerate(zip(tr["key"], tr["returns"])):
            seen.add((key.tobytes(), data) if key.any() else (sha.tobytes(), data) if sha.any() else (x["id"], j))
    return len(seen)


# ----------------------------------------------------------------------------- the entry points' hooks
_INSIDE = threading.local()


@contextlib.contextmanager
def inside(on: bool = True):
    """Runs made in here belong to a run that is recorded as a whole (a sweep's settings, a control's runs), or rerun
    a recorded one: they record nothing (design 0027, D3). With ``on`` False, nothing changes."""
    _INSIDE.depth = getattr(_INSIDE, "depth", 0) + bool(on)
    try:
        yield
    finally:
        _INSIDE.depth -= bool(on)


def enter(program, data, cols=None) -> tuple:
    """``(the rows to run on, the run's recorder or None)``: a dataset's frame, or ``data`` as it is. ``program`` is
    None for a sweep."""
    ours = isinstance(data, Dataset)
    frame = data._rows.frame if ours else data
    if _skipped(program) or not (_OPEN or (ours and data._store is not None)):
        return frame, None
    found, own = [], None
    if ours and data._store is not None:
        data._check_current()
        _warn_spent(data)
        found, own = [_Recorder(data, program, cols or {})], os.path.realpath(data._store.dir)
    if _LOOKING[0] and any(key != own for key in _OPEN):  # a file may be open twice, or untracked beside its ledger
        found += _recognise(program, data._rows if ours else data, cols or {}, own)
    return frame, None if not found else found[0] if len(found) == 1 else _Several(found)


def _skipped(program) -> bool:
    """A run inside a recorded one; a ``with_entries()`` probe, which is the random-entry control's and chooses
    nothing; and the run a futures chain makes on its own rows."""
    return bool(getattr(_INSIDE, "depth", 0) or getattr(program, "_entries_from_data", False)
                or getattr(program, "_on_chain", False))


# --- recognition (§4.7) ---
_OPEN: dict = {}  # the tracked datasets this process has opened: directory -> a Dataset without its rows
_LOOKING = [True]


def _register(ds, everything) -> None:
    """Remember an open dataset: hashes of sampled rows, to compare a frame with, and every row's time. The samples are
    of the file as it is now: of the visible rows, of a holdout's, and of those added since the last declaration, which
    may be few."""
    f, m = ds._rows.frame, ds._manifest
    empty = _Rows(f.iloc[:0].copy() if frames.frame_kind(f) is None else None, ds._whole.us)
    key = os.path.realpath(ds._store.dir)
    known = key in _OPEN
    entry = _OPEN[key] = Dataset._make(ds._name, empty, ds._store, m, ds._tag)
    seen = np.isin(everything.us, ds._rows.us)
    parts = [everything.cut(keep) for keep in (seen, ~seen, everything.us > _us(m["to"])) if keep.any()]
    entry._samples = [_sample(part, m["id"]) for part in parts]
    entry._times = None if everything.instruments is not None else everything.us
    entry._file = os.path.realpath(getattr(ds._read, "path", key))
    if not _LOOKING[0] and not known:
        ds._store.append(_switched(False))


def _switched(on: bool) -> dict:
    return {"kind": "recognise", "on": on, "reason": f"recognition turned {'on' if on else 'off'}"}


def recognise(on: bool) -> None:
    """Turn recognition on or off for this process (design 0027, §4.7).

    It is on by default: while a tracked dataset is open, a plain frame of
    its rows passed to ``backtest`` or ``weir.sweep`` (the file read with
    pandas, or ``ds.frame()``) is recorded as a run on it, and one that holds
    rows of its locked holdout warns W0927 and is recorded as an untracked
    look. Its rows in chunks (``weir.chunks``, or a copy of its file with
    ``weir.read_parquet``) are refused, since a run in chunks can't be
    recorded. Each switch writes a line in the ledger of every tracked dataset
    that is open, or is opened while it is off, so the record shows when it
    was off."""
    if not isinstance(on, bool):
        raise TypeError(f"recognise takes True or False, not {on!r}")
    if on == _LOOKING[0]:
        return
    for ds in _still_open():
        ds._store.append(_switched(on))
    _LOOKING[0] = on


def _still_open() -> list:
    """The open datasets whose directory is still there, with their manifests as they are now."""
    for key, ds in list(_OPEN.items()):
        if not os.path.exists(ds._store.lines_path):
            del _OPEN[key]
        elif (now := ds._store.manifest_if_changed(ds._manifest)) is not None:
            ds._manifest = now
    return list(_OPEN.values())


def _recognise(program, data, cols, own=None) -> list:
    """A recorder for each open dataset whose rows these are, but the one in ``own``."""
    rows, columns = (data, None) if isinstance(data, _Rows) else _given(data, cols)
    out = []
    for ds in _still_open():
        if os.path.realpath(ds._store.dir) == own:
            continue
        mine = rows
        if columns is not None:  # no times: the dataset's own, if there are as many rows as it has
            us = next((x for x in (ds._times, ds._whole.us) if x is not None and len(x) == len(columns)), None)
            if us is None or ds._times is None:
                continue
            mine = _Rows(columns, us, untimed=True)
        if mine is None or not len(mine) or not any(_holds(mine, x, ds._manifest["id"]) for x in ds._samples):
            continue
        run = Dataset._make(ds._name, mine, ds._store, ds._manifest, None, ds._whole)
        held = _locked(ds._manifest)
        past = held is not None and mine.last >= _us(held["start"])  # they are its rows, and some are locked away
        if past:
            _warn(f"W0927: this frame holds rows of {ds._name}'s locked holdout (from {_short(_us(held['start']))}); "
                  "recorded as an untracked look")
        else:
            _warn_spent(run)
        out.append(_Recorder(run, program, cols, untracked=past))
    return out


def _given(data, cols) -> tuple:
    """What a run was given, to compare: ``(rows, None)``, or ``(None, a frame of its columns)`` when nothing says
    their times, or ``(None, None)``. Columns may come as a frame, a dict or keywords."""
    import pandas as pd

    if isinstance(data, pd.DataFrame) or frames.frame_kind(data) is not None:
        with contextlib.suppress(ValueError, TypeError):
            return _Rows.of(data, "the frame"), None
        if not isinstance(data, pd.DataFrame):
            kind = frames.frame_kind(data)
            data = {n: c for n, c in frames.frame_columns(data, kind).items()}
        elif not isinstance(data.index, pd.MultiIndex):
            data = {c: data[c].to_numpy() for c in data.columns}
        else:
            return None, None
        cols = {}
    elif data is not None and not isinstance(data, dict):
        return None, None
    given = {str(k): v for k, v in {**(data or {}), **cols}.items()}
    wide = {k: v for k, v in given.items() if isinstance(v, pd.DataFrame)
            and isinstance(clock.time_index(v.index), pd.DatetimeIndex)}
    if wide:  # one frame per input, timestamps by instruments
        first = next(iter(wide.values()))
        T, N = first.shape
        index = pd.MultiIndex.from_arrays([first.index.repeat(N), np.tile(np.asarray(first.columns, dtype=object), T)])
        with contextlib.suppress(ValueError, TypeError):
            long = pd.DataFrame({k: frames.pandas_float64(v.reindex_like(first)).ravel() for k, v in wide.items()},
                                index=index).dropna(how="all")
            return _Rows.of(long, "the frame"), None
        return None, None
    columns = {k: v for k, v in given.items() if not isinstance(v, (str, bytes, pd.DataFrame)) and hasattr(v, "__len__")
               and np.ndim(v) == 1}
    if not columns:
        return None, None
    n = len(next(iter(columns.values())))
    columns = {k: v for k, v in columns.items() if len(v) == n}
    index = next((v.index for v in columns.values() if isinstance(v, pd.Series)
                  and isinstance(clock.time_index(v.index), (pd.DatetimeIndex, pd.MultiIndex))), None)
    with contextlib.suppress(ValueError, TypeError):
        frame = pd.DataFrame({k: v.to_numpy() if hasattr(v, "to_numpy") else np.asarray(v) for k, v in columns.items()})
        if index is not None:
            rows = _Rows.of(frame.set_axis(index), "the frame")
            rows.untimed = rows.instruments is None
            return rows, None
        times = [c for c in frame.columns if _times(frame[c]) is not None]
        if len(times) == 1:
            us = clock.to_us(_times(frame[times[0]]), times[0]).astype(np.int64)
            return _Rows(frame, us, time_column=times[0], untimed=True), None
        return None, frame
    return None, None


IN_CHUNKS = ("a backtest in chunks can't be recorded in its ledger, nor keep a holdout locked. Give the dataset itself, "
             "which is loaded whole: `backtest(weir.dataset(...))`")


def refuse_files(paths) -> None:
    """Refuse a backtest read in chunks (design 0032) of a tracked dataset's file. The run keeps neither the rows nor the
    returns a ledger line is made of, and nothing would hold back the locked holdout's rows. The dataset is known by the
    ledger beside its file, whatever link leads there, or because it is open. A file in a folder that is a dataset is
    the dataset's too."""
    known = {ds._file: ds._name for ds in _still_open()}
    looked: dict = {}
    for path in paths:
        for at in dict.fromkeys((os.path.abspath(path), os.path.realpath(path))):
            while at not in looked:  # the file, then each folder it is in
                looked[at] = known.get(os.path.realpath(at)) or _tracked_at(at)
                at = os.path.dirname(at)
    name = next(filter(None, looked.values()), None)
    if name is None:
        beside = {os.path.dirname(way(p)) for p in paths for way in (os.path.realpath, os.path.abspath)}
        for other in (f for folder in beside for f in _tracked_in(folder)):  # another name of the file: a hard link
            if any(os.path.samefile(other, p) for p in paths):
                name = os.path.basename(other)
    if name is not None:
        raise ValueError(f"{name} is a tracked dataset: {IN_CHUNKS}")


def _tracked_at(path) -> str | None:
    """The name of the dataset whose ledger is beside ``path``, or in it (a folder given with a slash at its end)."""
    return next((os.path.basename(path) for d in (path + ".weir", os.path.join(path, ".weir")) if _is_record(d)), None)


def _is_record(folder) -> bool:
    """Whether a folder holds a ledger, or what is left of one."""
    if not os.path.isdir(folder):
        return False
    store = _Store(folder)
    return any(map(os.path.exists, (store.manifest_path, store.pending_path, store.last_path))) or any(
        _parse(line) is not None for line in store._raw().split(b"\n"))


def _tracked_in(folder) -> list:
    """The files of a folder that have a ledger beside them."""
    names = [n[:-5] for n in os.listdir(folder) if n.endswith(".weir")]
    paths = [os.path.join(folder, n) for n in names if n]
    return [p for p in paths if os.path.isfile(p) and _tracked_at(p)]


class ChunkWatch:
    """Refuses a backtest in chunks whose rows are an open dataset's, wherever they come from: its own frames, or a copy
    of its file. It compares them with the samples that recognise a plain frame (§4.7), added up over the chunks, since
    a small chunk has few of the sampled rows. ``take`` each chunk, then ``end`` before the result is made.

    A chunk of a file holds only the columns the program reads, and one alone can be the dataset's where the data isn't:
    a resampled copy keeps the close (or the open) of the bars at its own times. So before a file's rows are refused,
    ``whole(names)`` gives its chunks again with those columns, and they are compared as a whole frame's are."""

    def __init__(self, whole=None):
        self.whole = whole
        self.of = [(ds, [[x, 0, 0] for x in ds._samples]) for ds in _still_open()] if _LOOKING[0] else []
        self.rows = 0

    def take(self, piece) -> None:
        if not self.of or not piece.n:
            return
        us, untimed = self._us(piece), None
        for ds, counts in list(self.of):
            at = us
            if at is None and piece.inst is None and ds._times is not None:  # no times: the dataset's own, row by row
                at = untimed = ds._times[self.rows:self.rows + piece.n]
            if at is None or not len(at):
                continue
            for count in counts:
                found, same = _matches(self._sampled(piece, at, count[0]), count[0], ds._manifest["id"], telling=True)
                count[1] += found
                count[2] += same
                if count[1] >= COMPARED and not self._judge(ds, count):
                    break
        self.rows += piece.n

    def end(self) -> None:
        for ds, counts in list(self.of):
            all(self._judge(ds, count) for count in counts)

    def _judge(self, ds, count) -> bool:
        """Whether to go on comparing with this dataset: not once the whole file is known to hold other rows."""
        sample, found, same = count
        if not found or 2 * same < found:
            return True
        if self.whole is not None:
            all_of_it, counts = ChunkWatch(), [[x, 0, 0] for x in ds._samples]
            all_of_it.of = [(ds, counts)]
            for piece in self.whole({n for x in ds._samples for n in x["columns"]}):
                all_of_it.take(piece)
            all_of_it.end()
            if any(n for x, n, _ in counts if x is sample):  # found again, with other values beside those read
                self.of = [(other, c) for other, c in self.of if other is not ds]
                return False
        raise ValueError(f"these chunks hold rows of {ds._name}, a tracked dataset: {IN_CHUNKS}")

    @staticmethod
    def _us(piece) -> np.ndarray | None:
        """The rows' times: the index's, or those of the only column of times."""
        with contextlib.suppress(ValueError, TypeError):
            if piece.time is not None:
                return _index_us(piece.time, "the chunk")
            times = [t for t in map(_times, piece.cols.values()) if t is not None]
            if len(times) == 1:
                return clock.to_us(times[0], "the chunk").astype(np.int64)
        return None

    @staticmethod
    def _sampled(piece, us, sample) -> _Rows:
        """The chunk's rows at the sampled times, so that no column is converted whole."""
        import pandas as pd
        at = np.flatnonzero(np.isin(us, np.asarray(sample["t"], dtype=np.int64)))
        inst = None
        if piece.inst is not None:
            codes, labels = piece.inst
            names = np.array([str(x) for x in labels], dtype=object)
            if "instrument" in sample:
                at = at[np.isin(names[codes[at]].astype(str), sample["instrument"])] if len(at) else at
            inst = np.asarray(labels, dtype=object)[codes[at]]
        cols = {str(n): _at(c, at) for n, c in piece.cols.items()} if len(at) else {}
        return _Rows(pd.DataFrame({n: c for n, c in cols.items() if c is not None}, index=range(len(at))), us[at], inst)


def _at(column, at):
    """The numbers of a column at some of its rows, or None when they aren't numbers."""
    if isinstance(column, frames.Repeated) or getattr(column, "ndim", 1) != 1:
        return None
    if hasattr(column, "iloc"):
        column = column.iloc[at]
    elif hasattr(column, "take"):
        column = column.take(at)
    else:
        column = column.gather(at) if hasattr(column, "gather") else np.asarray(column)[at]
    return None if _times(column) is not None else _values(column)


def _holds(rows, sample, salt) -> bool:
    """Whether the rows are the sampled ones: most of those found by time and instrument have the same values."""
    found, same = _matches(rows, sample, salt, telling=True)
    return found > 0 and 2 * same >= found


_SAID: set = set()  # the spent holdouts this process has warned about: (directory, start)


def _warn_spent(ds) -> None:
    """W0928, once per process and holdout."""
    held = ds._spent()
    if held is None or (key := (ds._store.dir, held["start"])) in _SAID:
        return
    _SAID.add(key)
    _warn(f"W0928: {ds.name}'s holdout was unlocked on {held['unlocked'][:10]}: results over periods from "
          f"{_short(_us(held['start']))} are in sample")


def done(recorder, result):
    """Record the run, then give its result back."""
    if recorder is not None:
        recorder.backtest(result)
    return result


def _program_key(program, cols) -> tuple:
    """``(the program's fingerprint, the sha256 of its text and of what else its results read)``, None for a program
    without a text."""
    from .sweep import _program_key as key

    k, fp = key(program, dict(cols))
    return fp, None if k is None else k[1]


def setting_key(key, fp, built, cols) -> tuple:
    """``_program_key`` of a sweep's setting, ``built`` = (program, its own columns), from the sweep's own ``key``:
    the columns every setting shares count too, as they do in a backtest."""
    if not cols:
        return fp, None if key is None else key[1]
    return _program_key(built[0], {**cols, **built[1]})


class _Recorder:
    """One run on a tracked dataset, from its start to its line in the ledger."""

    def __init__(self, ds: Dataset, program, cols, untracked: bool = False):
        self.ds, self.program, self.cols, self.untracked = ds, program, cols, untracked
        self.grid = ds._grid()
        self.entry = None  # the ledger's line, once written

    def _write(self, kind: str, measure, trials, block: int, **line) -> None:
        """``trials``: ``(row, (period starts, returns))`` of the counted ones, for the pooled maxima."""
        ds = self.ds
        maxima = None
        if trials:
            block = max(block, ds._manifest["block"])
            line["block"] = block
            maxima = {measure: _maxima(trials, int(ds._manifest["seed"], 16), block, **ds._blocks(measure, block))}
        about = {**_about(ds._rows, ds._told()), "measure": measure}
        if ds._tag is not None:
            about["tag"] = ds._tag
        if ds._spent() is not None:
            about["spent"] = True
        rows = line.pop("rows", None)
        with ds._store.lock():
            if self.untracked:
                kind = "untracked"
            else:
                ds._check_current()  # a holdout declared while this ran: its result is not returned
            self.entry = ds._store.append({"kind": kind, **about, **line}, rows=rows, maxima=maxima)["id"]

    def backtest(self, result) -> None:
        fp, key = _program_key(self.program, self.cols)
        from .sweep import _kind

        if _kind(self.program) == "signal":  # no Sharpe ratio without a score
            row = _row(fp, key)
            self._write("backtest", None, (), 1, trial=_inline(row))
            return
        returns = self.grid.returns(result.equity)
        row = _row(fp, key, returns, len(result.trades))
        self._write("backtest", RETURNS, [returns] if row["counted"] else (), 1, trial=_inline(row))

    # --- a sweep ----------------------------------------------------------------------------
    def reducer(self, freq):
        """What the sweep's workers need to reduce each setting to the dataset's periods, or None when the sweep's
        own per-period returns are those."""
        import pandas as pd

        ds = self.ds
        cut = self.grid.cut
        same = freq == self.grid.freq and not ds._rows.untimed and (cut is None or ds._rows.last < cut)
        if same and freq:
            off = pd.tseries.frequencies.to_offset(freq)
            anchored = off.n != 1 or isinstance(off, (pd.offsets.Tick, pd.offsets.Day))
            same = not anchored or _start_of_day(ds._rows.first, _zone(ds._rows)) == self.grid.origin
        return None if same else self.grid

    def sweep(self, sw, results, keys) -> None:
        """Record a finished sweep: a row per setting, in the sweep's order."""
        from .overfitting import _overlap_block

        measure, block = RETURNS, 1
        if sw.kind == "signal":
            measure, block = _measure(sw._score, sw.horizon), _overlap_block(sw.horizon)
        n = len(sw.settings)
        rows, errors = np.zeros(n, dtype=_ROW), sw.table["error"].tolist()
        trials = []
        same_as = sw._same_as
        for i in range(n):
            if same_as[i] is not None:
                rows[i] = rows[same_as[i]]
                continue
            fp, key = keys[i]
            if results[i] is None:
                rows[i] = _row(fp, key, failed=True)
                continue
            got = results[i].get("ledger")
            if got is None:
                got = (self.grid.score if sw.kind == "signal" else self.grid.series)(sw.returns.iloc[:, i])
            rows[i] = _row(fp, key, got, int(results[i]["stats"].get("trades", 0)))
            if rows[i]["counted"]:
                trials.append(got)
        self._write("sweep", measure, trials, block, rows=(rows, errors, sw.settings))

    # --- what the sweep's own statistics say of the ledger ------------------------------------
    def report(self, best: int | None) -> dict:
        """The ledger's figures for the sweep's best setting, the one ``sw.best()`` picks (None: there is none), for
        ``sw.report()``."""
        led = self.ds.ledger
        read = led._read()
        line, rows = next(((x, tr) for x, (tr, _) in zip(read[0], read[1]) if x["id"] == self.entry), (None, ()))
        if not len(rows):
            raise ValueError("the sweep's trials aren't in the ledger")
        judged = best is not None and rows[best]["counted"]
        got = led._stats(read, measure=line["measure"], chosen=rows[best] if judged else ())
        return {k: got[k] for k in ("n_ledger", "n_all", "n_eff_ledger", "dsr_ledger", "dsr_eff_ledger",
                                    "p_max_ledger", "looks", "since", "untracked",
                                    "holdout")}

    def warn_more(self) -> None:
        """W0929: the sweep's statistics count its settings alone, and the ledger holds more."""
        lines, got, _ = self.ds.ledger._read(quiet=True)
        runs = [(x, tr) for x, (tr, _) in zip(lines, got) if len(tr)]
        own = _distinct_runs([(x, tr) for x, tr in runs if x["id"] == self.entry])
        n = _distinct_runs(runs)
        if n > own:
            _warn(f"W0929: this sweep's DSR and p-value count its {own:,} settings; {self.ds.name}'s ledger holds "
                  f"{n:,} trials: see the ledger's figures in report()")


class _Several:
    """One run on rows that several open datasets hold: a line in the ledger of each."""

    def __init__(self, recorders):
        self.recorders = recorders

    def _each(self, write) -> None:
        """``write(k, recorder)`` for each. A run that one ledger has counted gives its result, though another couldn't
        be written; that one's W0926 says so."""
        for r in self.recorders:
            if not r.untracked:
                r.ds._check_current()  # all of them before any is written
        failed = []
        for k, r in enumerate(self.recorders):
            try:
                write(k, r)
            except OSError as e:
                failed.append((r, e))
        if len(failed) == len(self.recorders):
            raise failed[0][1]
        for r, e in failed:
            self.recorders.remove(r)
            _warn(f"W0926: this run is not in {r.ds.name}'s ledger in {r.ds._store.dir} (but in another of "
                  f"the file's ledgers): {e.strerror or e}; that ledger's counts are low")

    def backtest(self, result) -> None:
        self._each(lambda k, r: r.backtest(result))

    def reducer(self, freq):
        grids = [r.reducer(freq) for r in self.recorders]
        return _Grids(grids) if any(g is not None for g in grids) else None

    def sweep(self, sw, results, keys) -> None:
        def write(k, r):
            r.sweep(sw, [None if x is None else {**x, "ledger": x["ledger"][k] if "ledger" in x else None}
                         for x in results], keys)
        self._each(write)

    def report(self, best: int | None) -> dict:
        return self.recorders[0].report(best)

    def warn_more(self) -> None:
        self.recorders[0].warn_more()


class _Grids:
    """Several datasets' ``_Grid``s; None for one whose periods are the sweep's own."""

    def __init__(self, grids):
        self.grids = grids

    def returns(self, equity) -> list:
        return [None if g is None else g.returns(equity) for g in self.grids]


def _measure(score, horizon) -> str:
    """A score's pool: its name, and its horizon, since the same IC over another horizon is another measure."""
    name = "ic" if getattr(score, "_ic_series", False) else getattr(score, "__name__", None) or type(score).__name__
    return name if horizon is None else f"{name}_h{horizon}"
