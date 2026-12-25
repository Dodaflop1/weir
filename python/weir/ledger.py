"""Tracked datasets and the trial ledger (design 0027).

``weir.dataset(path, track=True, ...)`` opens a data file and keeps a record
next to it, in ``<path>.weir/``, of every backtest and sweep run on it:

    manifest.json      the declaration: the dataset's id and seed, its period grid, its fingerprints
    ledger.jsonl       one line per run, append-only; each line holds the hash of the one before it
    runs/<id>.npz      a sweep's rows, one per setting, and its parameters
    maxima/<pool>.f32  the pooled null maxima of every trial recorded so far, one file per measure

The statistics of design 0017 (the deflated Sharpe ratio, the effective
number of trials, the max-statistic p-value) can then count every trial made
on the data, not one sweep's. A trial's returns are not kept: its Sharpe
ratio, its moments and its part of the pooled maxima are enough (§4.6).

The entry points (``backtest``, ``weir.sweep``) call ``enter`` at their top,
which gives the rows to run and a recorder, and ``done`` before they return.
The rows are exactly ``ds.frame()``'s, so the results are the same bits.
Nothing here is read by an engine, and nothing leaves the machine.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import hashlib
import io
import json
import math
import os
import re
import secrets
import threading
import warnings

import numpy as np

from . import clock, frames
from .diagnostics import WeirWarning

FORMAT = 1
DRAWS = 10_000        # the multiplier draws, B in design 0027 §4.6
RETURNS = "returns"   # the pool of strategies and portfolios; a scored signal's is named after its score
SAMPLED = 1024        # rows of a part of the data whose hashes the manifest keeps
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
    import pandas as pd

    try:
        return int(clock.scalar_us(pd.Timestamp(value) if isinstance(value, (str, _dt.date)) else value, what))
    except (ValueError, TypeError) as e:
        raise ValueError(f"{what} must be a timestamp, not {value!r}: {e}") from None


def _short(us) -> str:
    """A time for a message: the date alone at midnight."""
    text = str(np.datetime64(int(us), "us").astype("datetime64[s]"))
    return text.removesuffix("T00:00:00").replace("T", " ")


# ----------------------------------------------------------------------------- the rows of a frame
class _Rows:
    """A frame with its rows' times (int64 µs, UTC) and, for a panel, its rows' instruments."""

    def __init__(self, frame, us, instruments=None, time_column=None):
        self.frame, self.us, self.instruments, self.time_column = frame, us, instruments, time_column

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

    def columns(self) -> dict:
        kind = frames.frame_kind(self.frame)
        if kind is not None:
            return {str(n): c for n, c in frames.frame_columns(self.frame, kind).items() if n != self.time_column}
        return {str(c): self.frame.iloc[:, j] for j, c in enumerate(self.frame.columns)}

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
            labels, codes = np.unique(np.array([str(x) for x in self.instruments], dtype=object), return_inverse=True)
            part(codes.reshape(-1).astype("<i4").tobytes())
            part("\0".join(labels).encode())
        for name, column in sorted(self.columns().items(), key=lambda kv: kv[0]):
            part(name.encode())
            part(_bits(column))
        return h.hexdigest()


def _index_us(index, name) -> np.ndarray:
    try:
        return clock.to_us(index, "the index").astype(np.int64)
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
    dtype = getattr(column, "dtype", None)
    if getattr(dtype, "kind", None) == "M":  # a time input: whole µs, as the engines get it
        t = np.asarray(column if getattr(dtype, "tz", None) is None else column.dt.tz_convert("UTC").dt.tz_localize(None))
        out = t.astype("datetime64[us]").astype(np.int64).astype(np.float64)
        out[np.isnat(t)] = np.nan
        return out
    try:
        x = np.array(frames.as_float64(column, ""), dtype="<f8")
    except (TypeError, ValueError):
        return None
    x[np.isnan(x)] = np.nan
    return x


def _bits(column) -> bytes:
    x = _values(column)
    if x is not None:
        return x.tobytes()
    return "\0".join(str(v) for v in (column.to_list() if hasattr(column, "to_list") else column.to_pylist())).encode()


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

    def __init__(self, freq, origin, times=None):
        self.freq, self.origin = freq, origin
        self.times = times  # the rows' times, for a frame without an index (Polars, Arrow)

    def _timed(self, series):
        import pandas as pd

        if self.times is not None and not isinstance(series.index, pd.DatetimeIndex) and len(series) == len(self.times):
            return pd.Series(series.to_numpy(), index=pd.DatetimeIndex(self.times.astype("datetime64[us]")))
        return series

    def _resample(self, series):
        import pandas as pd

        off = pd.tseries.frequencies.to_offset(self.freq)
        tz = series.index.tz
        if isinstance(off, pd.offsets.Tick) or (tz is None and isinstance(off, pd.offsets.Day)):
            origin = pd.Timestamp(self.origin, unit="us")
            return series.resample(self.freq, origin=origin if tz is None else origin.tz_localize("UTC").tz_convert(tz))
        return series.resample(self.freq)  # calendar periods: the same wherever the rows start

    def returns(self, equity) -> tuple:
        """``(period starts, returns)`` of an equity curve: the finite ones."""
        import pandas as pd

        e = self._timed(equity).astype(float)
        binned = isinstance(e.index, pd.DatetimeIndex) and bool(self.freq)
        r = (self._resample(e).last() if binned else e).ffill().pct_change()
        gone = e <= 0.0
        if gone.any():  # a ruined account: -100% in the period of its ruin, 0 after it (sweep._ruin_returns)
            p = int(np.flatnonzero((self._resample(gone.astype(float)).max() if binned else gone).to_numpy() > 0)[0])
            r.iloc[p], r.iloc[p + 1:] = -1.0, 0.0
        return self.series(r)

    def series(self, r) -> tuple:
        """The same of a series that is per period already."""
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
        got = self._resample(pd.Series(0.0, index=index)).last().index
        return clock.to_us(got).astype(np.int64)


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

    def rows(self, starts) -> np.ndarray:
        """One row of draws per block start."""
        from .sums import aligned

        starts = [int(s) for s in starts]
        with self.lock:
            new = [s for s in starts if s not in self.at]
            if len(self.at) + len(new) > _CACHED:
                out = aligned((len(starts), DRAWS), np.float32)
                for j, s in enumerate(starts):
                    self.draw(s, out[j])
                return out
            if new:
                need = len(self.at) + len(new)
                if self.made is None or need > len(self.made):
                    more = aligned((max(need, 2 * len(self.at)), DRAWS), np.float32)
                    if self.at:
                        more[:len(self.at)] = self.made[:len(self.at)]
                    self.made = more
                for s in new:
                    self.draw(s, self.made[len(self.at)])
                    self.at[s] = len(self.at)
            at = np.array([self.at[s] for s in starts], dtype=np.int64)
            if len(at) and at[-1] - at[0] == len(at) - 1 and (np.diff(at) == 1).all():
                return self.made[at[0]:at[-1] + 1]
            return self.made[at]


_MULTIPLIERS: dict = {}


def _multipliers(seed: int) -> _Multipliers:
    got = _MULTIPLIERS.get(seed)
    if got is None:
        _MULTIPLIERS.clear()  # one dataset's at a time: 100 MB for ten years of days
        got = _MULTIPLIERS[seed] = _Multipliers(seed)
    return got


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
    os.replace(tmp, path)


def _pool_file(pool: str) -> str:
    """The pool's file: its name, made safe, with a hash when that changed it."""
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", pool)[:60]
    return (safe if safe == pool else f"{safe}-{_sha(pool.encode())[:8]}") + ".f32"


class _Store:
    """The files of one sidecar directory. Everything that writes holds its lock."""

    def __init__(self, path: str):
        self.dir = path
        self.manifest_path = os.path.join(path, "manifest.json")
        self.lines_path = os.path.join(path, "ledger.jsonl")
        self.held = threading.local()
        self._runs: dict = {}  # a run's rows, once read: file name -> (sha256, rows, errors)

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
        """The lock, so no line is half written; without it where the directory can't be written."""
        try:
            ctx = self.lock()
            ctx.__enter__()
        except OSError:
            yield
            return
        try:
            yield
        finally:
            ctx.__exit__(None, None, None)

    # --- the manifest ---------------------------------------------------------------------
    def manifest(self) -> dict | None:
        try:
            with open(self.manifest_path, "rb") as f:
                m = json.loads(f.read())
        except FileNotFoundError:
            return None
        except ValueError as e:
            raise ValueError(f"{self._name('manifest.json')} is damaged: {e}") from None
        if m.get("format") != FORMAT:
            raise ValueError(f"{self._name('manifest.json')} is in format {m.get('format')}; this Weir reads format "
                             f"{FORMAT}")
        return m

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
        """``(lines, problems)``: every line that can be read, and what is wrong with the files, as text."""
        with self._reading():
            raw = self._raw()
            manifest = self._sha_of("manifest.json")
            pools = self._held_now()
        whole, _, torn = raw.rpartition(b"\n")
        pieces = whole.split(b"\n") if whole else []
        lines, problems = [], []
        prev, at, said, held = "", 0, None, {}
        for n, piece in enumerate(pieces, 1):
            line = _parse(piece)
            if line is None:
                problems.append(f"the ledger's line {n} was edited or damaged")
            else:
                if line.get("prev") != prev:
                    problems.append(f"the ledger's line {n} doesn't follow line {n - 1}: lines were edited, removed "
                                    "or reordered" if n > 1 else "the ledger's first lines are missing")
                problems += line.get("problems", ())
                if line.get("kind") == "acknowledge" and line.get("ledger") == _sha(raw[:at]):
                    problems = []  # seen, and nothing before it has changed since
                said = line.get("manifest", said)
                held = line.get("maxima", {})
                line["n"] = n
                lines.append(line)
            prev, at = _sha(piece), at + len(piece) + 1
        if torn:
            problems.append(f"the ledger's last line was cut off ({len(torn)} bytes) and is left out")
        if manifest != said:
            problems.append("the manifest isn't the one the ledger recorded")
        problems += [f"the pooled maxima in maxima/{n} aren't the ones the ledger recorded"
                     for n in sorted(held) if pools.get(n) != held[n]]
        return lines, problems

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
        ``maxima`` (``{pool: a run's own maxima}``, pooled here), then ``files`` (name -> bytes). ``manifest``, a new
        one, is written last. If a write fails, the files are put back and the error is raised."""
        undo: list = []

        def put(name: str, data: bytes) -> str:
            path = os.path.join(self.dir, *name.split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            old = None
            with contextlib.suppress(FileNotFoundError), open(path, "rb") as f:
                old = f.read()
            undo.append((path, old))
            _replace(path, data)
            return _sha(data)

        with self.lock():
            last, size, torn = self._tail()
            before = _parse(last)
            if before is None:  # none yet, or edited (its reader says so): the numbering still goes on
                before = {"id": self._raw()[:size].count(b"\n"), "maxima": self._held_now()} if last else {}
            problems = []
            if torn:
                problems.append(f"the ledger's line {before.get('id', 0) + 1} was cut off ({torn} bytes) and was "
                                "dropped")
            n = before.get("id", 0) + 1
            line = {"id": n, "time": _now(), **line}
            line["weir"] = _version()
            held = {**before.get("maxima", {}), **line.get("maxima", {})}  # every pool's file, by its hash
            try:
                if rows is not None:
                    name = f"runs/{n:06d}.npz"
                    line["runs"], line["runs_sha256"] = name, put(name, _pack(*rows))
                for pool, own in (maxima or {}).items():
                    file = _pool_file(pool)
                    pooled, sha = self._pooled(file)
                    if sha != held.get(file):  # said here, before this line vouches for the file
                        problems.append(f"the pooled maxima in maxima/{file} weren't the ones the ledger recorded")
                    held[file] = put(f"maxima/{file}", np.maximum(pooled, own).astype("<f4").tobytes())
                for name, data in (files or {}).items():
                    put(name, data)
                if manifest is not None:
                    line["manifest"] = _sha(self.text(manifest))
                if problems:
                    line["problems"] = problems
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
                for path, old in reversed(undo):
                    with contextlib.suppress(OSError):
                        if old is None:
                            os.remove(path)
                        else:
                            _replace(path, old)
                if isinstance(e, OSError):
                    raise OSError(e.errno, f"the ledger in {os.path.basename(self.dir)} couldn't be written, so "
                                           f"nothing is returned: {e.strerror or e}") from e
                raise
            if manifest is not None:
                _replace(self.manifest_path, self.text(manifest))
        for p in problems if line["kind"] != "acknowledge" else ():
            _warn(f"W0926: {p}; {_ACK}")
        return line

    def _held_now(self) -> dict:
        return {n: self._sha_of(f"maxima/{n}") for n in sorted(self._listing("maxima")) if n.endswith(".f32")}

    def _pooled(self, file: str) -> tuple:
        """``(the pooled maxima, the file's sha256)``; nothing pooled yet, or a file of another size, is -inf."""
        try:
            with open(os.path.join(self.dir, "maxima", file), "rb") as f:
                data = f.read()
        except FileNotFoundError:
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
        try:
            with open(os.path.join(self.dir, *line["runs"].split("/")), "rb") as f:
                data = f.read()
        except FileNotFoundError:
            data = b""
        if _sha(data) != line["runs_sha256"]:
            return np.zeros(0, dtype=_ROW), [], (f"{line['runs']} {'was edited' if data else 'is missing'}: the "
                                                 f"trials of the ledger's line {line['n']} are left out")
        got = self._runs.get(line["runs"])
        if got is None or got[0] != line["runs_sha256"]:
            with np.load(io.BytesIO(data), allow_pickle=False) as z:
                got = self._runs[line["runs"]] = (line["runs_sha256"], z["rows"], [e or None for e in z["errors"].tolist()])
        return got[1], got[2], None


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
        got = json.dumps(v) if isinstance(v, (bool, int, float, str, type(None))) else json.dumps(f"<{type(v).__name__}>")
        return got if len(got) <= 200 else got[:197] + "..."

    table = np.array([[text(s[k]) if k in s else "" for k in names] for s in settings], dtype=np.str_)
    out = io.BytesIO()
    np.savez_compressed(out, rows=rows, errors=np.array([(e or "")[:500] for e in errors], dtype=np.str_),
                        parameters=np.array([str(n) for n in names], dtype=np.str_), settings=table)
    return out.getvalue()


# ----------------------------------------------------------------------------- the dataset
def _who(who) -> str:
    who = who if who is not None else os.environ.get("WEIR_WHO")
    if not isinstance(who, str) or not who.strip():
        raise ValueError("say who is doing this: who=\"...\", or the environment variable WEIR_WHO (any name, handle "
                         "or initials; it is written in the ledger)")
    return who


def dataset(path, *, track: bool = False, freq=None, periods=None, block=None, who=None, tag=None, loader=None,
            ledger_dir=None) -> "Dataset":
    """Open a data file, and with ``track=True`` keep a record of every
    backtest and sweep run on it (design 0027).

    ``path``: a Parquet file, a CSV file (its first column the
    timestamps), or any file with ``loader=``, a function from the path to a
    pandas, Polars or Arrow frame. The rows are one instrument's, indexed by
    time, or a long panel's, indexed by (timestamp, instrument).

    ``track=True`` creates ``<path>.weir/`` next to the file, which holds the
    ledger. Once it exists, ``weir.dataset(path)`` is enough: every run on the
    dataset is recorded, and ``ds.ledger.stats()`` and ``sw.report()`` count
    every trial made on this data. Without it, the dataset is a plain loader
    and nothing is written. ``ledger_dir=`` puts the record in another
    directory, for data that can't be written next to.

    ``freq``, ``periods``: the period grid of the ledger's statistics, as
    ``stats()`` takes them (default ``"B"`` and 252). ``block``: periods per
    multiplier block, for returns that depend on their neighbours (default 1).
    They are fixed when tracking starts. ``who``: your name, handle or
    initials, written in the ledger when tracking starts (or set
    ``WEIR_WHO``). ``tag``: a label for the runs made through this object.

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
        given = [k for k, v in (("freq", freq), ("periods", periods), ("block", block), ("who", who), ("tag", tag),
                                ("ledger_dir", ledger_dir)) if v is not None]
        if given:
            raise ValueError(f"{given[0]}= is for a tracked dataset, and {name} isn't tracked: add track=True")
    read = _load if loader is None else loader
    rows = _Rows.of(read(path), name)
    if not len(rows):
        raise ValueError(f"{name} has no rows")
    if manifest is None and not track:
        return Dataset._make(name, rows, None, None, None)
    if manifest is None:
        manifest = _declare(store, name, rows, "B" if freq is None else freq, 252 if periods is None else periods,
                            1 if block is None else block, _who(who))
    else:
        for k, v in (("freq", freq), ("periods", periods), ("block", block)):
            if v is not None and v != manifest[k]:
                raise ValueError(f"{name} is tracked with {k}={manifest[k]!r}, not {v!r}: it was fixed when tracking "
                                 f"started, on {manifest['time'][:10]}")
        _reopen(store, manifest, name, rows, ledger_dir is not None)
    return Dataset._make(name, rows, store, manifest, tag)


def _declare(store, name, rows, freq, periods, block, who) -> dict:
    """Start tracking: the directory, the manifest and the ledger's first line."""
    import pandas as pd

    if freq is not None:
        try:
            pd.tseries.frequencies.to_offset(freq)
        except ValueError:
            raise ValueError(f"freq= must be a pandas frequency such as \"D\", as stats() takes it, or None, not "
                             f"{freq!r}") from None
        if not isinstance(freq, str):
            raise TypeError(f"freq= must be a string such as \"D\", not {freq!r}")
    for what, v in (("periods", periods), ("block", block)):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1:
            raise ValueError(f"{what}= must be a whole number of at least 1, not {v!r}")
    os.makedirs(store.dir, exist_ok=True)
    with store.lock():
        if (found := store.manifest()) is not None:  # another process got here first
            return found
        lines = store.read()[0]
        if [x["kind"] for x in lines] not in ([], ["declare"]):
            raise ValueError(f"{store._name('ledger.jsonl')} has records but no manifest.json beside it: put it back, "
                             "or move the directory away to start a new ledger")
        if lines:  # a declaration cut short before its manifest: start again
            os.remove(store.lines_path)
        tz = _zone(rows)
        origin = _start_of_day(rows.first, tz)
        fp = rows.fingerprint()
        manifest = {
            "format": FORMAT, "weir": _version(), "time": _now(), "name": name, "id": secrets.token_hex(8),
            "seed": f"{secrets.randbits(64):016x}", "freq": freq, "periods": int(periods), "block": int(block),
            "origin": _iso(origin), "first": _iso(_Grid(freq, origin).labels(rows.us[rows.us < rows.first + 1], tz)[0]),
            "from": _iso(rows.first), "rows": {"visible": len(rows)}, "fingerprints": {"visible": fp, "holdout": None, "all": fp},
            "holdouts": [],
        }
        manifest["sample"] = {"visible": _sample(rows, manifest["id"])}
        store.append({"kind": "declare", "who": who, **_about(rows, fp)}, manifest=manifest)
    return manifest


def _zone(rows):
    import pandas as pd

    if not isinstance(rows.frame, pd.DataFrame):
        return None
    index = rows.frame.index
    return getattr(index.levels[0] if isinstance(index, pd.MultiIndex) else index, "tz", None)


def _start_of_day(us: int, tz) -> int:
    import pandas as pd

    t = pd.Timestamp(int(us), unit="us", tz="UTC")
    t = t.tz_localize(None) if tz is None else t.tz_convert(tz)
    return int(clock.scalar_us(t.normalize()))


def _about(rows, fp: str) -> dict:
    """What a line says of the rows it speaks of: their fingerprint, their number and their time range."""
    return {"data": fp, "rows": len(rows), "from": _iso(rows.first), "to": _iso(rows.last)}


def _sample(rows, salt: str) -> dict:
    """Up to ``SAMPLED`` rows, evenly spaced in time: their times, instruments and each column's 64-bit hashes."""
    order = np.argsort(rows.us, kind="stable")
    at = order[np.unique(np.linspace(0, len(order) - 1, min(SAMPLED, len(order))).astype(np.int64))]
    out = {"t": rows.us[at].tolist(), "columns": {n: h for n, h in _hashes(rows, at, salt).items()}}
    if rows.instruments is not None:
        out["instrument"] = [str(x) for x in rows.instruments[at]]
    return out


def _hashes(rows, at, salt: str, names=None) -> dict:
    """Column name -> the 64-bit hash of its value on each of the rows ``at`` (numeric columns). Salted with the
    dataset's id, so equal values in two datasets don't look alike."""
    out = {}
    for name, column in rows.columns().items():
        if names is not None and name not in names:
            continue
        x = _values(column)
        if x is not None:
            key = salt.encode()
            out[name] = [hashlib.blake2b(v.tobytes(), digest_size=8, key=key).hexdigest() for v in x[at]]
    return out


def _matches(rows, sample: dict, salt: str) -> tuple:
    """``(sampled rows found in these rows by time and instrument, how many of them hold the same values)``. Columns
    are compared by name; one that is constant over the sample says nothing, and is left out."""
    told = {n: h for n, h in sample["columns"].items() if len(set(h)) > 1}
    shared = [n for n in rows.columns() if n in told]
    if not shared or (rows.instruments is not None) != ("instrument" in sample):
        return 0, 0
    t = np.asarray(sample["t"], dtype=np.int64)
    near = np.flatnonzero(np.isin(rows.us, t))
    if rows.instruments is None:
        where = {(int(rows.us[i]),): i for i in near}
        keys = [(int(x),) for x in t]
    else:
        where = {(int(rows.us[i]), str(rows.instruments[i])): i for i in near}
        keys = [(int(x), i) for x, i in zip(t, sample["instrument"])]
    found = [(j, where[k]) for j, k in enumerate(keys) if k in where]
    if not found:
        return 0, 0
    got = _hashes(rows, np.array([i for _, i in found]), salt, shared)
    same = sum(all(got[n][m] == told[n][j] for n in got) for m, (j, _) in enumerate(found)) if got else 0
    return len(found), same


def _reopen(store, manifest, name, rows, elsewhere: bool) -> None:
    """An existing ledger against the data as it is now: unchanged, rows added at the end, or revised (W0925)."""
    fp = rows.fingerprint()
    with store.lock() if os.access(store.dir, os.W_OK) else contextlib.nullcontext():
        lines, problems = store.read()
        known = next((x for x in reversed(lines) if x["kind"] in ("declare", "revise")), None)
        if known is not None and known["data"] != fp:
            old = rows.us <= _us(known["to"])
            grown = bool(old.any()) and not old.all() and rows.cut(old).fingerprint() == known["data"]
            if not grown:
                found, same = _matches(rows, manifest["sample"]["visible"], manifest["id"])
                if elsewhere and 2 * same < max(found, 1):
                    raise ValueError(f"the ledger in {os.path.basename(store.dir)} is of other data: it was made for "
                                     f"rows with fingerprint {known['data'][:16]}, and {name}'s is {fp[:16]}")
            store.append({"kind": "revise", "change": "appended" if grown else "revised", "was": known["data"],
                          **_about(rows, fp)})
            if not grown:
                _warn(f"W0925: the data in {name} changed since {known['time'][:10]} (fingerprint "
                      f"{known['data'][:16]} is now {fp[:16]}): trials on both are counted")
    for p in problems:
        _warn(f"W0926: {p}; {_ACK}")


class Dataset:
    """A data file opened with ``weir.dataset`` (design 0027). Pass it where a
    frame goes: ``strategy.backtest(ds)``, ``weir.sweep(make, ds, ...)``.

    ``name``: the file's name. ``tracked``: whether its runs are recorded.
    ``ledger``: the record of them. ``fingerprint``: the first 16 digits of the
    sha256 of its rows' content, which a change of file format keeps and a
    change of one value doesn't."""

    def __init__(self):
        raise TypeError("a Dataset is made by weir.dataset(...)")

    @classmethod
    def _make(cls, name, rows, store, manifest, tag, whole=None) -> "Dataset":
        self = object.__new__(cls)
        self._rows, self._store, self._manifest = rows, store, manifest
        self._whole = rows if whole is None else whole  # a view's grid is the whole dataset's
        self._name, self._tag, self._fp = name, tag, None
        return self

    @property
    def name(self) -> str:
        return self._name

    @property
    def tracked(self) -> bool:
        return self._store is not None

    @property
    def fingerprint(self) -> str:
        return self._sha()[:16]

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
        native = frames.frame_kind(self._rows.frame) is not None
        return _Grid(self._manifest["freq"], _us(self._manifest["origin"]), self._rows.us if native else None)

    def _blocks(self, pool: str, block: int) -> dict:
        """``_maxima``'s grid arguments, needed only for blocks of several periods."""
        if block <= 1:
            return {}
        us = self._whole.us
        if pool != RETURNS:  # a score's periods are its own: the rows' distinct times
            return {"grid": np.unique(us), "first": _us(self._manifest["from"])}
        return {"grid": self._grid().labels(us, _zone(self._whole)), "first": _us(self._manifest["first"])}

    def __len__(self) -> int:
        return len(self._rows)

    def __repr__(self) -> str:
        r = self._rows
        state = "tracked" if self.tracked else "not tracked"
        return (f"<weir dataset {self._name}: {len(r):,} rows, {_short(r.first)} to {_short(r.last)}, fingerprint "
                f"{self.fingerprint}, {state}>")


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
            rows.append({"time": pd.Timestamp(line["time"]), "kind": line["kind"], "data": line.get("data", "")[:16],
                         "rows": line.get("rows"), "from": _stamp(line.get("from")), "to": _stamp(line.get("to")),
                         "measure": line.get("measure"), "trials": len(tr), "counted": int(tr["counted"].sum()),
                         "tag": line.get("tag"), "who": line.get("who"), "reason": line.get("reason"),
                         "weir": line.get("weir")})
        out = pd.DataFrame(rows, index=pd.Index([x["id"] for x in lines], name="entry"),
                           columns=["time", "kind", "data", "rows", "from", "to", "measure", "trials", "counted",
                                    "tag", "who", "reason", "weir"])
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
            raw = store._raw()
            whole = raw[:raw.rfind(b"\n") + 1]
            store.append({"kind": "acknowledge", "reason": reason, "seen": problems, "ledger": _sha(whole),
                          "manifest": store._sha_of("manifest.json"),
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

        Also ``program`` (its fingerprint), ``sharpe`` (per period),
        ``periods``, ``measure``, ``tag``, ``since`` (the first run's time)
        and ``V_ledger`` (the variance of the trials' Sharpe ratios).

        ``tag=`` counts only the runs made with that tag. That is a subset
        of the search, so it reads better than it is; the pooled maxima can't
        be split, so what needs them (``p_max_ledger``, ``n_eff_ledger``,
        ``dsr_eff_ledger``) is NaN."""
        return self._stats(self._read(), program=program, tag=tag, measure=measure)

    def _stats(self, read, program=None, tag=None, measure=None, chosen=None, sweep: int | None = None) -> dict:
        from .overfitting import _ledger_statistics

        lines, got, _ = read
        runs = [(x, tr) for x, (tr, _) in zip(lines, got) if len(tr) and (tag is None or x.get("tag") == tag)]
        if tag is not None and not runs:
            raise ValueError(f"no run in the ledger has the tag {tag!r}")
        pools = list(dict.fromkeys(x["measure"] for x, tr in runs if x.get("measure") and tr["counted"].any()))
        if measure is None:
            measure = RETURNS if RETURNS in pools or not pools else pools[0]
        elif measure not in pools:
            raise ValueError(f"no counted trial in the ledger has the measure {measure!r}"
                             + (f"; it has {', '.join(map(repr, pools))}" if pools else ""))
        mine = [(x, tr) for x, tr in runs if x.get("measure") == measure]
        every = np.concatenate([tr for _, tr in mine]) if mine else np.zeros(0, dtype=_ROW)
        entry = np.concatenate([np.full(len(tr), x["id"]) for x, tr in mine]) if mine else np.zeros(0, np.int64)
        ok = np.flatnonzero(every["counted"])
        _, first = np.unique(every["returns"][ok].copy().view("S32").reshape(-1), return_index=True)
        C = every[ok[np.sort(first)]]
        if chosen is not None:
            row = chosen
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
            if sweep is not None:
                pick = pick[entry[pick] == sweep]
            row = every[pick[np.argmax(every["sharpe"][pick])]] if len(pick) else None
        M = None
        if tag is None:
            pooled, _ = self._store._pooled(_pool_file(measure))
            M = pooled.astype(np.float64) if np.isfinite(pooled).all() else None
        looks = [x for x in lines if x["kind"] in LOOKS and (tag is None or x.get("tag") == tag)]
        out = {"program": None, "sharpe": math.nan, "periods": 0, "measure": measure, "tag": tag}
        if row is not None:
            out.update(program=f"{int(row['program']):016x}" if row["program"] else None, sharpe=float(row["sharpe"]),
                       periods=int(row["periods"]))
        out.update(_ledger_statistics(C["sharpe"], M, None if row is None else (
            float(row["sharpe"]), int(row["periods"]), float(row["skew"]), float(row["kurtosis"]))))
        out["n_all"] = _distinct_runs(runs)
        out["looks"] = len(looks)
        out["since"] = None if not looks else _stamp(looks[0]["time"])
        return out

    def __repr__(self) -> str:
        lines, got, _ = self._read()
        looks = sum(x["kind"] in LOOKS for x in lines)
        n = _distinct_runs([(x, tr) for x, (tr, _) in zip(lines, got) if len(tr)])
        return f"<weir ledger of {self._manifest['name']}: {n:,} trials in {looks:,} runs>"


LOOKS = ("backtest", "sweep")  # the lines that are a look at the data


def _stamp(text):
    import pandas as pd

    return pd.NaT if text is None else pd.Timestamp(text)


def _distinct_runs(runs) -> int:
    """How many different (program, rows) the lines hold: a repeat is one. A trial without a program's hash (a setting
    that failed, a program without a text) is told apart by its returns, or counts alone."""
    seen = set()
    for x, tr in runs:
        data = x.get("data", "")
        for j, (key, sha) in enumerate(zip(tr["key"], tr["returns"])):
            seen.add((key.tobytes(), data) if key.any() else (sha.tobytes(), data) if sha.any() else (x["id"], j))
    return len(seen)


# ----------------------------------------------------------------------------- the entry points' hooks
_INSIDE = threading.local()


@contextlib.contextmanager
def inside():
    """Runs made in here belong to a run that is recorded as a whole (a sweep's settings, a control's runs), or rerun
    a recorded one: they record nothing (design 0027, D3)."""
    _INSIDE.depth = getattr(_INSIDE, "depth", 0) + 1
    try:
        yield
    finally:
        _INSIDE.depth -= 1


def enter(program, data, cols=None) -> tuple:
    """``(the rows to run on, the run's recorder or None)``: a dataset's frame, or ``data`` as it is. ``program`` is
    None for a sweep."""
    if not isinstance(data, Dataset):
        return data, None
    if data._store is None or getattr(_INSIDE, "depth", 0) or getattr(program, "_entries_from_data", False):
        return data._rows.frame, None  # a `with_entries()` probe is the random-entry control's: it chooses nothing
    return data._rows.frame, _Recorder(data, program, cols or {})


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

    def __init__(self, ds: Dataset, program, cols):
        self.ds, self.program, self.cols = ds, program, cols
        self.grid = ds._grid()
        self.entry = None  # the ledger's line, once written

    def _write(self, kind: str, measure, trials, block: int, **line) -> None:
        """``trials``: ``(row, (period starts, returns))`` of the counted ones, for the pooled maxima."""
        ds = self.ds
        maxima = None
        if trials:
            block = max(block, ds._manifest["block"])
            maxima = {measure: _maxima(trials, int(ds._manifest["seed"], 16), block, **ds._blocks(measure, block))}
        about = {**_about(ds._rows, ds._sha()), "measure": measure}
        if ds._tag is not None:
            about["tag"] = ds._tag
        rows = line.pop("rows", None)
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

        ds, frame = self.ds, self.ds._rows.frame
        same = freq == self.grid.freq and frames.frame_kind(frame) is None
        if same and freq:
            off = pd.tseries.frequencies.to_offset(freq)
            anchored = isinstance(off, (pd.offsets.Tick, pd.offsets.Day))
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
                got = self.grid.series(sw.returns.iloc[:, i])
            rows[i] = _row(fp, key, got, int(results[i]["stats"].get("trades", 0)))
            if rows[i]["counted"]:
                trials.append(got)
        self._write("sweep", measure, trials, block, rows=(rows, errors, sw.settings))

    # --- what the sweep's own statistics say of the ledger ------------------------------------
    def report(self) -> dict:
        """The ledger's figures for the sweep's best trial, for ``sw.report()``."""
        led = self.ds.ledger
        read = led._read()
        line = next((x for x in read[0] if x["id"] == self.entry), None)
        if line is None:
            raise ValueError("the sweep's line isn't in the ledger")
        got = led._stats(read, measure=line["measure"] if self._counted(read) else None, sweep=self.entry)
        return {k: got[k] for k in ("n_ledger", "n_all", "n_eff_ledger", "dsr_ledger", "dsr_eff_ledger",
                                    "p_max_ledger", "looks", "since")}

    def _counted(self, read) -> bool:
        return any(x["id"] == self.entry and tr["counted"].any() for x, (tr, _) in zip(read[0], read[1]))

    def warn_more(self) -> None:
        """W0929: the sweep's statistics count its settings alone, and the ledger holds more."""
        lines, got, _ = self.ds.ledger._read(quiet=True)
        runs = [(x, tr) for x, (tr, _) in zip(lines, got) if len(tr)]
        own = _distinct_runs([(x, tr) for x, tr in runs if x["id"] == self.entry])
        n = _distinct_runs(runs)
        if n > own:
            _warn(f"W0929: this sweep's DSR and p-value count its {own:,} settings; {self.ds.name}'s ledger holds "
                  f"{n:,} trials: see the ledger's figures in report()")


def _measure(score, horizon) -> str:
    """A score's pool: its name, and its horizon, since the same IC over another horizon is another measure."""
    name = "ic" if getattr(score, "_ic_series", False) else getattr(score, "__name__", None) or type(score).__name__
    return name if horizon is None else f"{name}_h{horizon}"
