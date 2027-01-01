"""Backtests over data larger than memory, read in chunks (design 0032).

A backtest of a :class:`Chunks` source runs the same program over the same rows as one of the whole frame, chunk
after chunk, with the kernels' state kept in between (the engines' ``batch_run()``), so every output has the same
bits. This module holds what goes around that:

* the sources: ``read_parquet`` and ``chunks`` (D1, D9, D10);
* the pre-pass over a panel's keys, for what needs the whole history: the lanes' order, the delistings, W0901 and
  W0902, and the numbering of ``Category`` labels (D7);
* the result, ``ChunkedResult``, which keeps only what grows with instruments, trades and days (D5). Its trades,
  fills and warnings come from the code of the whole-frame results, given the few rows they read (``_Kept``).

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import sys
import warnings
import zlib
from types import SimpleNamespace

import numpy as np

from . import categories, checks, clock, cs_checks, engine_py, frames, index_order, ledger, order_checks, orders, panel, scaling, ticks
from .diagnostics import WeirWarning
from .relative import from_opening, resampled, stats

DAY_US = 86_400_000_000
LABELS_TWICE = "a `Category` input holds labels, numbered over the whole history"
CHUNK_ROWS = 1_000_000
FEW_ROWS = 1 << 16  # of a file, read again to compare them with a tracked dataset's
BUFFER = 1 << 16  # bytes read at a time from each column of a Parquet file
SORT_HINT = ("a source read in chunks is read in order and never sorted: write the dataset sorted by time first, "
             "e.g. with Polars, `pl.scan_parquet(path).sort(\"t\").sink_parquet(new)`, or with "
             "`pyarrow.dataset.dataset(path).sort_by(\"t\")`")


# --- the sources (D1) ---------------------------------------------------------------------------------------
class Chunks:
    """Data for ``backtest``, read in chunks and in time order: what ``weir.read_parquet`` and ``weir.chunks``
    return (design 0032). Iterating gives the chunks: Arrow record batches from ``read_parquet``, the frames as
    given from ``weir.chunks``. ``schema`` and ``num_rows`` are the dataset's, from its metadata; None when they
    aren't known without reading it."""

    schema = None
    num_rows = None
    _again = True  # whether it can be read more than once

    def __init__(self, iterable):
        self._iterable = iterable
        try:
            one = iter(iterable)
            self._again = one is not iterable and iter(iterable) is not one  # an object can keep its generator
        except TypeError:
            raise TypeError(f"weir.chunks takes an iterable of frames, not {type(iterable).__name__}") from None
        if hasattr(iterable, "columns") or isinstance(iterable, (dict, str, bytes)):
            raise TypeError(f"weir.chunks takes an iterable of frames (a list or a generator), not one "
                            f"{type(iterable).__name__}")

    def __iter__(self):
        return iter(self._iterable)

    def _frames(self, prog=None, names=None, lanes=0):
        """The chunks to run ``prog`` on; ``names``, if given, are the only columns read (beside the index)."""
        return iter(self)

    def _ends(self):
        """The index of the first and of the last row, as pandas indexes, or None when only a pass can tell."""
        return None

    def __repr__(self) -> str:
        return f"<weir chunks of {type(self._iterable).__name__}>"


def chunks(iterable) -> Chunks:
    """Any iterable of frames as a source for ``backtest``, in time order, one chunk per frame: pandas DataFrames,
    Polars DataFrames or Arrow tables and record batches (design 0032). The frames continue each other: together
    they are the frame a whole backtest would take, and the results are the same bits.

    A list, or any object that can be iterated twice, works everywhere. A generator can be read only once, so it
    works for a signal, but not where the data is read twice: a panel, a ``Category`` input of labels, or a
    strategy or portfolio on dated bars. See ``weir.read_parquet`` for Parquet files."""
    return Chunks(iterable)


def read_parquet(path, *, columns=None, chunk_rows=CHUNK_ROWS, filters=None, memory=None) -> Chunks:
    """A Parquet dataset as a source for ``backtest``, read ``chunk_rows`` rows at a time, so that a history larger
    than memory runs in a bounded amount of it (design 0032). Needs pyarrow.

    ``path`` is a file, a directory (its files in the order of their names) or a list of files, in the order given.
    The rows must be in time order; within a timestamp, a panel's instruments may come in any order. ``columns``
    limits the columns read (by default, the ones the backtest needs) and ``filters`` the rows, as in
    ``pyarrow.parquet.read_table``.

    The index is the one pandas wrote: a file written by ``df.to_parquet(path)`` with a DatetimeIndex, or with a
    (timestamp, instrument) MultiIndex for a panel, gives the backtest ``pd.read_parquet(path)`` would. A file
    without one is a frame without an index.

    A tracked dataset's file (``weir.dataset``) is refused: a run in chunks can't be recorded in its ledger.

    The folders of a partitioned dataset, such as ``day=1/x.parquet``, give a column each (``day``), as they do for
    ``pd.read_parquet``.

    ``memory``, such as ``"2GB"``, picks ``chunk_rows`` for the program instead, so that the backtest adds about that
    much. It is planned from an estimate, with half as much again to spare, and is not a limit. The estimate assumes few
    trades, because their number isn't known before: a trade takes about 900 bytes more, each fill beyond its first two
    another 900, a portfolio's fill about 1,200 and its rebalance about 40. A million fills are about 1 GB.
    pyarrow reads a row group's columns at a time, so a file written in row groups much larger than a chunk needs
    more."""
    return _Parquet(path, columns, chunk_rows, filters, memory)


_SIZE = re.compile(r"\s*(\d+(?:\.\d+)?)\s*([KMGT]?)B\s*", re.I)


def _bytes(memory) -> int:
    m = _SIZE.fullmatch(memory) if isinstance(memory, str) else None
    size = float(m[1]) * 1000 ** " KMGT".index(m[2].upper() or " ") if m else 0
    if size < 1:
        raise ValueError(f"memory= takes a size such as \"2GB\" or \"500MB\", not {memory!r}")
    return int(size)


class _Parquet(Chunks):
    def __init__(self, path, columns, chunk_rows, filters, memory):
        try:
            import pyarrow.dataset as ds
            import pyarrow.parquet as pq
        except ImportError as e:
            raise ImportError("weir.read_parquet needs pyarrow: `pip install \"weir-signals[arrow]\"`") from e
        if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, (int, np.integer)) or chunk_rows < 1:
            raise ValueError(f"chunk_rows must be a whole number of at least 1, not {chunk_rows!r}")
        self.chunk_rows = int(chunk_rows)
        self._memory = None if memory is None else _bytes(memory)
        self._columns = None if columns is None else list(columns)
        self._filter = pq.filters_to_expression(filters) if isinstance(filters, (list, tuple)) else filters
        one = isinstance(path, (str, os.PathLike))
        self._path = os.fspath(path) if one else [os.fspath(p) for p in path]
        if one and not os.path.exists(self._path):
            raise FileNotFoundError(f"no such file or directory: {self._path}")
        self._file = self._path if one and os.path.isfile(self._path) else None
        if self._file is None:
            # `day=1/x.parquet`: a column `day`, as `pd.read_parquet` reads it
            hive = ds.HivePartitioning.discover(infer_dictionary=True)
            found = (_folder(self._path, hive) if one else
                     ds.dataset(self._path, format="parquet", partitioning=hive))
            values = {f.path: f.partition_expression for f in found.get_fragments()}
            files = sorted(values) if one else list(found.files)
            if not files:
                raise FileNotFoundError(f"no Parquet file in {self._path!r}")
        else:
            files, values = [self._file], {}
        self._files = files      # those found now: every reading reads the same ones
        self._values = values    # what a file's folders say of its rows
        self.schema = pq.read_schema(files[0])
        if self._file is None:
            for field in found.schema:
                if field.name not in self.schema.names:
                    self.schema = self.schema.append(field)
        self.num_rows = None
        if filters is None:
            self.num_rows = sum(pq.read_metadata(f).num_rows for f in files)

    def __iter__(self):
        return self._frames()

    def _frames(self, prog=None, names=None, lanes=0):
        import pyarrow as pa
        rows = self.chunk_rows
        if self._memory is not None and prog is not None:
            rows = self._rows_for(prog, lanes)
        read = self._columns
        if names is not None:
            index = _arrow_index(self.schema)
            missing = [] if read is None else [n for n in index if n not in read]
            if missing:
                raise ValueError(f"columns= leaves out the index column{'s' * (len(missing) > 1)} {missing}")
            read = [n for n in self.schema.names if n in names and (read is None or n in read) or n in index]
        # nothing here outlives the chunk it is part of: the next one is read once the last one is let go
        held, n = [], 0
        for batch in self._batches(read, rows):
            while batch is not None and n + batch.num_rows >= rows:
                take = rows - n
                ready = _joined(pa, held + [batch.slice(0, take)])
                batch, held, n = batch.slice(take) if take < batch.num_rows else None, [], 0
                yield ready
                del ready
                pa.default_memory_pool().release_unused()
            if batch is not None and batch.num_rows:
                held.append(batch)
                n += batch.num_rows
            del batch
        if held or not self.num_rows and self.num_rows is not None:
            yield _joined(pa, held) if held else pa.RecordBatch.from_pylist([], schema=_subset(pa, self.schema, read))

    def _with(self, names):
        """The rows again, a few at a time, with these columns of the files, whatever ``columns=`` leaves out, and the
        times: what ``ledger.ChunkWatch`` compares before it refuses them."""
        import pyarrow as pa
        index = _arrow_index(self.schema)
        read = [f.name for f in self.schema if f.name in names or f.name in index or pa.types.is_temporal(f.type)]
        for batch in self._batches(read, FEW_ROWS):
            yield _Piece(batch)

    def _rows_for(self, prog, lanes) -> int:
        """The rows of a chunk for ``memory=``: half as much again as ``about`` says must fit in it."""
        panel_ = len(_arrow_index(self.schema)) == 2
        fixed = about(prog, 0, panel_, lanes)
        rows = int((self._memory / MARGIN - fixed) / (about(prog, 1, panel_, lanes) - fixed))
        if rows < LEAST_ROWS:
            least = math.ceil(MARGIN * about(prog, LEAST_ROWS, panel_, lanes) / 1e6)
            what = f" on {lanes:,} instruments" if lanes else ""
            raise ValueError(f"memory= is too little for `{prog.name}`{what}: chunks of {LEAST_ROWS:,} rows take about "
                             f"{least} MB, with the margin kept for what can't be known before. Give at least "
                             f"\"{least}MB\"")
        return rows

    def _batches(self, read, rows):
        """The dataset's record batches of at most ``rows`` rows. ``pre_buffer`` is off on both paths (D10): with
        pyarrow's default every column chunk read is kept until the last one. Its other default,
        a row group's whole column chunks at once, is replaced by a small buffer. The scanner also reads ahead of a
        slower backtest, so it is given one row group at a time. Several
        threads decode a file's columns only for large chunks, where the memory they keep is small beside the
        chunk's."""
        import pyarrow.dataset as ds
        import pyarrow.fs as fs
        import pyarrow.parquet as pq
        if self._file is not None and self._filter is None:
            with pq.ParquetFile(self._file, pre_buffer=False, buffer_size=BUFFER) as f:
                yield from f.iter_batches(batch_size=rows, columns=read, use_threads=rows >= CHUNK_ROWS)
            return
        options = ds.ParquetFragmentScanOptions(pre_buffer=False, use_buffered_stream=True, buffer_size=BUFFER)
        for name in self._files:
            file = ds.ParquetFileFormat().make_fragment(name, fs.LocalFileSystem(), self._values.get(name))
            for group in file.split_by_row_group(self._filter, schema=self.schema):
                yield from group.scanner(schema=self.schema, columns=read, filter=self._filter, batch_size=rows,
                                         batch_readahead=0, fragment_readahead=0, use_threads=False,
                                         fragment_scan_options=options).to_batches()

    def _ends(self):
        import pyarrow.parquet as pq
        index = _arrow_index(self.schema)
        if self._filter is not None or not self.num_rows or len(index) != 1:
            return None
        out = []
        for last, files in ((False, self._files), (True, self._files[::-1])):
            for name in files:
                with pq.ParquetFile(name, pre_buffer=False) as f:
                    groups = [g for g in range(f.metadata.num_row_groups) if f.metadata.row_group(g).num_rows]
                    if groups:
                        t = f.read_row_group(groups[-1 if last else 0], columns=index)
                        out.append(_index_of(self.schema, t.slice(t.num_rows - 1 if last else 0, 1)))
                        break
        return out

    def __repr__(self) -> str:
        what = self._path if isinstance(self._path, str) else f"{len(self._files)} files"
        return f"<weir chunks of {what}{'' if self.num_rows is None else f', {self.num_rows:,} rows'}>"


def _folder(path, partitioning):
    """The dataset of a folder's files. Hidden files and folders are left out, as pyarrow leaves them out, and so is what
    Weir keeps beside a data file, in a folder such as ``a.parquet.weir``."""
    import pyarrow.dataset as ds
    import pyarrow.fs as fs
    disk = fs.LocalFileSystem()
    base = path.rstrip("/" if os.sep == "/" else "/\\") or path
    files = []
    for f in disk.get_file_info(fs.FileSelector(base, recursive=True)):
        parts = os.path.relpath(f.path, base).replace(os.sep, "/").split("/")
        if f.type == fs.FileType.File and not any(p.startswith((".", "_")) for p in parts) and not any(
                p.endswith(".weir") for p in parts[:-1]):
            files.append(f.path)
    if not files:
        raise FileNotFoundError(f"no Parquet file in {path!r}")
    options = ds.FileSystemFactoryOptions(partition_base_dir=base, partitioning=partitioning)
    return ds.FileSystemDatasetFactory(disk, sorted(files), ds.ParquetFileFormat(), options).finish()


def _joined(pa, batches):
    """Record batches as one."""
    if len(batches) == 1:
        return batches[0]
    table = pa.Table.from_batches(batches).combine_chunks()
    return table.to_batches()[0]


def _subset(pa, schema, names):
    return schema if names is None else pa.schema([schema.field(n) for n in names], metadata=schema.metadata)


def _arrow_index(schema) -> list:
    """The columns pandas wrote its index to (none for a RangeIndex, or a file pandas didn't write)."""
    meta = getattr(schema, "pandas_metadata", None) or {}
    return [c for c in meta.get("index_columns", []) if isinstance(c, str) and c in schema.names]


def _index_names(schema, index) -> list:
    """Their names in pandas (None for a level without one)."""
    named = {c.get("field_name"): c.get("name") for c in schema.pandas_metadata.get("columns", [])}
    return [named.get(c, c) for c in index]


def _index_of(schema, table):
    """The one index column of an Arrow table as a pandas index."""
    import pandas as pd
    index = _arrow_index(schema)
    return pd.Index(table.column(index[0]).to_pandas(), name=_index_names(schema, index)[0])


MARGIN = 1.5  # how much more than `about` a run may take
LEAST_ROWS = 1_000  # the smallest chunk `memory=` picks


def about(prog, rows, panel_, lanes=0, trades=0, fills=0, rebalances=0) -> float:
    """About how many bytes a backtest in chunks of ``rows`` rows adds to the process (design 0032, §9): an estimate
    from runs on one machine, not a limit.

    Before a run only the first part is known: a fixed one, the chunk's columns and the instruments' state. The rest
    grows with what the program trades, and the result of this function leaves out what isn't given: ``trades``,
    ``fills`` (all of a portfolio's; of a strategy those beyond two a trade, which its trades count) and a portfolio's
    ``rebalances``."""
    fixed, row = (100e6, 140) if panel_ else (40e6, 70)
    return (fixed + rows * (8 * _columns_per_row(prog) + row) + lanes * 60e3
            + trades * 900 + fills * (900 if isinstance(prog, orders.Strategy) else 1200) + rebalances * 40)


def _columns_per_row(prog) -> int:
    """The float64 columns a chunk's row takes (D6): the inputs, the live buffers of the engine's plan
    (``batch::plan``) and the outputs."""
    nodes = prog.ir.nodes
    last = {}
    for i, n in enumerate(nodes):
        for a in (*n.args, *(() if n.gate is None else (n.gate,))):
            last[a] = i
    for o in prog.ir.outputs:
        last[o] = len(nodes)
    live = most = 0
    for i, n in enumerate(nodes):
        if n.op not in ("input", "slot"):
            live += n.n_out
        most = max(most, live)
        live -= sum(1 for a in {*n.args, n.gate} if a is not None and last[a] == i and nodes[a].op != "input")
    return len(prog.ir.inputs) + most + len(prog.ir.outputs)


# --- one chunk ----------------------------------------------------------------------------------------------
class _Piece:
    """One frame of a source: ``cols`` (name -> its column, as the library gives it), ``time`` (its pandas index,
    or a panel's timestamp level, as a ``DatetimeIndex`` if it holds times: ``clock.time_index``; None without one),
    ``own`` (the same as the data has it, which labels a signal's output), and for a panel ``inst``: ``(codes (R,),
    the label of each code)`` and ``kind``, those labels' type. ``frame`` is what ``backtest`` would take for one instrument."""

    __slots__ = ("frame", "cols", "time", "own", "inst", "kind", "names", "n")

    def __init__(self, frame):
        import pandas as pd
        self.inst = self.kind = None
        kind = frames.frame_kind(frame)
        if kind == frames.ARROW:
            index = _arrow_index(frame.schema)
            self.n = frame.num_rows
            if len(index) > 2:
                raise ValueError(_levels(len(index)))
            self.names = _index_names(frame.schema, index) if index else [None]
            cols = frames.frame_columns(frame, kind)
            if len(index) == 2:
                times, insts = (cols.pop(c) for c in index)
                self.time = pd.Index(times.to_pandas(), name=self.names[0])
                self.inst = _codes(insts)
                self.kind = frame.slice(0, 1).to_pandas().index.levels[1].dtype
            elif index:  # one instrument, with the index pandas wrote: the frame `pd.read_parquet` gives
                frame = frame.to_pandas(split_blocks=True)
                self.time, cols = frame.index, {c: frame[c] for c in frame.columns}
            else:
                self.time = None
            self.frame, self.cols = frame, cols
        elif kind == frames.POLARS:
            self.frame, self.cols, self.time, self.n = frame, frames.frame_columns(frame, kind), None, frame.height
            self.names = [None]
        elif isinstance(frame, pd.DataFrame):
            self.frame, self.cols, self.n = frame, {c: frame[c] for c in frame.columns}, len(frame)
            idx = frame.index
            self.names = list(idx.names)
            if isinstance(idx, pd.MultiIndex):
                if idx.nlevels != 2:
                    raise ValueError(_levels(idx.nlevels))
                self.time = idx.get_level_values(0)
                self.inst = (np.asarray(idx.codes[1], dtype=np.intp), np.asarray(idx.levels[1], dtype=object))
                self.kind = idx.levels[1].dtype
            else:
                self.time = None if isinstance(idx, pd.RangeIndex) else idx
        else:
            raise TypeError("a chunk must be a pandas or Polars DataFrame, or a pyarrow Table or RecordBatch, not "
                            f"{type(frame).__name__}")
        self.own = self.time
        self.time = clock.time_index(self.time)

    @property
    def dated(self) -> bool:
        import pandas as pd
        return isinstance(self.time, pd.DatetimeIndex)


class _Times:
    """How the whole index has the chunks' dates, which a chunk alone doesn't say. If they have
    several units, pandas picks the one of a frame made of them. Datetime objects can have offsets that change within the data, when the
    clocks do: ``clock.time_index`` then reads the whole index in UTC, so every chunk is."""

    def __init__(self):
        self.zones, self.units, self.naive = {}, {}, None

    def take(self, piece) -> None:
        if not piece.dated:
            return
        zone, time = piece.time.tz, piece.time[:1]  # none of a chunk without rows, whose unit counts too
        if piece.n or time.unit not in self.units:
            self.units[time.unit] = time if zone is None else time.tz_convert("UTC").tz_localize(None)
        if not piece.n:
            return
        if self.naive not in (None, zone is None):
            raise ValueError("some chunks have times with a time zone and others without: give them all one, such as "
                             "`frame.index = frame.index.tz_localize(\"UTC\")`")
        self.naive = zone is None
        if zone is not None:
            self.zones[str(zone)] = zone

    def like(self, index):
        """``index`` in the whole one's unit and zone."""
        if len(self.units) > 1:
            index = index.as_unit(_append(list(self.units.values())).unit)
        return index.tz_convert("UTC") if len(self.zones) > 1 else index

    def fit(self, piece) -> None:
        if piece.dated:
            piece.time = self.like(piece.time)


class _Opened:
    """A source of frames, read on from the iterator that gave its first chunk. So a run that needs one reading takes
    every chunk even where the source's iterators share one, and a second reading of such a source gives fewer rows,
    which ``_Pass`` sees."""

    def __init__(self, source):
        self.source, self.schema, self._again, self._ends = source, source.schema, source._again, source._ends
        self.iterator = iter(source)
        self.first = next(self.iterator, None)

    def _frames(self, prog=None, names=None, lanes=0):
        if self.iterator is None:
            yield from self.source
            return
        first, rest = self.first, self.iterator
        self.first = self.iterator = None
        if first is not None:
            yield first
            first = None
            yield from rest


class _Pass:
    """What one reading of a source gave: its rows, and a checksum of their times. A source read twice must give the
    same rows both times; an object whose iterators share a file or a generator doesn't."""

    def __init__(self):
        self.rows, self.sum, self.first = 0, 0, None

    def take(self, piece) -> None:
        self.rows += piece.n
        time = piece.time
        if piece.dated:
            self.sum = zlib.crc32(np.ascontiguousarray(time.asi8), self.sum)
        elif time is not None and time.dtype.kind in "iuf":
            self.sum = zlib.crc32(np.ascontiguousarray(time.to_numpy(np.float64)), self.sum)
        if self.first is None:
            self.first = {str(k): repr(_first_value(v)) for k, v in piece.cols.items()
                          if piece.n and getattr(v, "ndim", 1) == 1 and not isinstance(v, frames.Repeated)}

    def same(self, other) -> bool:
        """A pass may read fewer columns than another."""
        a, b = self.first, other.first
        return (self.rows, self.sum) == (other.rows, other.sum) and (a is None) == (b is None) and (
            a is None or all(b.get(k, v) == v for k, v in a.items()))


def _levels(n) -> str:
    return f"a long panel needs a MultiIndex of (timestamp, instrument); this one has {n} levels"


def _codes(column) -> tuple:
    """An Arrow column of instruments as ``(codes, labels)``, -1 for a missing one."""
    import pyarrow as pa
    column = frames._arrow_array(column)
    if not pa.types.is_dictionary(column.type):
        column = column.dictionary_encode()
    codes = column.indices.fill_null(-1).to_numpy(zero_copy_only=False).astype(np.intp)
    return codes, np.asarray(column.dictionary.to_pandas(), dtype=object)


def _slice(frame, a, b):
    kind = frames.frame_kind(frame)
    return frame.iloc[a:b] if kind is None else frame.slice(a, b - a)


def _owned(frame):
    """A few rows of a chunk without the rest of it: a slice of an Arrow or Polars frame keeps all of its buffers."""
    if frames.frame_kind(frame) != frames.ARROW:
        return frame.copy() if hasattr(frame, "iloc") else frame
    import pyarrow as pa
    return frame.take(pa.array(np.arange(frame.num_rows)))


def _concat(parts):
    if len(parts) == 1:
        return parts[0]
    kind = frames.frame_kind(parts[0])
    if kind == frames.ARROW:
        import pyarrow as pa
        return pa.concat_tables([p if isinstance(p, pa.Table) else pa.Table.from_batches([p]) for p in parts])
    if kind == frames.POLARS:
        return sys.modules["polars"].concat(parts)
    import pandas as pd
    return pd.concat(parts)


@contextlib.contextmanager
def _counted_from(base: int):
    """An error about a chunk's own rows says where the chunk starts."""
    try:
        yield
    except (ValueError, TypeError) as e:
        if base:
            e.add_note(f"(the data is read in chunks: rows are counted from row {base}, this chunk's first)")
        raise


def _in_order(us, last, base, name, what="timestamp") -> None:
    """Timestamps (µs) that must not go back, from ``last`` (the previous chunk's) on; ``base`` rows came before."""
    if not len(us):
        return
    prev = np.concatenate([[-np.inf if last is None else last], us[:-1]])
    back = np.flatnonzero(us < prev)
    if len(back):
        r = int(back[0])
        raise ValueError(f"{what} `{name}` goes backwards at row {base + r} ({us[r]:.0f} us after {prev[r]:.0f} us); "
                         f"{SORT_HINT}")


def _index_us(index, name="the index") -> np.ndarray:
    return clock.to_us(index, name)


def _dates_in_order(index, last, base) -> object:
    """``_in_order`` on a DatetimeIndex, whose integers are compared within the chunk: the chunks can be in different
    units. Returns its last time (a one-row index), for the next chunk."""
    if not len(index):
        return last
    at = index.asi8
    if at.min() == np.iinfo(np.int64).min:
        raise ValueError(f"row {base + int(np.argmin(at))} has no timestamp (NaT). A source read in chunks must be in "
                         "time order, which is checked row by row, so every row needs its time: drop such rows, or "
                         "fill in their times")
    if (at[1:] < at[:-1]).any() or last is not None and index[0] < last[0]:
        us = _index_us(index)
        _in_order(us, None if last is None else float(_index_us(last)[0]), base, index.name or "the index")
        raise ValueError(f"timestamp `{index.name or 'the index'}` goes backwards at row {base} ({index[0]} after "
                         f"{last[0] if last is not None else index[0]}); {SORT_HINT}")  # by less than a microsecond
    return index[-1:]


def _whole_timestamps(source, prog=None, names=None, seen=None, times=None, lanes=0):
    """``(piece, its timestamps in µs, the rows before it)`` of a panel's chunks, cut again so that none splits a
    timestamp (D4): the last timestamp's rows wait for the next chunk. Checks the order (D9). ``seen`` (a ``_Pass``)
    takes every chunk as it comes, and ``times`` (a ``_Times``) every one with rows."""
    held, us_held, base, last, rows = [], [], 0, None, 0
    for frame in source._frames(prog, names, lanes):
        piece = _Piece(frame)
        if piece.inst is None:
            raise ValueError("a chunk without a (timestamp, instrument) index came after one with it")
        if seen is not None:
            seen.take(piece)
        if times is not None:
            times.take(piece)
        us = panel._time_us(piece.time, "the timestamp level of the index", "")
        _in_order(us, last, rows, piece.names[0] or "the index", "the panel's timestamp")
        rows += piece.n
        if not piece.n:
            if not held and base == 0:
                held, us_held = [frame], [us]  # so that a source of no rows still gives one piece
            continue
        cut = int(np.searchsorted(us, us[-1], side="left"))
        if cut or last is not None and last != us[-1]:
            held.append(_slice(frame, 0, cut))
            us_held.append(us[:cut])
            ready, at = _concat([f for f, u in zip(held, us_held) if len(u)] or held[:1]), np.concatenate(us_held)
            held, us_held = [], []
            if len(at):
                base += len(at)
                last_rows = _owned(_slice(frame, cut, piece.n)), us[cut:].copy()
                frame = piece = us = None
                yield _Piece(ready), at, base - len(at)
                ready = at = None
                held, us_held, last = [last_rows[0]], [last_rows[1]], float(last_rows[1][-1])
                continue
        held.append(_slice(frame, cut, piece.n))
        us_held.append(us[cut:])
        last = float(us[-1])
    if held:
        yield (_Piece(_concat([f for f, u in zip(held, us_held) if len(u)] or held[:1])), np.concatenate(us_held),
               base)


# --- the pre-pass (D7) --------------------------------------------------------------------------------------
class _Pre:
    """What a pass over the keys finds: ``labels`` (the instruments, in lane order), ``last`` (each lane's last grid
    row), ``rows`` and ``cells`` (the grid's rows and the panel's), ``ends`` (the first and the last timestamp's
    label), ``us`` (the first, second and last timestamps), ``stamps`` (the timestamps, unless they are dates) and
    ``categories``: column -> the code of each label."""

    def __init__(self):
        self.labels, self.last, self.rows, self.cells = [], np.zeros(0, dtype=np.intp), 0, 0
        self.ends, self.us, self.stamps, self.categories, self.times, self.seen = None, None, [], {}, _Times(), _Pass()

    def grid(self):
        """What ``panel.survivor_only`` and ``Signal._panel_warnings`` read of a grid."""
        return SimpleNamespace(shape=(self.rows, len(self.labels)), t=range(self.cells), last=self.last,
                               times=self.us or (0.0, 0.0))

    def order(self, names):
        """``index_order.levels`` of the whole panel's index, which reads the values of both levels: of dates, the
        first and the last say all it shows."""
        import pandas as pd
        dated = isinstance(self.ends, pd.DatetimeIndex)
        if not self.cells or not dated and not self.stamps:
            return None
        times = self.ends if dated else _append(self.stamps)
        of = panel.labels_array(self.labels)
        at = np.arange(max(len(times), len(of)))
        return index_order.refuse(pd.MultiIndex.from_arrays([times[at % len(times)], of[at % len(of)]], names=names))


def _category_columns(prog) -> list:
    return [n for n, ty in prog.inputs if ty.is_category]


class _Labels:
    """The distinct values of the ``Category`` columns, in the order they come, for what the whole column decides: the
    number of each label (``panel.category_codes``, or ``categories.check`` for columns compared with each other) and
    the refusals of ``categories.check``. ``numbers``: the columns whose type says that they hold codes, of which only
    whether they have one is kept."""

    def __init__(self, prog, names, numbers=()):
        self.prog = prog
        self.seen = {n: {} for n in names}
        self.text = dict.fromkeys(names, False)
        self.numbers = dict.fromkeys(numbers, False)

    @classmethod
    def of(cls, source, prog, first=None) -> "_Labels":
        """The columns a pass has to read, none if there is nothing to number. ``first``: the first chunk of an
        iterator, which can't be read for them."""
        names = _category_columns(prog)
        if first is not None:
            return cls(prog, [n for n in names if n in first.cols and not _is_numbers(first.cols[n])])
        if source.schema is None:
            return cls(prog, names)
        import pyarrow as pa
        plain = [n for n in names if n in source.schema.names and any(
            is_(source.schema.field(n).type) for is_ in (pa.types.is_integer, pa.types.is_floating,
                                                          pa.types.is_boolean))]
        names = [n for n in names if n not in plain]
        return cls(prog, names, plain if names else ())

    @property
    def columns(self) -> set:
        return {*self.seen, *self.numbers}

    def take(self, piece) -> None:
        for name, seen in self.seen.items():
            if name in piece.cols:
                col = frames.one_column(piece.cols[name], name)
                arr = _array(col)
                number = arr.dtype.kind in "biuf"
                self.text[name] |= not number
                seen.update(dict.fromkeys(_distinct(arr) if number else _distinct(_objects(arr))))
        for name, some in self.numbers.items():
            if not some and name in piece.cols:
                self.numbers[name] = not np.isnan(frames.as_float64(piece.cols[name], name)).all()

    def codes(self) -> dict:
        """Column -> {label: its number}, for the columns that hold labels."""
        if not self.seen:
            return {}
        names = [n for n, _ in self.prog.inputs]
        src = {n: np.array([0.0 if some else np.nan]) for n, some in self.numbers.items()}
        for name, seen in self.seen.items():
            src[name] = panel.labels_array(list(seen))
        arrays = [None] * len(names)
        categories.check(self.prog, arrays, src)
        out = {}
        for name in (n for n, text in self.text.items() if text):
            shared = arrays[names.index(name)]
            try:
                numbered = panel.category_codes(src[name], name) if shared is None else shared
            except ValueError:
                continue  # a number that is no code: the chunk that holds it says so, with its row
            out[name] = dict(zip(self.seen[name], numbered.tolist()))
        return out


def _array(col) -> np.ndarray:
    return np.asarray(col.to_pandas() if frames._lib(col) == frames.ARROW else
                      col.to_numpy() if hasattr(col, "to_numpy") else col)


def _is_numbers(col) -> bool:
    return _array(col).dtype.kind in "biuf"


def _objects(col) -> np.ndarray:
    """A column's values as Python objects."""
    return panel.unwrapped(categories._objects(_array(col)))


def _distinct(arr) -> list:
    import pandas as pd
    return [v for v in pd.unique(arr).tolist() if not pd.isna(v)]


def _coded(piece, names, numbered) -> dict:
    """The ``Category`` columns of ``piece`` in ``numbered``, as the whole column's codes, and the others of an Arrow
    frame as numpy arrays (pyarrow gives a record batch's column with nulls as no other)."""
    import pandas as pd
    out = {n: _array(piece.cols[n]) for n in names
           if n not in numbered and n in piece.cols and frames._lib(piece.cols[n]) == frames.ARROW}
    for name, codes in numbered.items():
        if name in piece.cols:
            at, uniques = pd.factorize(_objects(frames.one_column(piece.cols[name], name)))
            table = np.array([codes[v] for v in uniques] + [np.nan], dtype=np.float64)
            out[name] = table[at]
    return out


def _pre_pass(source, prog) -> _Pre:
    """A panel's pre-pass: the lanes in the whole panel's order, by first timestamp, then name."""
    import pandas as pd
    pre = _Pre()
    cats = _Labels.of(source, prog)
    ends, suspect = None, True
    number: dict = {}  # label -> its position in `first` and `last`
    first, last = [], []
    for piece, us, base in _whole_timestamps(source, prog, cats.columns, pre.seen, pre.times):
        n = len(us)
        if not n:
            continue
        codes, labels = piece.inst
        if (codes < 0).any():
            raise ValueError(f"the instrument level of the index has a missing value at row "
                             f"{base + int(np.argmax(codes < 0))}")
        t = pre.rows + np.concatenate([[0], np.cumsum(us[1:] != us[:-1])])
        seen_first, seen_last = np.full(len(labels), -1, dtype=np.intp), np.full(len(labels), -1, dtype=np.intp)
        seen_first[codes[::-1]] = t[::-1]
        seen_last[codes] = t
        for c in np.flatnonzero(seen_last >= 0).tolist():
            j = number.setdefault(labels[c], len(first))
            if j == len(first):
                first.append(int(seen_first[c]))
                last.append(0)
            last[j] = int(seen_last[c])
        cats.take(piece)
        pre.rows, pre.cells = int(t[-1]) + 1, pre.cells + n
        at = piece.time[[0, n - 1]]
        ends = (at[:1] if ends is None else ends[0], at[1:])
        pre.us = _few_times(pre.us, us)
        suspect = suspect and not piece.dated and index_order.may_be(piece.names, labels[codes[:1]])
        if suspect:
            pre.stamps.append(piece.time[np.flatnonzero(np.r_[True, us[1:] != us[:-1]])])
    if ends is not None:
        pre.ends = _append([pre.times.like(e) if isinstance(e, pd.DatetimeIndex) else e for e in ends])
    if not suspect:
        pre.stamps = []
    names = list(number)
    try:
        order = sorted(range(len(names)), key=lambda j: (first[j], names[j]))
    except TypeError:
        order = sorted(range(len(names)), key=lambda j: (first[j], str(names[j])))
    pre.labels = [names[j] for j in order]
    pre.last = np.array([last[j] for j in order], dtype=np.intp)
    pre.categories = cats.codes()
    return pre


def _few_times(was, us):
    """What ``checks.units`` reads of times: the first, the first after it and the last, in order, of those seen (``was``)
    and ``us``."""
    first = us.min()
    after = us[us > first]
    few = np.unique(np.r_[first, after.min() if len(after) else first, us.max(), () if was is None else was])
    return tuple(np.r_[few[:2], few[2:][-1:]].tolist())


def _first_value(col):
    """A column's first value, in its type, without the rest of it."""
    if frames._lib(col) is not None:
        return np.array(frames.time_values(col.slice(0, 1)))
    return col.iloc[:1].copy() if hasattr(col, "iloc") else np.array(col[:1])


def _read_twice(source, prog, why) -> None:
    if not source._again:
        raise ValueError(f"`{prog.name}`: {why}, so the chunks are read twice, and an iterator can be read only once: "
                         "give `weir.chunks` a list, or an object that can be iterated again, or use "
                         "`weir.read_parquet`")


# --- how the data is laid out: W0939, W0983 -------------------------------------------------------------------
class _Given:
    """``checks.given`` and ``checks.given_panel`` from chunk to chunk. Rows back in time (W0937) are refused before."""

    def __init__(self, prog, account, single):
        self.prog, self.account, self.single = prog, account, single
        self.times: dict = {}  # a `Time` input's column -> [its first values, the first, second and last times]
        self.names: dict = {}
        self.index = None      # the first chunk's index, as a DatetimeIndex if it holds times
        self.text = None       # an index of dates as text: [the first, its form, distinct times, first and last day]
        self.last = None
        self.rows = 0

    def take(self, piece, arrays, base) -> None:
        inputs = self.prog.inputs
        for i, (n, ty) in enumerate(inputs):
            if ty.is_time and n in piece.cols and len(arrays[i]):
                raw, was = self.times.get(n) or (_first_value(piece.cols[n]), None)
                self.times[n] = raw, np.array(_few_times(was, arrays[i]))
        if not self.single:
            return
        if "instrument" in piece.cols and not any(n == "instrument" for n, _ in inputs):
            col = piece.cols["instrument"]
            if getattr(col, "ndim", 1) == 1:
                self.names.update(dict.fromkeys(checks.safely(checks._distinct, col) or ()))
        if self.index is None and piece.time is not None and piece.n:
            self.index = piece.time[:1]
        if piece.n and piece.time is not None and not piece.dated and self.text is not False:
            self._text(piece.time, base)

    def _text(self, index, base) -> None:
        times = checks.safely(checks._text_times, index)
        form = None if times is None else tuple(bool(g) and (g if k == 0 else True) for k, g in
                                                enumerate(checks._ISO.fullmatch(index[0]).groups()))
        if times is None or self.text is not None and self.text[1] != form:
            self.text = False  # not all of them, or not in one form
            return
        us = _index_us(times)
        _in_order(us, self.last, base, index.name or "the index")
        new = int(np.count_nonzero(us[1:] != us[:-1])) + (self.last is None or us[0] != self.last)
        self.last = float(us[-1])
        if self.text is None:
            self.text = [index[:1], form, new, times[:1], times[-1:]]
        else:
            self.text[2] += new
            self.text[4] = times[-1:]

    def found(self, order=None, splits=False, pre=None, index=None) -> list:
        inputs = self.prog.inputs
        units = lambda n: checks.safely(checks.units, n, *self.times[n])  # noqa: E731
        if self.single:
            dated = checks._is_datetime(self.index) or bool(self.text)
            out = [checks.safely(checks._instruments, {"instrument": panel.labels_array(list(self.names))}, inputs,
                                 dated) if self.names else None]
            out += [units(n) for n, _ in inputs if n in self.times]
            if self.text and self.account:
                first, _, count, a, b = self.text
                if checks.safely(checks._far_from_daily, count, a[0], b[0]):
                    out.append(checks._text_dates(self.prog.name, first))
            return [f for f in out if f is not None]
        out, key = [None if order is None else checks.wrong_way_round(order, "the panel", "data")], False
        for n, ty in inputs:
            if n in self.times:
                out.append(units(n))
            elif ty.is_time and not key and pre.us is not None:
                key = True
                out.append(checks.safely(checks.units, "the index", index, np.array(pre.us)))
        if splits and not key and pre.us is not None:
            out.append(checks.safely(checks.units, "the index", index, np.array(pre.us)))
        return [f for f in out if f is not None]


# --- equity, for the statistics (D5) ------------------------------------------------------------------------
class _Equity:
    """The few points of an equity curve that ``stats()`` reads on any grid of whole days: each local day's last
    value, the first and last bars, the first ruined one, and the two bars around the middle of the sample (``cut``),
    with the last value before it. They are the curve's own points, at their own times, so ``weir.research.stats``
    gives the numbers it gives on every bar."""

    def __init__(self, ends):
        self.cut = None if not ends else ends[0] + (ends[1] - ends[0]) / 2
        self.rows = 0
        self.ruined = False
        self.at, self.values, self.index = [], [], []

    def take(self, index, equity) -> None:
        n = len(index)
        if not n:
            return
        base, self.rows = self.rows, self.rows + n
        local = index if index.tz is None else index.tz_localize(None)
        day = local.as_unit("us").asi8 // DAY_US
        valid = np.flatnonzero(~np.isnan(equity))
        keep = [np.array([n - 1])]
        if base == 0:
            keep.append(np.array([0]))
        if len(valid):
            d = day[valid]
            keep.append(valid[np.r_[d[1:] != d[:-1], True]])
        if index[0] < self.cut <= index[-1]:
            k = int(index.searchsorted(self.cut, side="left"))
            keep += [np.array([k - 1, k]), valid[valid < k][-1:]]
        elif index[0] >= self.cut:
            keep.append(np.array([0]))  # the second half may start here
        if not self.ruined:
            low = np.flatnonzero(equity <= 0.0)[:1]
            self.ruined = len(low) > 0
            keep.append(low)
        keep = np.unique(np.concatenate(keep)).astype(np.intp)
        # the last chunk's last day may go on in this one: its closing value there is no longer needed, but harmless
        self.at.append(base + keep)
        self.values.append(equity[keep])
        self.index.append(index[keep])
        if len(self.at) > 256:
            self._thin()

    def _thin(self) -> None:
        """Join the pieces, dropping a day's values that a later chunk replaced."""
        at, values, index = np.concatenate(self.at), np.concatenate(self.values), _append(self.index)
        local = index if index.tz is None else index.tz_localize(None)
        day = local.as_unit("us").asi8 // DAY_US
        valid = ~np.isnan(values)
        keep = np.zeros(len(at), dtype=bool)
        v = np.flatnonzero(valid)
        if len(v):
            keep[v[np.r_[day[v][1:] != day[v][:-1], True]]] = True
        keep[[0, -1]] = True
        keep[np.flatnonzero(values <= 0.0)[:1]] = True
        k = int(index.searchsorted(self.cut, side="left"))
        keep[max(k - 1, 0):k + 1] = True
        keep[v[v < k][-1:]] = True
        self.at, self.values, self.index = [at[keep]], [values[keep]], [index[keep]]

    def series(self, name="equity"):
        import pandas as pd
        if not self.at:
            return pd.Series(np.zeros(0), index=pd.DatetimeIndex([]), name=name)
        self._thin()
        return pd.Series(self.values[0], index=self.index[0], name=name)


def _named(labels, kind):
    """The instruments as a pandas index of the type ``kind`` (None: pandas picks it), so that a table's index has the data's."""
    import pandas as pd
    return pd.Index(panel.labels_array(labels), dtype=kind, tupleize_cols=False)


def _append(parts):
    """Pandas indexes as one. Objects stay objects: pandas would make dates of datetime objects."""
    if len(parts) > 1 and all(p.dtype == object for p in parts):
        import pandas as pd
        return pd.Index(np.concatenate([p.to_numpy() for p in parts]), dtype=object, name=parts[0].name,
                        tupleize_cols=False)
    return parts[0] if len(parts) == 1 else parts[0].append(parts[1:])


def _whole_days(freq, index) -> bool:
    """Whether every period of ``resample(freq)`` is made of whole local days, on bars at ``index`` (one of each day at
    least). Hours are counted as they pass, so 24 of them aren't a day where the clocks change within the data."""
    import pandas as pd
    from pandas.tseries.frequencies import to_offset
    off = to_offset(freq)
    if isinstance(off, pd.offsets.Day):
        return True
    if isinstance(off, pd.offsets.Tick):
        return _same_clock(index) and pd.Timedelta(off) % pd.Timedelta(days=1) == pd.Timedelta(0)
    if type(off) is pd.DateOffset or getattr(off, "offset", None):  # any span of time, or days moved by some hours
        return False
    return not isinstance(off, (pd.offsets.BusinessHour, pd.offsets.CustomBusinessHour))


def _same_clock(index) -> bool:
    """Whether the clocks are the same distance from UTC on every bar, and at the first day's midnight, from which
    pandas counts."""
    if index.tz is None or not len(index):
        return True
    from .relative import _day_start
    at = index[:1].tz_localize(None).normalize()
    every = _day_start(at, index.tz).append(index)
    ahead = every.tz_localize(None) - every.tz_convert("UTC").tz_localize(None)
    return bool((ahead == ahead[0]).all()) and bool((every[:1].tz_localize(None) == at).all())


# --- the rows a result is made of ---------------------------------------------------------------------------
class _Kept:
    """The rows a result's trades, fills and warnings are read from, in the run's order: ``row`` (their numbers in
    the whole run), ``lane``, ``bar`` (their numbers among their lane's), ``t`` (their grid rows), ``time`` (their
    labels) and the output columns ``names``. Everything else about the bars is dropped with its chunk."""

    def __init__(self, names, extra, single):
        self.names, self.wanted, self.single = list(names), list(extra), single
        self.parts: dict = {}

    def take(self, at, row, lane, bar, t, time, cols, extra) -> None:
        if not len(at) and self.parts:
            return
        found = {"row": row} if self.single else {"row": row, "lane": lane, "bar": bar, "t": t}
        found |= {("col", n): cols[n] for n in self.names} | {("extra", n): extra[n] for n in self.wanted}
        for key, values in found.items():
            self.parts.setdefault(key, []).append(np.asarray(values)[at])
        self.parts.setdefault("time", []).append(None if time is None else time[at])

    def _joined(self, key, order):
        got = np.concatenate(self.parts.pop(key))
        return got if order is None else got[order]

    def done(self):
        row = np.concatenate(self.parts["row"])
        order = None if (row[1:] > row[:-1]).all() else np.unique(row, return_index=True)[1]
        self.row = self._joined("row", order)
        if self.single:
            self.lane, self.bar, self.t = np.zeros(len(self.row), dtype=np.intp), self.row, self.row
        else:
            self.lane, self.bar, self.t = (self._joined(k, order) for k in ("lane", "bar", "t"))
        time = self.parts.pop("time")
        self.time = None if time[0] is None else _append(time) if order is None else _append(time)[order]
        self.cols = {n: self._joined(("col", n), order) for n in self.names}
        self.extra = {n: self._joined(("extra", n), order) for n in self.wanted}
        return self


class _Lanes:
    """Each lane's previous row, across chunks: ``bars`` counts a lane's rows, and ``tail`` keeps its last one."""

    def __init__(self, n):
        self.n = n
        self.bars = np.zeros(n, dtype=np.int64)

    def take(self, lane):
        """``(each row's number among its lane's, the position of its lane's previous row in the chunk or -1)``."""
        R = len(lane)
        if self.n == 1:
            bar, before = self.bars[0] + np.arange(R), np.arange(R) - 1
        else:
            order = np.argsort(lane, kind="stable")
            of = lane[order]
            new = np.r_[True, of[1:] != of[:-1]] if R else np.zeros(0, dtype=bool)
            start = np.flatnonzero(new)
            nth = np.arange(R) - np.repeat(start, np.diff(np.r_[start, R]))
            bar, before = np.empty(R, dtype=np.int64), np.empty(R, dtype=np.intp)
            bar[order] = self.bars[of] + nth
            before[order] = np.where(new, -1, np.r_[-1, order[:-1]] if R else order)
        self.bars += np.bincount(lane, minlength=self.n)
        return bar, before


class _Bars:
    """The sink of a strategy's or a portfolio's chunks: what ``ChunkedResult`` keeps of them, and the warnings the
    whole backtest gives. ``rows_kept`` says which rows the result reads."""

    def __init__(self, prog, names, written, lanes: int, labels, single: bool, ends):
        self.prog, self.names, self.labels, self.single = prog, list(names), labels, single
        self.written = list(written)
        self.empty = {n: orders.COLUMN_EMPTY[n] for n in self.names if n not in self.written}
        self.lanes = _Lanes(lanes)
        self.paid = getattr(prog, "dividends", None) is not None
        reads = self._reads()
        self.shown_names = [n for n in self.names if n in reads]
        more = ["volume", "delist"] + (["split", "open"] if prog.splits else []) + (["dividend"] if self.paid else [])
        self.kept = _Kept([n for n in self.written if n in reads], more, single)
        self.previous = None  # each lane's last row: kept when the next one needs it
        self.equity = None if ends is None else _Equity(ends)
        self.ends = ends
        self.last_t = -1
        self.dc = _BarChecks(prog)
        self.is_strategy = isinstance(prog, orders.Strategy)
        self.slots = max(2, scaling.slot_count(self.written)) if self.is_strategy else 0  # a bar's exits
        self.column = "equity" if single or not self.is_strategy else "account_equity"
        self.facts = _BrokerFacts(prog, lanes, labels) if self.is_strategy else None
        # a portfolio's: a lot's price without an open; a strategy's: the units a dividend is paid on
        self.needs_previous = self.paid if self.is_strategy else prog.splits
        self.due = np.zeros(lanes, dtype=bool)
        self.counted = np.zeros(3, dtype=bool)  # which of a portfolio's counters have moved
        self.turnover, self.rebalances = [], []  # its turnover at each rebalance, and the times
        self.has_volume = self.no_volume = False
        self.named = []  # one instrument's kept rows and how the data checks name them
        self.level_names = [None, None]

    def _reads(self) -> set:
        """The output columns the results, the trades and the warnings read."""
        from .portfolio import Portfolio
        if isinstance(self.prog, Portfolio):
            return {"units", "mark", "weight", "fill_qty", "fill_price", "fill_cost", "fill_reason", "delist_qty",
                    "delist_price", "delist_cost", "equity", "cash", "turnover", "rebalanced", "scaled", "clipped",
                    "shortfalls"}
        reads = {*orders._TRADE_COLUMNS, *orders._EXIT_QTY_COLUMNS, *orders.ACCOUNT_OUTPUTS}
        if self.prog.ir.scaling:
            reads |= {*orders.SCALED_FILL_COLUMNS}
        if self.paid:
            reads.add("position")
        if self.prog._account_params is not None:
            reads |= {*engine_py.ACCOUNT_OUTPUT_NAMES, "equity", "cash", "position"}
        return reads

    def take(self, chunk, out) -> None:
        """One chunk's outputs, ``(k, R)`` in the order of ``written``."""
        cols = dict(zip(self.written, out))
        cols |= {n: np.broadcast_to(np.float64(v), chunk.n) for n, v in self.empty.items()}
        bar, before = self.lanes.take(chunk.lane)
        row = chunk.base + np.arange(chunk.n)
        extra = {"volume": chunk.volume, "delist": chunk.delist, "split": chunk.split, "open": chunk.open,
                 "dividend": chunk.dividend}
        extra = {k: np.full(chunk.n, np.nan) if v is None else v for k, v in extra.items()}
        mask = self._strategy_rows(cols, extra, chunk) if self.is_strategy else self._portfolio_rows(cols, extra, chunk)
        if self.needs_previous:
            hit = np.flatnonzero(extra["dividend"] != 0.0) if self.is_strategy else np.flatnonzero(mask)
            mask[before[hit][before[hit] >= 0]] = True
            self._keep_previous(chunk.lane[hit[before[hit] < 0]])
        at = np.flatnonzero(mask)
        self.kept.take(at, row, chunk.lane, bar, chunk.t, chunk.time, cols, extra)
        self.has_volume |= chunk.volume is not None
        self.no_volume |= chunk.volume is None and chunk.n > 0 and checks.VOLUME in chunk.cols  # text, or not one column
        self.level_names = chunk.level_names
        if chunk.names_of is not None and len(at):
            self.named.append((row[at], chunk.names_of[at]))
        if self.needs_previous and chunk.n:
            self._remember(chunk, row, bar, cols, extra)
        if chunk.n:
            at = chunk.first_rows
            if self.equity is not None:
                self.equity.take(chunk.time[at], np.asarray(cols[self.column][at], dtype=np.float64))
            self.last_t = int(chunk.t[-1])
        self.dc.take(chunk)
        if self.facts is not None:
            self.facts.take(chunk, cols, row, bar, before)

    def _strategy_rows(self, cols, extra, chunk) -> np.ndarray:
        """A strategy's: its fills, exits that were due and filled nothing, splits, and what the account rules' report
        reads. Flags that can be set on every row (an entry refused, say) are counted by ``_BrokerFacts`` instead."""
        fill = ~np.isnan(cols["entry_price"])
        for i in range(self.slots):
            fill |= ~np.isnan(cols[scaling.slot_names(i)[0]])
        mask = fill | (extra["split"] != 1.0) if self.prog.splits else fill
        if self.paid:
            mask |= extra["dividend"] != 0.0
        due = ((cols["exit_qty"] == 0.0) | (cols["exit2_qty"] == 0.0)) & ~mask
        if due.any():
            due = self._first_due(due, mask, chunk.lane)
        elif self.due.any():
            self.due[chunk.lane[mask]] = False
        mask = mask | due
        if self.prog._account_params is not None:
            mask |= cols["eval_event"] != 0.0
            self._account_days(cols, mask)
        return mask

    def _first_due(self, due, other, lane) -> np.ndarray:
        """Of the exits that were due and filled nothing, the first after each of its lane's fills or splits: a
        trade's reason is its first exit's (``orders.walk_trades``), and one that waits for volume is due on every
        bar. ``self.due``: whether a lane's last such row was one of them."""
        order = np.argsort(lane, kind="stable")
        at = order[(due | other)[order]]
        of, waits = lane[at], due[at]
        new = np.r_[True, of[1:] != of[:-1]]
        before = np.where(new, self.due[of], np.r_[False, waits[:-1]])
        self.due[of[np.r_[new[1:], True]]] = waits[np.r_[new[1:], True]]
        out = np.zeros(len(due), dtype=bool)
        out[at[waits & ~before]] = True
        return out

    @staticmethod
    def _account_days(cols, mask) -> None:
        """Each evaluation day's rows that ``EvaluationReport`` reads: the first, the last, the first and the last with
        prices and the lowest. ``orders.roll_fills`` reads them too: with every fill's row, they say whether a position
        was held into a bar, and the cash before it was opened."""
        day, pnl, low = cols["eval_day"], cols["day_pnl"], cols["eval_low"]
        if not len(day):
            return
        start = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])
        for a, b in zip(start, np.r_[start[1:], len(day)]):
            mask[[a, b - 1]] = True
            stepped = np.flatnonzero(~np.isnan(pnl[a:b]))
            mask[a + stepped[:1]] = mask[a + stepped[-1:]] = True
            if not np.isnan(low[a:b]).all():
                mask[a + int(np.nanargmin(low[a:b]))] = True

    def _portfolio_rows(self, cols, extra, chunk) -> np.ndarray:
        """A portfolio's: its fills and closes, splits, one row of the first cross-section where each counter moved, of
        each one where an absent instrument traded, and of the last one. A rebalance keeps its turnover and its time
        alone: it can come on every bar."""
        mask = ~(np.isnan(cols["fill_qty"]) & np.isnan(cols["delist_qty"]))
        if self.prog.splits:
            mask |= extra["split"] != 1.0
        if self.paid:
            mask |= extra["dividend"] != 0.0
        if chunk.n:
            at = chunk.first_rows
            keep = np.zeros(len(at), dtype=bool)
            for j, name in enumerate(("scaled", "clipped", "shortfalls")):
                if not self.counted[j]:
                    moved = np.flatnonzero(cols[name][at] > 0.0)[:1]
                    keep[moved] = True
                    self.counted[j] = len(moved) > 0
            keep[-1] = True
            keep[np.searchsorted(chunk.t[at], [f[0] for f in chunk.absent])] = True
            mask[at[keep]] = True
            at = at[cols["rebalanced"][at] == 1.0]
            if len(at) or not self.turnover:
                self.turnover.append(np.asarray(cols["turnover"])[at])
                self.rebalances.append(chunk.base + at if chunk.time is None else chunk.time[at])
        return mask

    def turnovers(self):
        """``PortfolioResult.turnover``."""
        import pandas as pd
        if not self.turnover:
            return None
        times = self.rebalances
        index = pd.Index(np.concatenate(times)) if isinstance(times[0], np.ndarray) else _append(times)
        out = pd.Series(np.concatenate(self.turnover), index=index, name="turnover")
        self.turnover, self.rebalances = [], []
        return out

    def _remember(self, chunk, row, bar, cols, extra) -> None:
        n = self.lanes.n
        if self.previous is None:
            self.previous = (np.full(n, -1, dtype=np.int64), np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64),
                             [None] * n, {k: np.full(n, np.nan) for k in self.kept.names},
                             {k: np.full(n, np.nan) for k in extra})
        last = np.full(n, -1, dtype=np.intp)
        last[chunk.lane] = np.arange(chunk.n)
        here = np.flatnonzero(last >= 0)
        at = last[here]
        rows, bars, ts, times, was, more = self.previous
        rows[here], bars[here], ts[here] = row[at], bar[at], chunk.t[at]
        if chunk.time is not None:
            for j, i in zip(here.tolist(), at.tolist()):
                times[j] = chunk.time[i:i + 1]
        for k in self.kept.names:
            was[k][here] = cols[k][at]
        for k in extra:
            more[k][here] = extra[k][at]

    def _keep_previous(self, lanes) -> None:
        """Keep the last row of ``lanes`` from an earlier chunk, where there is one."""
        if self.previous is None:
            return
        rows, bars, ts, times, was, more = self.previous
        lanes = np.unique(lanes)
        lanes = lanes[rows[lanes] >= 0]
        if len(lanes):
            time = None if times[lanes[0]] is None else _append([times[j] for j in lanes.tolist()])
            every = np.arange(len(lanes))
            self.kept.take(every, rows[lanes], lanes, bars[lanes], ts[lanes], time,
                           {k: v[lanes] for k, v in was.items()}, {k: v[lanes] for k, v in more.items()})

    # --- the result ----------------------------------------------------------------------------------------------
    def result(self, absent):
        """The whole backtest's result class over the kept rows, with every bar number the whole run's. ``shown`` is
        what the broker's warnings read, whose first bars are named by their own labels."""
        import pandas as pd
        k, prog = self.kept.done(), self.prog
        k.cols |= {n: np.full(len(k.row), v) for n, v in self.empty.items() if n in self.shown_names}
        split = k.extra["split"] if prog.splits else None
        paid = {"dividend": k.extra["dividend"]} if self.paid else {}
        if self.is_strategy and self.single:
            bars = pd.DataFrame(k.cols, columns=self.shown_names, index=k.time)
            res = orders.Result(bars, prog, split=split, **paid)
            res.trades["entry_bar"] = k.bar[res.trades["entry_bar"].to_numpy(dtype=np.intp)]
            res.trades["exit_bar"] = k.bar[res.trades["exit_bar"].to_numpy(dtype=np.intp)]
            if res.open_trade is not None:
                res.open_trade["entry_bar"] = int(k.bar[res.open_trade["entry_bar"]])
            self.shown = res
            if k.time is None:
                named = bars.set_axis(pd.Index(k.row), axis=0)
                report = None
                if prog._account_params is not None:
                    from .account_rules import EvaluationReport
                    report = EvaluationReport(named, prog, prog._account_params)
                self.shown = SimpleNamespace(bars=named, strategy=prog, evaluation=report)
            return res
        labels = [prog.name] if self.single else list(self.labels)
        time = pd.Index(k.row) if k.time is None else k.time
        times, t = np.unique(k.t, return_inverse=True)
        t = np.asarray(t, dtype=np.intp).reshape(-1)
        of = panel.labels_array(labels)
        index = pd.MultiIndex.from_arrays([time, pd.Index(of[k.lane], dtype=object)],
                                          names=[None, None] if self.single else self.level_names)
        bars = pd.DataFrame(k.cols, columns=self.shown_names, index=index)
        if not self.is_strategy:
            from .portfolio import PortfolioResult
            absent = [(int(np.searchsorted(times, f[0])), *f[1:]) for f in absent]
            more = {} if split is None else {"split": split, "open_": k.extra["open"]}
            self.shown = PortfolioResult(bars, prog, t, k.lane, labels, time, absent_fills=absent, **more, **paid)
            return self.shown
        g = panel.Grid(t, k.lane, labels, times.astype(np.float64))
        res = self.shown = orders.PanelResult(bars, prog, SimpleNamespace(level0=time, index=index), g, split=split,
                                             **paid)
        lane = {label: j for j, label in enumerate(labels)}
        if len(res.trades):
            of = np.array([lane[v] for v in res.trades["instrument"]], dtype=np.intp)
            for col in ("entry_bar", "exit_bar"):
                at = g.lane_starts[of] + res.trades[col].to_numpy()
                res.trades[col] = k.bar[g.by_lane[at]]
        for label, trade in res.open_trades.items():
            trade["entry_bar"] = int(k.bar[g.lane_rows(lane[label])[trade["entry_bar"]]])
        return res

    def name(self, r) -> str:
        """How W0934 names kept row ``r``."""
        k = self.kept
        if not self.single:
            return f"{self.labels[k.lane[r]]!r} at {k.time[r]}"
        for rows, names in self.named:
            at = np.flatnonzero(rows == k.row[r])
            if len(at):
                return str(names[at[0]])
        return f"row {k.row[r]}"


class _BarChecks:
    """W0930 to W0933 (design 0028), counted chunk by chunk."""

    def __init__(self, prog):
        self.prog = prog
        self.found: dict = {}  # code -> [count, the first bar's prices, its name]
        self.last = None

    def take(self, chunk) -> None:
        if not chunk.n or not self.prog._fills_bars:
            return
        if chunk.bar_us is not None:
            us = chunk.bar_us
            same = np.flatnonzero(us[1:] == us[:-1]) + 1
            if self.last == us[0]:
                same = np.r_[0, same]
            self.last = us[-1]
            if len(same):
                self._add("W0930", len(same), None, chunk.name(int(same[0])))
            self.clock = chunk.bar_clock
        for f in chunk.checks.bars if chunk.checks is not None else ():
            if f.code == checks.FILL_CODE:  # the check of the fills was skipped
                self.found.setdefault(f.code, [0, f, None])
            elif f.code != "W0930":
                r = chunk.checks.where.first(f.rows)
                self._add(f.code, f.count, r, chunk.name(r), chunk)

    def _add(self, code, count, r, name, chunk=None) -> None:
        if code in self.found:
            self.found[code][0] += count
            return
        prices = None if r is None else {n: frames.as_float64(chunk.cols[n], n)[r:r + 1]
                                         for n in self.prog._price_inputs() if n in chunk.cols}
        self.found[code] = [count, prices, name]

    def warn(self) -> None:
        for code, (count, prices, name) in sorted(self.found.items()):
            where = SimpleNamespace(first=lambda rows: 0, name=lambda r, name=name: name)
            if code == checks.FILL_CODE:
                checks.warn(prices)
            elif prices is None:
                checks.warn(checks.w0930(range(count), where, self.clock))
            else:
                checks.warn(checks.Finding(code, count, *checks._describe(code, prices, count, 0, where), None))


class _BrokerFacts:
    """What the broker's warnings read of the bars, beside the rows ``_Kept`` holds: counts and first bars."""

    def __init__(self, strategy, lanes, labels):
        self.s, self.labels = strategy, labels
        self.margin = {"capped": 0, "clamped": 0, "first_capped": None, "first_clamped": None}
        self.gaps: dict = {}
        self.stop_limits = [0, None]
        self.capacity = {"starved": 0, "over_cap": 0}
        self.flags = {n: [0, None] for n in (*(orders.SIZING_WARNINGS if strategy.ir.sizing else ()),
                                             *(("leg_merged",) if strategy.ir.scaling else ()))}
        self.entered, self.rows = False, 0
        self.stops = order_checks.Stops(strategy, lanes)
        self.last_open = np.full(lanes, np.nan)  # each lane's last `open_volume`, which caps its next open
        self.rules = None
        self.last_us = np.full(lanes, np.nan)
        self.series = strategy.ir.cost_series
        self.cost = {"unseen": 0, "stale": 0}
        if self.series:
            params = next(n for n in strategy.ir.nodes if n.op == "broker").params
            self.kinds = engine_py.series_kinds(params)
            self.tables = {j: False for j, (k, _) in enumerate(self.kinds) if k == engine_py.SERIES_TIMETABLE}
            self.small = {j: None for j, (k, _) in enumerate(self.kinds) if k == 1.0 and j >= 2}
            self.dated = False
            self.held: dict = {}  # lane -> [bars, the first's label, the longest run, the run now, its last bar]

    def take(self, chunk, cols, row, bar, before) -> None:
        if not chunk.n:
            return
        label = lambda i: int(row[i]) if chunk.time is None else chunk.time[i]  # noqa: E731
        s = self.s
        full = label if self.labels is None else lambda i: (chunk.time[i], self.labels[chunk.lane[i]])
        hit = np.flatnonzero(cols["stop_limit_refused"] != 0.0)
        if len(hit):
            self.stop_limits = [self.stop_limits[0] + len(hit), self.stop_limits[1] if self.stop_limits[0] else full(hit[0])]
        for name, was in self.flags.items():
            hit = np.flatnonzero(cols[name] != 0.0)
            if len(hit):
                was[:] = was[0] + len(hit), was[1] if was[0] else full(hit[0])
        self.rows += chunk.n
        self.entered = self.entered or bool((~np.isnan(cols["entry_price"])).any())
        self.stops.take(cols, chunk.lane, row, label)
        if s.capacity is not None:
            self._capacity(chunk, cols, before)
        if s._account_params is not None:
            from .account_rules import FLAGS, flag_facts
            now, was = flag_facts(cols, label), self.rules
            if was is not None:
                now = {k: (was[k][0] + v[0], was[k][1] if was[k][0] else v[1]) if k in FLAGS else was[k] + v
                       for k, v in now.items()}
            self.rules = now
        if s.margin is not None or s._financing_params is not None:
            for key in ("capped", "clamped"):
                hit = np.flatnonzero(cols[f"margin_{key}"] != 0.0)
                if len(hit):
                    self.margin[key] += len(hit)
                    if self.margin[f"first_{key}"] is None:
                        self.margin[f"first_{key}"] = label(hit[0])
        if s.bar is not None and s._funding_used and chunk.us is not None:
            order = np.argsort(chunk.lane, kind="stable")
            us, of = chunk.us[order], chunk.lane[order]
            new = np.r_[True, of[1:] != of[:-1]]
            gap = us - np.where(new, self.last_us[of], np.r_[np.nan, us[:-1]])
            self.last_us[chunk.lane] = chunk.us
            for v, n in zip(*np.unique(gap[gap > 0], return_counts=True)):
                self.gaps[int(v)] = self.gaps.get(int(v), 0) + int(n)
        if not self.series:
            return
        for key in ("unseen", "stale"):
            self.cost[key] += int(np.count_nonzero(cols[f"cost_{key}"] != 0.0))
        if chunk.us is not None:
            from .calendars import get_timetable
            self.dated = True
            for j in self.tables:
                self.tables[j] = self.tables[j] or bool(get_timetable(self.kinds[j][1]).index(chunk.us).any())
        for j, small in self.small.items():
            v = cols[engine_py.COST_VALUE_NAMES[j]]
            v = v[~np.isnan(v)]
            if len(v) and small is not False:
                self.small[j] = bool(((v > 0.0) & (v < orders.SMALL_PERCENT)).all())
        hit = np.flatnonzero(cols["cost_held"] > 0.0)
        for j in np.unique(chunk.lane[hit]).tolist():
            at = hit[chunk.lane[hit] == j]
            got = self.held.setdefault(j, [0, label(at[0]), 0, 0, -2])
            got[0] += len(at)
            nth = bar[at]
            cut = np.flatnonzero(np.diff(nth) != 1) + 1
            runs = np.diff(np.r_[0, cut, len(nth)])
            if nth[0] == got[4] + 1:
                runs[0] += got[3]
            got[2:] = [max(got[2], int(runs.max())), int(runs[-1]), int(nth[-1])]

    def _capacity(self, chunk, cols, before) -> None:
        """W0912 and W0913's counts, by ``orders._instrument_capacity`` on the rows where an order was due: each
        with a row before it that holds nothing but the open volume of its bar before."""
        cap, _, open_from = self.s._capacity_params
        due = ~np.isnan(cols["entry_req"]) & (cols["entry_req"] != 0.0)
        for name in ("exit_qty", "exit2_qty"):
            due |= ~np.isnan(cols[name])
        at = np.flatnonzero(due)
        if len(at):
            b = {}
            for name in ("entry_req", "entry_qty", "entry_price", "exit_price", "exit_reason", "exit_qty",
                         "exit2_price", "exit2_reason", "exit2_qty", "impact", "volume", "open_volume"):
                b[name] = np.full(2 * len(at), np.nan)
                b[name][1::2] = cols[name][at]
            b["open_volume"][::2] = np.where(before[at] >= 0, cols["open_volume"][before[at]],
                                             self.last_open[chunk.lane[at]])
            got = orders._instrument_capacity(b, cap, open_from)
            for key in self.capacity:
                self.capacity[key] += got[key]
        self.last_open[chunk.lane] = cols["open_volume"]

    def warn(self, inner) -> None:
        """The warnings of ``Strategy._broker_warnings``, in its order; ``inner``: the result over the kept rows."""
        s, level = self.s, engine_py._user_stacklevel()
        if self.stop_limits[0]:
            orders._say_stop_limits(s, *self.stop_limits, level + 1)
        self.stops.warn(level + 1)
        if self.rows and not self.entered:
            order_checks.warn_dead_entry(s, level + 1)
        for name, (count, first) in self.flags.items():
            if count and name == "leg_merged":
                scaling.say_merged(s, count, first, level + 1)
            elif count:
                orders._say_sizing(s, name, count, first, level + 1)
        if self.series:
            facts = {**self.cost, "held": sum(h[0] for h in self.held.values()),
                     "longest": max((h[2] for h in self.held.values()), default=0),
                     "missed": [j for j, any_ in self.tables.items() if self.dated and not any_],
                     "small": [j for j, small in self.small.items() if small]}
            if facts["held"]:
                j = min(self.held)
                facts["first"] = self.held[j][1]
                facts["where"] = f" of `{self.labels[j]}`" if self.labels is not None and len(self.labels) > 1 else ""
            orders._say_cost_series(s, facts, level + 1)
        if s.capacity is not None:
            orders._warn_fill_bar(s, level + 1)
            orders._warn_capacity(s, self.capacity, level + 1)
        if s.margin is not None or s._financing_params is not None:
            orders._warn_margin(s, self.margin, level + 1)
            if s.bar is not None and s._funding_used:
                gaps = sorted(self.gaps)
                orders._say_bar_spacing(s, np.array(gaps), np.array([self.gaps[g] for g in gaps]), level + 1)
        if s._account_params is not None:
            from .account_rules import flag_facts, say_flags
            none = dict.fromkeys(("rule_refused", "rule_cut", "flat_gap", "rule_ambiguous", "exit_reason"), ())
            say_flags(s, inner.evaluation, self.rules or flag_facts(none, None), level + 1)


# --- the timeframes' checks, and their warnings -------------------------------------------------------------
class _TfChecks:
    """``engine_py.tf_checks`` and ``tf_long_checks`` from chunk to chunk: the `bar=` spacing from the previous
    chunk's last rows, the calendars' ranges, and W0244 and W0909 counted for the end."""

    def __init__(self, ir, lanes, single):
        self.ir, self.single = ir, single
        self.spacing = engine_py.tf_spacing(ir) if ir.timeframes else []
        self.last = {i: np.full(lanes, np.nan) for i, _ in self.spacing}
        self.tables = engine_py.tf_tables(ir) if ir.timeframes or ir.timetables or ir.account_rules else []
        self.straddling = [[i, params, 0, None] for i, params in engine_py.straddling_clocks(ir)]
        self.closes = [[col, src, bar, key, None] for col, src, bar, key in engine_py.session_close_bars(ir)]
        self.any = bool(self.spacing or self.tables or self.straddling or self.closes)

    def take(self, chunk, arrays, bar) -> None:
        ir = self.ir
        for c in self.closes:
            now = engine_py.session_close_facts(arrays[c[0]], arrays[c[1]], c[2])
            was = c[4]
            c[4] = now if was is None else was if now is None else (was[0] or now[0], was[1] or now[1],
                                                                    min(was[2], now[2]), max(was[3], now[3]))
        for i, length in self.spacing:
            us, last = np.asarray(arrays[i], dtype=np.float64), self.last[i]
            order = np.argsort(chunk.lane, kind="stable")
            of, at = chunk.lane[order], us[order]
            new = np.r_[True, of[1:] != of[:-1]] if len(of) else np.zeros(0, dtype=bool)
            gap = at - np.where(new, last[of], np.r_[np.nan, at[:-1]] if len(at) else at)
            bad = np.flatnonzero(gap < length)
            if len(bad):
                k = bad[0]
                name = ir.inputs[i][0] if self.single else f"{ir.inputs[i][0]}` of lane `{of[k]}"
                raise engine_py.spacing_error(name, int(bar[order[k]]), length, gap[k])
            last[chunk.lane] = us
        rows = chunk.base + np.arange(chunk.n)
        for i, table in self.tables:
            key = np.lexsort((chunk.lane, chunk.t))
            table.check(np.asarray(arrays[i], dtype=np.float64)[key], ir.inputs[i][0], rows[key])
        for c in self.straddling:
            bad = engine_py.straddling_rows(c[1], np.asarray(arrays[c[0]], dtype=np.float64))
            if len(bad):
                c[2] += len(bad)
                if c[3] is None:
                    c[3] = int(rows[bad[np.lexsort((chunk.lane[bad], chunk.t[bad]))[0]]])

    def warn(self) -> None:
        engine_py.judge_session_close((bar, key, facts) for _, _, bar, key, facts in self.closes)
        for _, params, count, first in self.straddling:
            if count:
                engine_py.say_straddling(params, count, first, engine_py._user_stacklevel() + 1)
                return


class _Groups:
    """W0921 and W0922 (design 0024, D11) from chunk to chunk: no chunk splits a timestamp, so none splits a group."""

    def __init__(self, prog):
        self.prog = prog
        self.found, self.names = {}, {}

    def take(self, chunk, hidden) -> None:
        row = chunk.base + np.arange(chunk.n) if chunk.labels is None else chunk.t
        for case, (groups, first) in cs_checks.tally(self.prog.ir, hidden, row).items():
            was = self.found.get(case)
            if was is None:
                self.found[case] = groups, first
                r = int(np.flatnonzero(row == first)[0])
                self.names[first] = f"row {first}" if chunk.time is None else str(chunk.time[r])
            else:
                for k, n in groups.items():
                    was[0][k] = was[0].get(k, 0) + n

    def warn(self, level) -> None:
        for message in cs_checks.texts(self.prog.name, self.prog.ir, self.found, self.names.__getitem__):
            warnings.warn(message, WeirWarning, stacklevel=level)


# --- the outputs, row by row --------------------------------------------------------------------------------
def _remove(path) -> None:
    """Remove a file, if it is there: after an error it may not have been made."""
    with contextlib.suppress(FileNotFoundError):
        os.remove(path)


class _Rows:
    """Where the per-row outputs go: a Parquet file (``out=``), memory (``keep=True``), or nowhere."""

    def __init__(self, names, out, keep):
        self.names, self.keep = list(names), keep
        self.path = None if out is None else os.fspath(out)
        self.part = None if out is None else self.path + ".partial"
        self.writer = self.schema = None
        self.units, self.unit = _Times(), None
        self.one = None  # the name of a portfolio run on one instrument
        self.parts, self.times, self.lanes, self.level_names, self.kind = [], [], [], None, None

    def take(self, chunk, out) -> None:
        if self.keep:
            self.parts.append(np.array(out))
            self.times.append(chunk.own)
            self.lanes.append(chunk.lane)
            self.level_names = chunk.level_names
            self.kind = chunk.kind
        if self.path is not None:
            self._write(chunk, out)

    def _write(self, chunk, out) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq
        keys = [] if chunk.own is None else [chunk.own]
        if self.one is not None:  # as `PortfolioResult.bars` is indexed
            keys = keys or [chunk.base + np.arange(chunk.n)]
            keys.append(_named([self.one], None)[np.zeros(chunk.n, dtype=np.intp)])
        elif chunk.labels is not None:
            keys.append(_named(chunk.labels, chunk.kind)[chunk.lane])
        if keys and keys[0].__class__.__name__ == "DatetimeIndex":
            keys[0] = self._in_unit(pa, pq, chunk, keys)
        if self.writer is None:
            self.schema = self._schema(pa, chunk, [k[:1] for k in keys])
            if not chunk.n:  # no value to tell a column's type from: for a run without rows alone
                return
            self.writer = pq.ParquetWriter(self.part, self.schema)
        arrays = [pa.array(np.asarray(c), from_pandas=False) for c in out]
        arrays += [pa.array(k, from_pandas=True) for k in keys]
        arrays = [a if a.type == f.type else a.cast(f.type) for a, f in zip(arrays, self.schema)]
        if chunk.n:
            self.writer.write_table(pa.Table.from_arrays(arrays, schema=self.schema))

    def _in_unit(self, pa, pq, chunk, keys):
        """The chunk's times in the unit of the whole index, which a later chunk can change: the file is then written
        again in that one."""
        self.units.take(SimpleNamespace(n=chunk.n, dated=True, time=keys[0]))
        times = self.units.like(keys[0]) if len(self.units.zones) < 2 else keys[0]
        if self.writer is not None and times.unit != self.unit:
            self.writer.close()
            old, self.schema = self.part + ".old", self._schema(pa, chunk, [times[:1], *(k[:1] for k in keys[1:])])
            try:
                os.replace(self.part, old)
                self.writer = pq.ParquetWriter(self.part, self.schema)
                with pq.ParquetFile(old) as f:
                    for batch in f.iter_batches(CHUNK_ROWS // 10):
                        self.writer.write_table(pa.Table.from_batches([batch]).cast(self.schema))
            finally:
                _remove(old)
        self.unit = times.unit
        return times

    def _schema(self, pa, chunk, keys):
        """The file's schema, with the index as pandas would write it."""
        import pandas as pd
        df = pd.DataFrame(np.zeros((len(keys[0]) if keys else 0, len(self.names))), columns=self.names)
        if len(keys) == 2:
            df.index = pd.MultiIndex.from_arrays(keys, names=[chunk.level_names[0], None] if self.one is not None else chunk.level_names)
        elif keys:
            df.index = keys[0]
        return pa.Table.from_pandas(df, preserve_index=bool(keys)).schema

    def close(self, failed: bool) -> None:
        if self.writer is None and self.schema is not None and not failed:
            import pyarrow.parquet as pq
            self.writer = pq.ParquetWriter(self.part, self.schema)
        if self.writer is not None:
            self.writer.close()
            if failed:
                _remove(self.part)
            else:
                os.replace(self.part, self.path)

    def frame(self, labels):
        """The outputs kept in memory: a DataFrame as the whole backtest's, by pandas index."""
        import pandas as pd
        out = np.concatenate(self.parts, axis=1)
        self.parts = []
        times = None if self.times[0] is None else _append(self.times)
        index = times
        if labels is not None:
            index = pd.MultiIndex.from_arrays(
                [pd.RangeIndex(out.shape[1]) if times is None else times,
                 _named(labels, self.kind)[np.concatenate(self.lanes)]], names=self.level_names)
        return pd.DataFrame(out.T, columns=self.names, index=index, copy=False)


# --- the backtest -------------------------------------------------------------------------------------------
class _Chunk:
    """One chunk laid out for the engine and the sinks. ``t`` and ``lane``: each row's grid row in the whole run and
    its lane; ``first_rows``: a row of each of its grid rows; ``us``: the rows' times when they are dated; ``own``:
    what its outputs are indexed by."""

    __slots__ = ("n", "base", "t", "lane", "time", "own", "us", "cols", "arrays", "checks", "volume", "delist", "split",
                 "dividend", "open", "bar_us", "bar_clock", "labels", "kind", "level_names", "absent", "first_rows", "names_of")

    def let_go(self) -> None:
        for slot in self.__slots__:
            setattr(self, slot, None)

    def name(self, r) -> str:
        """How a data warning names row ``r``: as ``checks.Where`` does on the whole frame."""
        if self.labels is not None and self.names_of is None:
            return f"{self.labels[self.lane[r]]!r} at {self.time[r]}"
        return f"row {self.base + r}" if self.names_of is None else str(self.names_of[r])


def _refuse(prog, cols) -> None:
    if prog.futures is not None:
        raise ValueError(f"`{prog.name}` trades a futures chain, which a backtest in chunks doesn't read: pass the "
                         "chain (`weir.futures.Chain`)")
    if prog.event_inputs or prog.ir.adjusted:
        raise ValueError(f"`{prog.name}` reads event tables ({', '.join(f'`{n}`' for n, _ in prog.event_inputs)}), "
                         "which a backtest in chunks doesn't take yet: load the frame and pass it whole")
    allowed = {"actions"} if getattr(prog, "splits", False) else set()
    extra = sorted(set(cols) - allowed)
    if extra:
        raise TypeError(f"`{prog.name}`: a source read in chunks holds every input as a column: "
                        f"{', '.join(f'`{n}`' for n in extra)} can't be passed beside it")


def not_in_chunks(prog, cols) -> None:
    """Refuse ``out=`` and ``keep=`` for data that isn't read in chunks: they would do nothing. A program can have an
    input of that name."""
    taken = {n for n, _ in (*prog.inputs, *prog.event_inputs)}
    given = [f"{n}=" for n in ("out", "keep") if n in cols and n not in taken]
    if given:
        raise TypeError(f"`{prog.name}`: {' and '.join(given)} {'is' if len(given) == 1 else 'are'} for data read in "
                        "chunks (`weir.read_parquet`, `weir.chunks`). The backtest of a whole table returns every row's "
                        "outputs: save them with `to_parquet`")


def _parquet(source):
    """The Parquet dataset a source reads, one given through ``weir.chunks`` too, or None."""
    while isinstance(source, (_Opened, Chunks)) and not isinstance(source, _Parquet):
        source = source.source if isinstance(source, _Opened) else source._iterable
    return source if isinstance(source, _Parquet) else None


def _check_out(out, source) -> None:
    """Refuse an ``out=`` that can't be written, or that would replace the data being read."""
    folder = os.path.dirname(os.path.abspath(out))
    if os.path.isdir(out):
        raise IsADirectoryError(f"out= names a folder, {out!r}: give the path of the file to write in it")
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"out= names a file in a folder that doesn't exist: {folder!r}")
    source = _parquet(source)
    if source is None:
        return
    for path in (out, out + ".partial"):
        if os.path.exists(path) and any(os.path.samefile(path, f) for f in source._files):
            raise ValueError(f"out={out!r} would replace the data the backtest reads: give another path")
    if isinstance(source._path, str) and source._file is None:
        data = os.path.realpath(source._path)
        if os.path.join(os.path.realpath(folder), "").startswith(os.path.join(data, "")):
            raise ValueError(f"out={out!r} is in the folder the backtest reads, {source._path!r}, where it would be read "
                             "as data the next time: give a path outside it")


def backtest(prog, source, engine, cols):
    """``prog.backtest(source)``: see ``ChunkedResult``. ``out=`` and ``keep=`` come in ``cols``."""
    from .compiler import _engine
    cols = dict(cols)
    out, keep = cols.pop("out", None), cols.pop("keep", False)
    if not isinstance(keep, (bool, np.bool_)):
        raise TypeError(f"keep= must be True or False, not {keep!r}")
    if out is not None and not isinstance(out, (str, os.PathLike)):
        raise TypeError(f"out= takes the path of the Parquet file to write, not {type(out).__name__}")
    if out is not None:
        _check_out(os.fspath(out), source)
    if out is not None and not isinstance(source, _Parquet):
        import pyarrow.parquet  # noqa: F401  (a missing pyarrow says so before anything runs)
    _refuse(prog, cols)
    file = _parquet(source)
    if file is not None:
        ledger.refuse_files([*file._files, *([file._path] if isinstance(file._path, str) else [])])
    program = prog._program(_engine(engine, prog.ir))
    run = _Run(prog, program, source, cols.get("actions"), out, bool(keep))
    return run.backtest()


class _Run:
    def __init__(self, prog, program, source, actions, out, keep):
        self.prog, self.program, self.source = prog, program, source
        self.is_strategy = isinstance(prog, orders.Strategy)
        self.fills = prog._fills_bars or self.is_strategy  # a strategy or a portfolio: it has bars
        from .portfolio import Portfolio
        self.is_portfolio = isinstance(prog, Portfolio)
        self.fills |= self.is_portfolio
        self.actions = self._actions(actions)
        names = (prog.bar_columns if self.is_strategy else
                 [prog.name] if prog.output_names is None else list(prog.output_names))
        self.names = names
        self.rows_out = _Rows(names, out, keep)
        # a strategy's columns that its broker doesn't write hold one value on every row (`Strategy._pad`)
        self.written = names
        if self.is_strategy:
            self.written = list(prog._broker_names) + names[len(prog._base_columns):]
        self.splits = bool(getattr(prog, "splits", False))
        self.times = _Times()
        self.before = None  # what the pass before this one read (`_Pass`)
        file = _parquet(source)
        self.watch = ledger.ChunkWatch(file and file._with)  # design 0027: these may be a tracked dataset's rows
        self.placed = False  # whether a panel's splits come from `actions=`

    def _actions(self, table):
        """``actions=`` of a program whose broker splits, read whole (D8): each event's effective time and
        instrument."""
        self.split_events = None
        if table is None:
            return None
        from . import actions
        actions.events(table)  # the checks and W0911, once
        self.split_events = ev = orders._quiet_events(table)
        return actions.effective_us(ev), ev["instrument"].to_numpy() if "instrument" in ev else None

    # --- reading ---------------------------------------------------------------------------------------------
    def _wanted(self) -> set | None:
        """The columns a backtest reads: the inputs, and what the data checks and the splits look at."""
        names = {n for n, _ in self.prog.inputs}
        schema = self.source.schema
        if schema is not None and any(n not in schema.names for n, ty in self.prog.inputs
                                      if not ty.is_time and n not in (*orders.action_inputs(self.prog), "_delist")):
            return None  # read everything, so that the error lists what there is
        if not self.panel:
            names.add("instrument")  # W0939 counts them
        return names | {checks.VOLUME, orders.SPLIT_INPUT, orders.CASH_INPUT, "_delist"} if self.fills else names

    def backtest(self):
        if isinstance(self.source, _Parquet):
            first = next(iter(self.source._frames(self.prog, set(_category_columns(self.prog)))), None)
        else:
            self.source = _Opened(self.source)
            first = self.source.first
        if first is None:
            if getattr(self.source, "_filter", None) is not None:
                raise ValueError(f"`{self.prog.name}`: no row of the data matches filters=")
            raise ValueError(f"`{self.prog.name}`: the source has no chunks")
        self.panel = _Piece(first).inst is not None
        if self.is_portfolio and self.prog.fills == "close":
            warnings.warn(f"W0907: `{self.prog.name}` fills at the close its weights read (fills=\"close\"): an "
                          "optimistic baseline no live process can trade; the default fills at the next open",
                          WeirWarning, stacklevel=engine_py._user_stacklevel())
        done = False
        try:
            if self.panel:
                pieces = self._start_panel(_Piece(first))
            else:
                pieces = self._start_single(first)
            for chunk in pieces:
                self._step(chunk)
                chunk.let_go()
            self.watch.end()
            done = True
        finally:
            self.rows_out.close(failed=not done)
        return self._finish()

    def _start_single(self, first):
        prog, piece = self.prog, _Piece(first)
        cats = _Labels.of(self.source, prog, None if self.source._again else piece)
        ends = None
        if cats.seen:
            _read_twice(self.source, prog, LABELS_TWICE)
            seen = _Pass()
            for f in self.source._frames(prog, cats.columns):
                f = _Piece(f)
                cats.take(f)
                seen.take(f)
            self._same_rows(seen)
        if self.fills and piece.dated:
            _read_twice(self.source, prog, "`stats()` cuts the sample in halves at the middle of its dates")
            ends = self._sample(piece)
        self.categories = cats.codes()
        self.lanes, self.labels = 1, None
        self.rows_out.one = prog.name if self.is_portfolio else None
        self.given = _Given(prog, self.fills, True)
        self.run = self.program.batch_run()
        self._sinks(ends)
        return self._singles(self.source._frames(prog, self._wanted()))

    def _sample(self, piece) -> tuple:
        """The first and the last bar's times, or () without a bar."""
        ends = self.source._ends()
        if ends is not None:
            ends = [clock.time_index(e) for e in ends]
            if piece.dated:
                ends = [e.as_unit(piece.time.unit) for e in ends]
        else:
            ends, seen = [None, None], _Pass()
            for f in self.source._frames(self.prog, set()):
                f = _Piece(f)
                seen.take(f)
                self.times.take(f)
                if f.time is not None and f.n:
                    ends = [f.time[:1] if ends[0] is None else ends[0], f.time[-1:]]
            self._same_rows(seen)
            ends = [e if e is None else self.times.like(e) for e in ends]
        return () if ends[0] is None or not len(ends[0]) else (ends[0][0], ends[1][0])

    def _same_rows(self, seen) -> None:
        """Refuse a source that gave other rows this time than the time before."""
        if self.before is not None and not self.before.same(seen):
            raise ValueError(f"`{self.prog.name}`: the source is read more than once, and gave other rows the second "
                             "time (its iterators may share one file or generator): give `weir.chunks` a list, or an "
                             "object whose `__iter__` starts again from the beginning")
        self.before = seen

    def _singles(self, source):
        """One instrument's chunks."""
        prog, base = self.prog, 0
        times = [i for i, (_, ty) in enumerate(prog.inputs) if ty.is_time]
        last, last_at, split_last = {}, None, None
        ir = prog.ir
        wants_us = self.splits or self.is_strategy and (ir.cost_series or prog.bar is not None)
        dated, seen = None, _Pass()
        for frame in source:
            piece = _Piece(frame)
            if piece.inst is not None:
                raise ValueError("a chunk with a (timestamp, instrument) index came after one without it")
            if dated is None:
                dated = piece.time is not None
            elif dated != (piece.time is not None) and piece.n:
                raise ValueError("some chunks have an index of times and others have none")
            seen.take(piece)
            self.watch.take(piece)
            self.times.take(piece)
            if self.fills:
                self.times.fit(piece)
            if piece.dated:
                last_at = _dates_in_order(piece.time, last_at, base)
            us = None
            with _counted_from(base):
                if piece.dated:
                    if wants_us or any(prog.inputs[i][0] not in piece.cols for i in times):
                        us = _index_us(piece.time)
            # the timestamp inputs' order, before the layout's own check, so that the row is the whole run's
            for i in times:
                name = prog.inputs[i][0]
                with _counted_from(base):
                    col = (clock.to_us(frames.time_values(piece.cols[name]), name) if name in piece.cols else us)
                if col is not None:
                    _in_order(col, last.get(i), base, name, "timestamp input")
                    if len(col):
                        last[i] = float(col[-1])
            if not self.source._again:
                for name in _category_columns(prog):
                    if name in piece.cols and not _is_numbers(piece.cols[name]):
                        _read_twice(self.source, prog, LABELS_TWICE)
            cols = _coded(piece, _category_columns(prog), self.categories)
            if missing := [n for n in orders.action_inputs(prog) if n not in piece.cols]:
                at = self._bar_us(piece, us, missing[0])
                cols |= {n: self._derived(n, at, split_last, None) for n in missing}
                split_last = float(at[-1]) if len(at) else split_last
            with _counted_from(base):
                layout = prog._prepare_single(piece.frame, cols)
            self.given.take(piece, layout.arrays, base)
            c = _Chunk()
            c.n = len(layout.arrays[0]) if layout.arrays else piece.n
            c.base, c.t, c.lane, c.first_rows = base, None, None, None
            if self.fills or self.tf.any:
                c.first_rows, c.lane = np.arange(c.n), np.zeros(c.n, dtype=np.intp)
                c.t = base + c.first_rows
            c.time, c.us, c.cols, c.arrays = piece.time, us, piece.cols, layout.arrays
            c.own = piece.time if self.fills else piece.own
            c.absent, c.labels, c.kind, c.level_names = [], None, None, piece.names
            self._bar_inputs(c, layout, piece)
            base += c.n
            frame = piece = layout = col = us = None  # the chunk alone holds its rows, until it has run
            yield c
            c = None
        self._same_rows(seen)

    def _bar_inputs(self, c, layout, piece) -> None:
        """What the bar checks and the trades read of one instrument's inputs."""
        prog = self.prog
        c.checks = layout.cache.get("checks")
        c.volume = c.delist = c.split = c.dividend = c.open = c.bar_us = c.bar_clock = c.names_of = None
        if not self.fills:
            return
        by_name = dict(zip([n for n, _ in prog.inputs], layout.arrays))
        c.split, c.dividend = by_name.get(orders.SPLIT_INPUT), by_name.get(orders.CASH_INPUT)
        if self.is_portfolio and c.split is not None:
            c.open = _in_prices(by_name["open"], dict(prog.inputs)["open"].tick)
        if c.checks is None:
            return
        c.volume, c.delist = c.checks.volume, c.checks.delist
        c.bar_clock = checks.bar_clock([n for n, ty in prog.inputs if ty.is_time], prog._time_name if self.is_strategy
                                       else None, piece.cols, piece.time)
        if c.bar_clock is not None:
            c.bar_us = by_name[c.bar_clock]
            times = piece.cols[c.bar_clock]
            if _parquet(self.source) is not None and frames._lib(times) == frames.ARROW:
                times = times.to_pandas()  # with its time zone, as `pd.read_parquet` has it
            times = frames.time_values(times)
            c.names_of = getattr(times, "array", times)
        elif piece.time is not None:
            c.names_of = piece.time
            c.bar_us = piece.time.asi8 if piece.dated else None

    def _bar_us(self, piece, us, missing):
        from . import actions
        if self.actions is None:
            raise orders._missing_actions(self.prog, missing)
        actions.of_one(self.split_events)
        return us if us is not None else orders._bar_times_us(self.prog, piece.frame, {})

    def _derived(self, name, us, last, lane):
        """The broker's input ``name`` (``_split`` or ``_cash``) from ``actions=``, on one lane's rows at ``us``, the
        one before them at ``last`` (``actions.split_rows``: an action in a gap goes to the next row)."""
        eff, inst = self.actions
        mine = slice(None) if lane is None or inst is None else panel.named(inst, lane)
        if last is None:
            return orders._derived_rows(name, us, eff, self.split_events, mine)
        return orders._derived_rows(name, np.r_[last, us], eff, self.split_events, mine)[1:]

    def _start_panel(self, first):
        prog = self.prog
        _read_twice(self.source, prog, "a panel's instruments are numbered by a first pass over their dates")
        if self.is_strategy and not prog.sleeves:
            raise ValueError(f"`{prog.name}` got several instruments (a panel), but has no sleeves: give the "
                             f"strategy `sleeves=n` (each instrument trades capital / n with its own broker; "
                             f"design 0004, D7), e.g. `@strategy(..., sleeves=<number of instruments>)`")
        self._first_order(first)
        pre = self.pre = _pre_pass(self.source, prog)
        self._same_rows(pre.seen)
        if self.is_strategy and len(pre.labels) > prog.sleeves:
            raise ValueError(f"`{prog.name}` has {prog.sleeves} sleeves, but the panel has {len(pre.labels)} "
                             f"instruments; each instrument needs a sleeve of its own: use "
                             f"`sleeves={len(pre.labels)}` or more")
        self.order = pre.order(first.names)
        self.stamp = first.time[:1]
        prog._panel_warnings(pre.grid(), engine_py._user_stacklevel() + 1)
        self.given = _Given(prog, self.fills, False)
        self.categories = pre.categories
        self.lanes, self.labels = len(pre.labels), pre.labels
        self.run = self.program.panel_batch_run(self.lanes)
        import pandas as pd
        self._sinks(() if pre.ends is None else tuple(pre.ends) if isinstance(pre.ends, pd.DatetimeIndex) else None)
        return self._panels()

    @staticmethod
    def _first_order(first) -> None:
        """Refuse a panel whose index is surely (instrument, time) from its first chunk, before the pass over the keys
        finds its dates out of order."""
        import pandas as pd
        codes, labels = first.inst
        if first.n and (codes >= 0).all():
            index_order.refuse(pd.MultiIndex.from_arrays([first.time, panel.labels_array(labels)[codes]],
                                                         names=first.names))

    def _panels(self):
        """A panel's chunks: whole timestamps, every row in its lane."""
        prog, pre = self.prog, self.pre
        lane_of = {label: j for j, label in enumerate(pre.labels)}
        rows, seen = 0, _Pass()
        ended = np.full(self.lanes, -1, dtype=np.intp)
        last = np.full(self.lanes, np.nan)  # each lane's last timestamp, for the splits
        time_last = {n: np.full(self.lanes, -np.inf) for n, ty in prog.inputs if ty.is_time}
        for piece, us, base in _whole_timestamps(self.source, prog, self._wanted(), seen, None, self.lanes):
            n = len(us)
            self.watch.take(piece)
            pre.times.fit(piece)
            codes, labels = piece.inst
            table = np.array([lane_of.get(v, -1) for v in labels], dtype=np.intp)
            lane = table[codes] if n else np.zeros(0, dtype=np.intp)
            new = np.r_[True, us[1:] != us[:-1]] if n else np.zeros(0, dtype=bool)
            t = rows + np.cumsum(new) - 1
            if (lane < 0).any():
                self.before.rows = -1  # an instrument the first pass didn't see
                self._same_rows(seen)
            ended[lane] = t
            _no_repeats(t, lane, piece, base, self.lanes)
            long = panel.Long(us, None, None, {**piece.cols, **_coded(piece, _category_columns(prog), self.categories)}, None, piece.time)
            g = panel.Grid(t - rows, lane, pre.labels, us[new])
            if self.fills and "_delist" not in long.src and "_delist" in dict(prog.inputs):
                long.src["_delist"] = ((t == pre.last[lane]) & (pre.last[lane] < pre.rows - 1)).astype(np.float64)
            for name, _ in prog.inputs:
                if name in long.src:
                    long.src[name] = frames.one_column(long.src[name], name)
            if missing := [name for name in orders.action_inputs(prog) if name not in long.src]:
                long.src.update(self._panel_actions(missing, us, lane, last))
                last[lane] = us
            with _counted_from(base):
                for name, was in time_last.items():  # the rows' checks, before `_panel_arrays`' own on this chunk
                    if name in long.src:
                        self._lane_order(clock.to_us(frames.time_values(long.src[name]), name), lane, was, base, name)
                arrays = prog._panel_arrays(long, g)
                if self.splits:
                    orders.check_split_column(prog, arrays)
            self.given.take(piece, arrays, base)
            c = _Chunk()
            c.n, c.base, c.t, c.lane, c.time, c.us = n, base, t, lane, piece.time, us
            c.cols, c.arrays, c.first_rows, c.absent = long.src, arrays, np.flatnonzero(new), []
            dates = checks._is_datetime(piece.own)  # with the unit of the whole index
            c.own = piece.time if self.fills or dates else piece.own
            c.labels, c.kind, c.level_names = pre.labels, piece.kind, piece.names
            c.checks = c.volume = c.delist = c.split = c.dividend = c.open = c.bar_us = c.bar_clock = c.names_of = None
            if self.fills:
                if prog._fills_bars:
                    c.checks = checks.DataChecks(long.src, prog._price_inputs(), checks.Where.of_panel(long, g))
                    c.volume, c.delist = c.checks.volume, c.checks.delist
                if self.splits:
                    c.split = np.asarray(long.src[orders.SPLIT_INPUT], dtype=np.float64)
                    if orders.CASH_INPUT in orders.action_inputs(prog):
                        c.dividend = np.asarray(long.src[orders.CASH_INPUT], dtype=np.float64)
                    c.open = np.asarray(frames.as_float64(long.src["open"], "open"))
            rows += int(new.sum())
            piece = long = g = arrays = us = lane = codes = t = None
            yield c
            c = None
        if (ended != pre.last).any():
            self.before.rows = -1
        self._same_rows(seen)

    def _panel_actions(self, names, us, lane, last) -> dict:
        if self.actions is None:
            raise orders._missing_actions(self.prog, names[0])
        if not self.placed:
            from . import actions
            self.placed = True
            actions.of_many(self.split_events)
            actions.strangers(self.split_events, self.labels)
        out = {n: np.full(len(us), 1.0 if n == orders.SPLIT_INPUT else 0.0) for n in names}
        inst = self.actions[1]
        for j in np.unique(lane).tolist():
            if inst is None or panel.named(inst, self.labels[j]).any():
                at = np.flatnonzero(lane == j)
                for n in names:
                    out[n][at] = self._derived(n, us[at], None if np.isnan(last[j]) else last[j], self.labels[j])
        return out

    def _lane_order(self, us, lane, was, base, name) -> None:
        """A timestamp input must not go back within an instrument, from one chunk to the next either."""
        order = np.argsort(lane, kind="stable")
        of, at = lane[order], us[order]
        prev = np.where(np.r_[True, of[1:] != of[:-1]], was[of], np.r_[-np.inf, at[:-1]]) if len(of) else at
        back = np.flatnonzero(at < prev)
        if len(back):
            k = back[np.argmin(order[back])]
            raise ValueError(f"the timestamp input `{name}` of instrument {self.labels[of[k]]!r} goes backwards at row "
                             f"{base + int(order[k])} ({at[k]:.0f} us after {prev[k]:.0f} us); {SORT_HINT}")
        was[lane] = us

    # --- running ---------------------------------------------------------------------------------------------------
    def _sinks(self, ends) -> None:
        self.tf = _TfChecks(self.prog.ir, max(self.lanes, 1), not self.panel)
        self.tf_bars = _Lanes(max(self.lanes, 1))
        self.absent = []
        self.bars = None
        if self.fills:
            self.bars = _Bars(self.prog, self.names, self.written, max(self.lanes, 1), self.labels, not self.panel, ends)
        self.count = 0
        self.groups = _Groups(self.prog)

    def _step(self, chunk) -> None:
        if self.tf.any:
            self.tf.take(chunk, chunk.arrays, self.tf_bars.take(chunk.lane)[0])
        if self.panel:
            r0 = int(chunk.t[0]) if chunk.n else 0
            rows = int(chunk.t[-1]) + 1 - r0 if chunk.n else 0
            fills = self.prog._absent_fills() if self.is_portfolio else None
            out = self.run.run(chunk.arrays, chunk.t - r0, chunk.lane, rows, fills)
            chunk.absent = [(int(f[0]) + r0, *f[1:]) for f in fills or ()]
            self.absent += chunk.absent
        else:
            out = self.run.run(chunk.arrays)
        chunk.arrays = None
        if self.prog.ir.hidden:  # design 0024: the group sizes, after the program's own outputs
            self.groups.take(chunk, out[self.prog.ir.n_outputs:])
            out = out[:self.prog.ir.n_outputs]
        if self.rows_out.keep or self.rows_out.path is not None:
            self.rows_out.take(chunk, self.prog._pad(out) if self.is_strategy else out)
        if self.bars is not None:
            self.bars.take(chunk, out)
        self.count += chunk.n

    def _finish(self) -> "ChunkedResult":
        prog = self.prog
        level = engine_py._user_stacklevel()
        self.tf.warn()
        count, first = self.run.overflows
        if count:
            with warnings.catch_warnings(record=True) as got:
                warnings.simplefilter("always")
                ticks.warn_overflow(count, first, prog.ir.lots)
            warnings.warn(str(got[0].message), RuntimeWarning, stacklevel=level)
        self.groups.warn(level)
        res = ChunkedResult.__new__(ChunkedResult)
        res.program, res.rows, res.overflows = prog, self.count, count
        res.instruments = None if self.labels is None else list(self.labels)
        res.out = self.rows_out.path
        res.outputs = self._outputs() if self.rows_out.keep else None
        res._equity, res._held = None, self.bars is not None
        res._column = None if self.bars is None else self.bars.column
        found = (self.given.found() if not self.panel else
                 self.given.found(self.order, self.placed and self._splits_among(), self.pre, self.stamp))
        prog._given_warnings(found, not self.panel, self.given.index)
        if self.bars is not None:
            self.bars.dc.warn()
            res._fill(self.bars, self.absent)
            if self.is_strategy:
                self.bars.facts.warn(res._shown)
            else:
                _at_users_call(res._inner._warn)
            checks.warn(self._dry_fills(res))
            del res._inner, res._shown
        return res

    def _splits_among(self) -> bool:
        """``orders.splits_among`` of the actions table and the panel's instruments."""
        return orders.splits_among(self.split_events, self.labels)

    def _outputs(self):
        """``keep=True``: what the whole backtest returns for a signal, or its result's ``bars``."""
        prog = self.prog
        labels = self.labels
        if self.is_portfolio and not self.panel:
            labels = [prog.name]
            self.rows_out.level_names = [self.rows_out.level_names[0], None]
        frame = self.rows_out.frame(labels)
        if not self.fills and prog.output_names is None:
            frame = frame[prog.name]
        return frame if self.fills or self.panel else prog._mark(frame)

    def _dry_fills(self, res):
        """W0934 (design 0028), from the kept rows."""
        k = self.bars.kept
        volume = k.extra["volume"]
        if not self.prog._fills_bars or not self.bars.has_volume or self.bars.no_volume:
            return None
        names = SimpleNamespace(first=self._first_kept, name=self.bars.name)
        dc = SimpleNamespace(volume=volume, dry=checks._dry(volume), where=names,
                             delist=k.extra["delist"] if not np.isnan(k.extra["delist"]).any() else None)
        if self.is_strategy:
            return checks.strategy_fills(k.cols.__getitem__, dc, self.prog.capacity,
                                         slots=scaling.slot_count(self.prog._broker_names))
        return checks.portfolio_fills(res._inner.bars, dc)

    def _first_kept(self, rows) -> int:
        k = self.bars.kept
        return int(rows[np.lexsort((k.lane[rows], k.t[rows]))[0]])


def _in_prices(values, tick):
    if tick is None:
        return np.asarray(values, dtype=np.float64)
    return np.array([ticks.ticks_to_price(x, tick.numerator, tick.denominator) for x in values], dtype=np.float64)


def _no_repeats(t, lane, piece, base, lanes) -> None:
    key = t.astype(np.int64) * max(lanes, 1) + lane
    if panel._no_duplicates(key, len(key)):
        return
    import pandas as pd
    r = int(np.flatnonzero(pd.Series(key).duplicated())[0])
    codes, labels = piece.inst
    raise ValueError(f"duplicate (timestamp, instrument) pair ({np.asarray(piece.time)[r]}, {labels[codes[r]]!r}) "
                     f"at row {base + r}; each instrument may have one row per timestamp")


def _at_users_call(fn) -> None:
    """Call ``fn``, which warns at its caller's caller, and give its warnings at the user's call instead."""
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        fn()
    for w in got:
        warnings.warn(str(w.message), w.category, stacklevel=engine_py._user_stacklevel())


def _whole_attributes(prog, several) -> dict:
    """The public names of a whole backtest's result, each with the output column that holds it, or None."""
    from .portfolio import Portfolio, PortfolioResult
    if isinstance(prog, Portfolio):
        cls, columns = PortfolioResult, {"bars": "bars", "equity": "equity", "cash": "cash", "weights": "weight",
                                        "carried_in": None}
    elif isinstance(prog, orders.Strategy):
        cls = orders.PanelResult if several else orders.Result
        columns = {"bars": "bars", "equity": "account_equity" if several else "equity"}
        if several:
            columns["cash"] = "account_cash"
    else:
        return {}
    return {**{n: None for n in dir(cls) if not n.startswith("_")}, **columns}


# --- the result (D5) ----------------------------------------------------------------------------------------
class ChunkedResult:
    """The backtest of a source read in chunks (``weir.read_parquet``, ``weir.chunks``; design 0032). Every number is
    the one the backtest of the whole frame gives, bit for bit. In memory it keeps what grows with the instruments,
    the trades and the days, never with the rows:

    - ``rows``, the number of rows run, and ``overflows``, how many fixed-point results overflowed;
    - of a strategy: ``trades`` and ``open_trade``, or on a panel ``open_trades``, as ``Result`` and
      ``PanelResult`` have them; of a portfolio: ``trades``, ``open_trades``, ``fills``, ``turnover`` and
      ``counts``, as ``PortfolioResult`` has them;
    - ``stats()`` and ``period_equity()``.

    A portfolio's ``turnover`` has one value, with its time, per rebalance: about 16 bytes each, and more than
    twice that while the result is put together. One that rebalances on every bar has as many as there are bars.

    **Nothing per row is kept**, equity included, unless you ask. ``backtest(source, out="run.parquet")`` writes
    every per-row output to a Parquet file as it runs, with the index of the data: ``pd.read_parquet(res.out)`` is
    the signal's output, or a result's ``bars``. A file that is there already is replaced, once the run is complete.
    ``out`` can't be a file that is read, nor in the folder that is read.
    ``backtest(source, keep=True)`` keeps them in memory, in ``outputs``, which costs what a whole backtest's do."""

    def _fill(self, bars, absent) -> None:
        prog = self.program
        self._equity = bars.equity
        self.capital = prog.sleeve if bars.is_strategy and bars.single else prog.capital
        inner = bars.result(absent)
        self._inner, self._shown = inner, bars.shown
        self.trades = inner.trades
        if bars.is_strategy and bars.single:
            self.open_trade = inner.open_trade
        else:
            self.open_trades = inner.open_trades
        if not bars.is_strategy:
            turnover = bars.turnovers()
            self.fills, self.counts = inner.fills, inner.counts
            self.turnover = inner.turnover if turnover is None else turnover

    def __getattr__(self, name):
        """What a whole backtest's result has and this one doesn't says how to get it."""
        prog = self.__dict__.get("program")
        whole = _whole_attributes(prog, self.__dict__.get("instruments") is not None) if prog is not None else {}
        if name.startswith("_") or name not in whole:
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}", name=name, obj=self)
        column = whole[name]
        if column is None:
            how = ("it needs every bar. Run the backtest on the whole data, such as "
                   f"`{prog.name}.backtest(pd.read_parquet(path)).{name}`")
        else:
            what = "`outputs`" if name == "bars" else f"the column `{column}` of `outputs`"
            how = f"it is {what}" + ("" if self.outputs is not None else
                                     ", which `backtest(source, keep=True)` keeps in memory, or the file that `out=` "
                                     "writes" if name == "bars" else
                                     ", which `backtest(source, keep=True)` keeps in memory, or of the file `out=` "
                                     "writes")
            if name == "equity" and self.outputs is None:
                how += ". For the end of each period, use `period_equity()`"
        raise AttributeError(f"a backtest read in chunks has no `{name}`: {how}", name=name, obj=self)

    def period_equity(self, freq="B"):
        """Equity at the end of each period of ``freq`` (a pandas offset of one or more whole days), as ``stats()``
        samples it: a Series, NaN for a period without bars."""
        e = self._points(freq, "period_equity(freq=...)")
        return resampled(e, freq, "last")

    def _points(self, freq, what):
        """The equity ``stats()`` reads: the kept points for a grid of whole days, else every bar."""
        import pandas as pd
        if not self._held:
            raise AttributeError(f"`{self.program.name}` is a signal: it has no equity")
        if self._equity is not None and freq:
            e = self._equity.series()
            if _whole_days(freq, e.index):
                return e
        if self.outputs is None and self.out is None:
            why = (f"`{what}` with freq={freq!r} reads the equity of every bar" if self._equity is not None else
                   f"the bars have no dates, so `{what}` reads the equity of every bar")
            raise ValueError(f"{why}, and a backtest in chunks keeps none: run it with `out=\"run.parquet\"` (it is "
                             "read back from the file) or `keep=True`")
        frame = self.outputs
        if frame is None:
            import pyarrow.parquet as pq
            frame = pq.read_table(self.out, columns=[self._column], use_pandas_metadata=True).to_pandas()
        e = frame[self._column].rename("equity")
        if not isinstance(e.index, pd.MultiIndex):
            return e
        level = e.index.get_level_values(0)
        first = np.r_[True, np.asarray(level[1:] != level[:-1])] if len(level) else np.zeros(0, dtype=bool)
        return pd.Series(e.to_numpy()[first], index=level[first], name="equity")

    def stats(self, periods=252, freq="B") -> dict:
        """The statistics ``Result.stats()`` gives on the same rows, exactly. They come from each day's closing
        equity, so ``freq`` must be made of whole days. Four cases need every bar's equity: ``freq=None`` (one
        period per bar), a shorter one such as ``"h"``, hours that make days (``"24h"``) on bars across a clock
        change, and bars without dates. They read it back from the ``out=`` file, a column at a time, or from
        ``keep=True``."""
        e = self._points(freq, "stats()")
        out = stats(e, self.trades["pnl"].to_numpy(dtype=float), self.capital, periods=periods, freq=freq)
        out = from_opening(out, e, self.capital, freq)
        return orders._point_in_time(self.program, out)

    @property
    def restated(self) -> bool:
        """See ``Result.restated``."""
        return self.program.restated

    def __repr__(self) -> str:
        what = "" if self.instruments is None else f", {len(self.instruments)} instruments"
        what += f", {len(self.trades)} trades" if self._held else ""
        if self.outputs is None:
            what += ("; per-row outputs dropped (keep them with out= or keep=True)" if self.out is None
                     else f"; per-row outputs in {self.out}")
        return f"<weir chunked result {self.program.name}: {self.rows:,} rows{what}>"
