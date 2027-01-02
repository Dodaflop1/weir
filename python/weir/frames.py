"""Polars and Arrow input (#7), without making either library a dependency.

Neither library is imported unless the caller passes one of its objects: a
value is recognised by the module its type comes from, and by then the
library is already loaded. Columns become the float64 numpy arrays the
engines read:

* a float64 column with no nulls in one chunk is used in place (zero-copy);
* anything else is converted, with nulls becoming NaN;
* a timestamp column (any unit, any time zone) becomes ``datetime64`` in UTC,
  with nulls as NaT, and then goes through the same validation as pandas.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import sys
from collections import Counter

import numpy as np

POLARS, ARROW = "polars", "arrow"


class Native:
    """Stands in for a pandas index when the input was a Polars / Arrow frame:
    there is no index, and results are built in that library."""
    __slots__ = ("kind",)

    def __init__(self, kind: str):
        self.kind = kind


def _lib(obj) -> str | None:
    mod = type(obj).__module__ or ""
    if mod == "polars" or mod.startswith("polars."):
        return POLARS
    if mod == "pyarrow" or mod.startswith("pyarrow."):
        return ARROW
    return None


def frame_kind(data) -> str | None:
    """POLARS for a polars.DataFrame, ARROW for a pyarrow.Table / RecordBatch, else None."""
    lib = _lib(data)
    if lib == POLARS:
        pl = sys.modules["polars"]
        if isinstance(data, pl.LazyFrame):
            raise TypeError("pass a polars.DataFrame, not a LazyFrame: call `.collect()` first")
        return POLARS if isinstance(data, pl.DataFrame) else None
    if lib == ARROW:
        pa = sys.modules["pyarrow"]
        return ARROW if isinstance(data, (pa.Table, pa.RecordBatch)) else None
    return None


class Repeated:
    """Stands in for the columns of an Arrow table that share a name: ``one_column`` refuses them where one is read."""
    __slots__ = ("count",)

    def __init__(self, count: int):
        self.count = count


def frame_columns(data, kind: str) -> dict:
    """Column name -> the library's own column object (no data is touched)."""
    if kind == POLARS:
        return {name: data.get_column(name) for name in data.columns}
    names = data.schema.names
    out = dict(zip(names, data.columns))
    if len(out) < len(names):
        out.update({name: Repeated(n) for name, n in Counter(names).items() if n > 1})
    return out


class NotOneColumn(ValueError):
    """An input that isn't one column of values (``one_column``)."""


def one_column(col, name: str, of: str = "the data"):
    """``col`` as one column of values: itself, or a table of n rows by 1 as its only column. The engines read a
    column's memory row by row, so a table with several (what pandas gives for a name that two columns share)
    would be read as other rows' values: those are refused. ``of``: the table the column is in, for the error."""
    if isinstance(col, (list, tuple)) and len(col) and isinstance(col[0], (list, tuple, np.ndarray)):
        col = np.asarray(col)
    names = None
    if isinstance(col, Repeated):
        names = [name] * col.count
    elif _lib(col) is not None:
        kind = None if _is_column(col) else frame_kind(col)
        if kind is not None:  # a whole Polars or Arrow table
            names = list(col.columns) if kind == POLARS else list(col.schema.names)
            col = col if len(names) != 1 else col.get_column(names[0]) if kind == POLARS else col.column(0)
    elif hasattr(col, "columns") and getattr(col, "ndim", 0) == 2:
        names = list(col.columns)
        col = col if len(names) != 1 else col.iloc[:, 0]
    if names is not None and len(names) != 1:
        if names and all(isinstance(n, str) and n == name for n in names):
            raise NotOneColumn(f"{of} has {len(names)} columns named `{name}`, so it isn't clear which one to read: "
                               "keep one, or rename the others")
        some = ", ".join(map(str, names[:3])) + (", ..." if len(names) > 3 else "")
        raise NotOneColumn(f"`{name}` was given a table of {len(names)} columns" + (f" ({some})" if names else "")
                           + ": give it one column")
    if getattr(col, "ndim", 1) > 1:
        if col.ndim == 2 and col.shape[1] == 1:
            return np.asarray(col)[:, 0]
        raise NotOneColumn(f"input `{name}` must be a single column, found an array of shape {tuple(col.shape)}")
    return col


class Columns(dict):
    """An event or actions table's columns, each checked by ``one_column`` when it is read: a repeated column that
    nothing reads is harmless."""

    def __init__(self, cols, of: str):
        super().__init__(cols)
        self.of = of

    def __getitem__(self, name):
        return one_column(super().__getitem__(name), name, self.of)


def _arrow_array(col):
    """One pyarrow.Array from an Array or ChunkedArray (several chunks are joined: a copy)."""
    pa = sys.modules["pyarrow"]
    if isinstance(col, pa.ChunkedArray):
        if col.num_chunks == 1:
            return col.chunk(0)
        if col.num_chunks == 0:
            return pa.array([], type=col.type)
        return col.combine_chunks()
    return col


def _is_column(col) -> bool:
    lib = _lib(col)
    if lib == POLARS:
        return isinstance(col, sys.modules["polars"].Series)
    if lib == ARROW:
        pa = sys.modules["pyarrow"]
        return isinstance(col, (pa.Array, pa.ChunkedArray))
    return False


def as_float64(col, name: str) -> np.ndarray:
    """A contiguous float64 array; zero-copy for a null-free float64 column in one chunk."""
    col = one_column(col, name)
    lib = _lib(col) if _is_column(col) else None
    if lib == POLARS:
        pl = sys.modules["polars"]
        if col.dtype == pl.Float64 and col.null_count() == 0 and col.n_chunks() == 1:
            return col.to_numpy(allow_copy=False)
        try:
            col = col.cast(pl.Float64)
        except Exception as e:
            raise TypeError(f"input `{name}` has polars type {col.dtype}, which is not numeric") from e
        return np.ascontiguousarray(one_column(col.to_numpy(), name), dtype=np.float64)  # nulls -> NaN; not a struct
    if lib == ARROW:
        import pyarrow as pa
        import pyarrow.compute as pc
        arr = _arrow_array(col)
        if pa.types.is_float64(arr.type) and arr.null_count == 0:
            return arr.to_numpy(zero_copy_only=True)
        try:
            arr = pc.cast(arr, pa.float64())
        except Exception as e:
            raise TypeError(f"input `{name}` has Arrow type {arr.type}, which is not numeric") from e
        return np.ascontiguousarray(arr.to_numpy(zero_copy_only=False), dtype=np.float64)  # nulls -> NaN
    return np.ascontiguousarray(one_column(pandas_float64(col), name))  # again: an object that only numpy can open


def pandas_float64(values) -> np.ndarray:
    """``values`` (a pandas Series, Index or DataFrame, or anything numpy takes) as float64, with a missing value of
    a nullable column (``Float64``, ``Int64``, ``boolean``: ``pd.NA``) as NaN. pandas 3 reads it so by itself; before
    that, pandas refuses to convert it (LUC-165)."""
    dtypes = getattr(values, "dtypes", None)  # numpy arrays and lists have none
    if dtypes is None:
        return np.asarray(values, dtype=np.float64)
    pd = sys.modules["pandas"]
    if any(getattr(d, "na_value", None) is pd.NA and d.kind in "biuf"
           for d in (dtypes if values.ndim == 2 else [dtypes])):
        return values.to_numpy(dtype=np.float64, na_value=np.nan)
    return values.to_numpy(dtype=np.float64) if values.ndim == 2 else np.asarray(values, dtype=np.float64)


def source(data) -> tuple[dict, object]:
    """One instrument's data as (column name -> column, index): a pandas
    DataFrame's index (as a ``DatetimeIndex`` if it holds times:
    ``clock.time_index``), ``Native`` for a Polars / Arrow frame, None for a dict
    or no data. Columns are left as given (no data is touched)."""
    if data is None:
        return {}, None
    kind = frame_kind(data)
    if kind is not None:  # Polars / Arrow: no index; results come back in the same library
        return frame_columns(data, kind), Native(kind)
    if hasattr(data, "columns") and hasattr(data, "index"):  # pandas DataFrame
        from .clock import time_index
        return {c: data[c] for c in data.columns}, time_index(data.index)
    if isinstance(data, dict):
        return dict(data), None
    whole_table(data)
    raise TypeError("pass a pandas or Polars DataFrame, a pyarrow Table or RecordBatch, a dict of arrays, or "
                    "keyword arrays")


LABELS = "weir_label_horizon"  # the `attrs` key that marks a training set's labels: {column: horizon in rows}
OUT_OF_FOLD = "weir_out_of_fold"  # and the one that marks cross-validation's predictions


def refuse_labels(name: str, data, cols) -> None:
    """W0110: a training set's labels (``ts.y``, or a column of it), or predictions from cross-validation, given to a
    program as data or as an event table (design 0030, D3 and D10)."""
    for what, v in (("data", data), *cols.items()):
        attrs = getattr(v.table if type(v).__name__ == "OutOfFold" else v, "attrs", None)
        if not attrs or not (attrs.get(LABELS) or attrs.get(OUT_OF_FOLD)):
            continue
        from .diagnostics import Diagnostic, WeirError
        where = "its data" if what == "data" else f"`{what}`"
        if attrs.get(LABELS):
            raise WeirError([Diagnostic(
                "W0110", f"`{name}` is given a training set's labels as {where}", None, "",
                ["a label is known only after its horizon, so nothing that trades can read it",
                 "to trade on a model, give the program its predictions: `weir.ml.walk_forward_predict`"])])
        raise WeirError([Diagnostic(
            "W0110", f"`{name}` is given out-of-fold predictions as {where}", None, "",
            ["cross-validation's models are trained on later data, or judged only on rows whose label came to be "
             "known: no strategy could have had these predictions",
             "use `weir.ml.walk_forward_predict`, whose models are trained on the past alone, and pass its `.table`"])])


def whole_table(data, what: str = "this") -> None:
    """Refuse data read in chunks (``weir.read_parquet``, ``weir.chunks``) where a whole table is needed."""
    from .chunked import Chunks
    if isinstance(data, Chunks):
        raise TypeError(f"{what} needs the whole table: data read in chunks (`weir.read_parquet`, `weir.chunks`) is for "
                        "`backtest` alone. Load it first, such as with `pd.read_parquet`")


def pandas_table(data, what: str, name: str, indexed: str = "", series: bool = False):
    """Refuse a table that isn't a pandas one, for a function (``what``) that reads its index, or its rows as pandas
    has them. ``indexed``: what by."""
    import pandas as pd
    if isinstance(data, (pd.DataFrame, pd.Series)):
        return
    kind = type(data)
    lib = {POLARS: "Polars", ARROW: "Arrow"}.get(_lib(data))
    got = f"{lib} {kind.__name__}" if lib else kind.__name__
    of = "Series" if series else "DataFrame"
    message = f"`{what}` takes `{name}` as a pandas {of}{indexed}, not {'an' if got[0] in 'AEIOUaeiou' else 'a'} {got}"
    if frame_kind(data) is not None:
        message += (f". Convert it first, such as `{name} = {name}.to_pandas()" +
                    (".set_index(\"t\")`, with the name of your time column" if indexed else "`"))
    raise TypeError(message)


def labels(data, index):
    """``index``, from ``source(data)``, as the data has it: a signal's output lines up with its own table."""
    return index if index is None or isinstance(index, Native) else data.index


def time_values(col):
    """A Polars / Arrow timestamp column as numpy ``datetime64`` (UTC, nulls as NaT),
    for ``clock.to_us``; integer microseconds pass through. Other values unchanged."""
    lib = _lib(col) if _is_column(col) else None
    if lib == POLARS:
        return col.to_numpy()  # Datetime(unit, tz) -> datetime64[unit] in UTC, nulls -> NaT
    if lib == ARROW:
        return _arrow_array(col).to_numpy(zero_copy_only=False)  # timestamp(unit, tz) -> datetime64[unit] UTC
    return col


def shape(kind: str, out: np.ndarray, name: str, output_names) -> object:
    """Engine output in the input's own type: a Series / Array for one output,
    a DataFrame / Table for several."""
    if kind == POLARS:
        pl = sys.modules["polars"]
        if output_names is None:
            return pl.Series(name, out[0])
        return pl.DataFrame({n: out[i] for i, n in enumerate(output_names)})
    pa = sys.modules["pyarrow"]
    if output_names is None:
        return pa.array(out[0])
    return pa.table({n: out[i] for i, n in enumerate(output_names)})
