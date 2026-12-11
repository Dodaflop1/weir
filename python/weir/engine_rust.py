"""ctypes binding to the Rust engine's C ABI (``engine-capi/``, over the ``weir-signals``
crate in ``engine/``), built by ``scripts/build_engine.py``."""

from __future__ import annotations

import ctypes
import os
import sys

import numpy as np

from . import clock
from . import snapshot as _snap
from .ticks import warn_overflow

_HERE = os.path.dirname(os.path.abspath(__file__))
_NAMES = {"win32": "weir_engine.dll", "darwin": "libweir_engine.dylib"}
_LIB_PATH = os.environ.get("WEIR_ENGINE_LIB") or os.path.join(_HERE, "_lib", _NAMES.get(sys.platform, "libweir_engine.so"))

_lib = None
_load_error = None

_dptr = ctypes.POINTER(ctypes.c_double)


class _Overflow(ctypes.Structure):
    _fields_ = [("count", ctypes.c_uint64), ("first_row", ctypes.c_size_t)]


class _TickError(ctypes.Structure):
    """``WeirTickError`` in ``engine-capi/src/lib.rs``: why the engine rejected a tick."""
    _fields_ = [("kind", ctypes.c_uint32), ("input", ctypes.c_size_t), ("row", ctypes.c_int64),
                ("expected", ctypes.c_size_t), ("got_count", ctypes.c_size_t),
                ("last", ctypes.c_double), ("got", ctypes.c_double), ("lane", ctypes.c_int64)]


class _PanelOverflow(ctypes.Structure):
    _fields_ = [("count", ctypes.c_uint64), ("first_row", ctypes.c_size_t), ("first_lane", ctypes.c_size_t)]


class _SnapshotError(ctypes.Structure):
    """``WeirSnapshotError`` in ``engine-capi/include/weir.h``: why a snapshot was refused."""
    _fields_ = [("kind", ctypes.c_uint32), ("expected", ctypes.c_uint64), ("found", ctypes.c_uint64),
                ("offset", ctypes.c_size_t), ("needed", ctypes.c_size_t), ("got", ctypes.c_size_t)]


_TIME_WENT_BACK, _TIME_IS_NAN = 4, 5
_CALENDAR_RANGE, _TOO_CLOSE = 10, 11  # design 0018: a timeframe's calendar range and `bar=` spacing


def _tf_error(ir, detail, row):
    """The Python engine's exception for a timeframe check the Rust engine
    failed (`TickError::CalendarRange` / `TooClose`), or None."""
    from .engine_py import spacing_error, tf_spacing, tf_tables
    name = ir.inputs[detail.input][0]
    if detail.kind == _TOO_CLOSE:
        bar = dict(tf_spacing(ir)).get(detail.input, 0.0)
        return spacing_error(name, row, bar, detail.got - detail.last)
    if detail.kind == _CALENDAR_RANGE:
        from .calendars import range_error
        for i, tab in tf_tables(ir):
            if i == detail.input and not tab.contains(detail.got):
                return range_error(name, row, detail.got, tab)
    return None
_bptr = ctypes.POINTER(ctypes.c_uint8)


_warned = False  # the fallback warning was given (in this process, or in a sweep's parent)


def _user_stacklevel() -> int:
    """The `stacklevel` of the innermost frame outside the weir package, as seen from `warnings.warn`'s caller."""
    pkg = os.path.dirname(os.path.abspath(__file__)) + os.sep
    f, level = sys._getframe(2), 2
    while f is not None and os.path.abspath(f.f_code.co_filename).startswith(pkg):
        f, level = f.f_back, level + 1
    return level


def _warn_fallback() -> None:
    """Once per process, when the Rust engine can't be loaded and Weir falls
    back to the much slower Python engine, which must not happen silently
    (LUC-115). It is an `EngineWarning`, not a `WeirWarning`, so that
    ignoring `WeirWarning` (a common way to quiet a backtest's data
    warnings) doesn't hide it, and it points at the user's call.
    ``WEIR_ENGINE=python`` asks for that engine and doesn't warn."""
    global _warned
    if _warned:
        return
    _warned = True
    import warnings
    from .diagnostics import EngineWarning
    warnings.warn(f"the Rust engine could not be loaded, so Weir runs on the Python reference engine (same "
                  f"results, much slower): {_load_error.rstrip('. ')}. Reinstall weir-signals, or in a checkout run "
                  "`python scripts/build_engine.py`; set WEIR_ENGINE=python to use the Python engine without "
                  "this warning", EngineWarning, stacklevel=_user_stacklevel())


def _load():
    """The engine library, or None (the reason in `_load_error`). Never warns: `available()` does."""
    global _lib, _load_error
    if _lib is not None or _load_error is not None:
        return _lib
    if os.environ.get("WEIR_ENGINE") == "python":
        _load_error = "disabled by WEIR_ENGINE=python"
        return None
    try:
        # a bare name (no separator) is found by the loader's own search (LD_LIBRARY_PATH, PATH)
        if os.sep in _LIB_PATH or (os.altsep and os.altsep in _LIB_PATH):
            if not os.path.exists(_LIB_PATH):
                raise OSError("no such file")
        lib = ctypes.CDLL(_LIB_PATH)
        _declare(lib)
    except (OSError, AttributeError) as e:  # AttributeError: a library older than this package (a missing symbol)
        _load_error = str(e) if _LIB_PATH in str(e) else f"{_LIB_PATH}: {e}"  # the OS message may name it already
        return None
    _lib = lib
    return lib


def _declare(lib) -> None:
    """Declare the C ABI's signatures on ``lib``."""
    lib.weir_compile.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.weir_compile.restype = ctypes.c_void_p
    lib.weir_compile_with_time_inputs.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t,
                                                  ctypes.c_char_p, ctypes.c_size_t]
    lib.weir_compile_with_time_inputs.restype = ctypes.c_void_p
    # Pointer results must be declared: ctypes' default restype (c_int) truncates them to 32 bits.
    lib.weir_program_from_ir.argtypes = [ctypes.c_char_p]
    lib.weir_program_from_ir.restype = ctypes.c_void_p
    lib.weir_program_free.argtypes = [ctypes.c_void_p]
    lib.weir_program_free.restype = None
    lib.weir_batch.argtypes = [ctypes.c_void_p, ctypes.POINTER(_dptr), ctypes.c_size_t, ctypes.c_size_t, _dptr,
                               ctypes.c_char_p, ctypes.c_size_t]
    lib.weir_batch.restype = ctypes.c_int
    if hasattr(lib, "weir_batch_with_overflow"):
        lib.weir_batch_with_overflow.argtypes = [*lib.weir_batch.argtypes, ctypes.POINTER(_Overflow)]
        lib.weir_batch_with_overflow.restype = ctypes.c_int
        lib.weir_stream_overflowed.argtypes = [ctypes.c_void_p]
        lib.weir_stream_overflowed.restype = ctypes.c_uint64
    lib.weir_stream_new.argtypes = [ctypes.c_void_p]
    lib.weir_stream_new.restype = ctypes.c_void_p
    lib.weir_stream_free.argtypes = [ctypes.c_void_p]
    lib.weir_stream_free.restype = None
    lib.weir_stream_update.argtypes = [ctypes.c_void_p, _dptr, ctypes.c_size_t]
    lib.weir_stream_update.restype = ctypes.c_double
    lib.weir_stream_last_error.argtypes = [ctypes.c_void_p, ctypes.POINTER(_TickError), ctypes.c_char_p,
                                           ctypes.c_size_t]
    lib.weir_stream_last_error.restype = ctypes.c_int
    lib.weir_stream_feed.argtypes = [ctypes.c_void_p, ctypes.POINTER(_dptr), ctypes.c_size_t, ctypes.c_size_t, _dptr]
    lib.weir_stream_feed.restype = ctypes.c_int
    lib.weir_program_outputs.argtypes = [ctypes.c_void_p]
    lib.weir_program_outputs.restype = ctypes.c_size_t
    lib.weir_stream_update_into.argtypes = [ctypes.c_void_p, _dptr, ctypes.c_size_t, _dptr, ctypes.c_size_t]
    lib.weir_stream_update_into.restype = ctypes.c_int
    # panels (design 0004): lane-major arrays
    lib.weir_panel_batch.argtypes = [ctypes.c_void_p, ctypes.POINTER(_dptr), ctypes.c_size_t, _bptr, ctypes.c_size_t,
                                     ctypes.c_size_t, _dptr, ctypes.c_char_p, ctypes.c_size_t,
                                     ctypes.POINTER(_PanelOverflow)]
    lib.weir_panel_batch.restype = ctypes.c_int
    _sptr = ctypes.POINTER(ctypes.c_size_t)  # LUC-57: the present cells only
    lib.weir_panel_batch_long.argtypes = [ctypes.c_void_p, ctypes.POINTER(_dptr), ctypes.c_size_t, _sptr, _sptr,
                                          ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, _dptr, ctypes.c_char_p,
                                          ctypes.c_size_t, ctypes.POINTER(_PanelOverflow)]
    lib.weir_panel_batch_long.restype = ctypes.c_int
    # design 0017, phase 5: the same run, storing only the selected outputs
    lib.weir_panel_batch_long_outputs.argtypes = [ctypes.c_void_p, ctypes.POINTER(_dptr), ctypes.c_size_t, _sptr,
                                                  _sptr, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, _sptr,
                                                  ctypes.c_size_t, _dptr, ctypes.c_char_p, ctypes.c_size_t,
                                                  ctypes.POINTER(_PanelOverflow)]
    lib.weir_panel_batch_long_outputs.restype = ctypes.c_int
    lib.weir_panel_stream_new.argtypes = [ctypes.c_void_p]
    lib.weir_panel_stream_new.restype = ctypes.c_void_p
    lib.weir_panel_stream_free.argtypes = [ctypes.c_void_p]
    lib.weir_panel_stream_free.restype = None
    lib.weir_stream_update_panel.argtypes = [ctypes.c_void_p, _dptr, ctypes.c_size_t, _bptr, ctypes.c_size_t, _dptr,
                                             ctypes.c_size_t]
    lib.weir_stream_update_panel.restype = ctypes.c_int
    lib.weir_panel_stream_last_error.argtypes = [ctypes.c_void_p, ctypes.POINTER(_TickError), ctypes.c_char_p,
                                                 ctypes.c_size_t]
    lib.weir_panel_stream_last_error.restype = ctypes.c_int
    lib.weir_panel_stream_overflowed.argtypes = [ctypes.c_void_p]
    lib.weir_panel_stream_overflowed.restype = ctypes.c_uint64
    lib.weir_panel_stream_reserve_lanes.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.weir_panel_stream_reserve_lanes.restype = ctypes.c_int
    lib.weir_panel_stream_lanes.argtypes = [ctypes.c_void_p]
    lib.weir_panel_stream_lanes.restype = ctypes.c_size_t
    # snapshots (design 0006, D7)
    lib.weir_last_error.argtypes = []
    lib.weir_last_error.restype = ctypes.c_char_p
    lib.weir_program_fingerprint.argtypes = [ctypes.c_void_p]
    lib.weir_program_fingerprint.restype = ctypes.c_uint64
    lib.weir_stream_ticks.argtypes = [ctypes.c_void_p]
    lib.weir_stream_ticks.restype = ctypes.c_uint64
    for kind in ("stream", "panel_stream"):
        snap, restore = getattr(lib, f"weir_{kind}_snapshot"), getattr(lib, f"weir_{kind}_restore")
        snap.argtypes = [ctypes.c_void_p, _bptr, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        snap.restype = ctypes.c_int
        restore.argtypes = [ctypes.c_void_p, _bptr, ctypes.c_size_t, ctypes.POINTER(_SnapshotError)]
        restore.restype = ctypes.c_void_p


def _tf():
    from . import engine_py
    return engine_py


def available() -> bool:
    """Whether the engine loaded; if not, warns once (unless asked for the Python engine)."""
    ok = _load() is not None
    if not ok and os.environ.get("WEIR_ENGINE") != "python":
        _warn_fallback()
    return ok


def _col_ptrs(columns):
    cols = [np.ascontiguousarray(c, dtype=np.float64) for c in columns]
    arr = (_dptr * max(1, len(cols)))(*[c.ctypes.data_as(_dptr) for c in cols])
    return cols, arr


def _usize(a) -> np.ndarray:
    """Indices as ``size_t`` for the C ABI: a view of an ``intp`` array (the
    grid's own dtype, same size), a copy only for another dtype (LUC-71).
    A negative index wraps as it does in a copy, and the engine rejects it."""
    a = np.ascontiguousarray(a)
    return a.view(np.uintp) if a.dtype == np.intp else np.ascontiguousarray(a, dtype=np.uintp)


def _snapshot(fn, h) -> bytes:
    """A stream's snapshot through the C ABI's two calls: the size, then the bytes."""
    n = ctypes.c_size_t()
    if fn(h, None, 0, ctypes.byref(n)) != 0:
        raise RuntimeError("engine error while sizing a snapshot")
    buf = (ctypes.c_uint8 * max(1, n.value))()
    if fn(h, buf, n.value, ctypes.byref(n)) != 0:
        raise RuntimeError("engine error while writing a snapshot")
    return bytes(buf[:n.value])


def _restore(lib, fn, program_h, data):
    """A new stream handle restored from ``data``, or the snapshot error as a Python exception."""
    data = bytes(data)
    buf = (ctypes.c_uint8 * max(1, len(data))).from_buffer_copy(data or b"\0")
    err = _SnapshotError()
    h = fn(program_h, buf, len(data), ctypes.byref(err))
    if not h:
        msg = (lib.weir_last_error() or b"").decode()
        raise _snap.from_c(err.kind, err.expected, err.found, err.offset, err.needed, err.got, msg)
    return h


class RustProgram:
    """A program in the Rust engine. ``text`` is the program's text as a Rust
    process loads it (a saved signal's IR 7 / 8, so that snapshots name the
    same fingerprint as ``Program::load`` of the saved file), else ``ir.to_text()``."""

    def __init__(self, ir, text: str | None = None):
        lib = _load()
        if lib is None:
            raise RuntimeError(f"Rust engine unavailable: {_load_error}")
        self._lib = lib
        self.ir = ir
        # counts and warns about fixed-point overflows: a ticked program, or a portfolio with lots (design 0015)
        self._ticked = getattr(ir, "counts_overflow", getattr(ir, "ticked", False))
        self._lots = getattr(ir, "lots", False)
        err = ctypes.create_string_buffer(512)
        # timestamp inputs: the engine rejects ticks that go back in time
        times = [i for i, (_, ty) in enumerate(getattr(ir, "inputs", ())) if ty.is_time]
        text = ir.to_text() if text is None else text
        h = lib.weir_compile_with_time_inputs(text.encode(), (ctypes.c_size_t * max(1, len(times)))(*times),
                                              len(times), err, len(err))
        if not h:
            raise RuntimeError(f"engine rejected IR: {err.value.decode()}")
        self._h = h
        self.n_out = lib.weir_program_outputs(h)

    def __del__(self):
        h = getattr(self, "_h", None)
        if h:
            self._lib.weir_program_free(h)
            self._h = None

    def batch(self, columns) -> np.ndarray:
        """Column schedule; returns (n_outputs, T)."""
        _tf().tf_checks(self.ir, columns)  # a timeframe's checks, with the Python engine's messages
        cols, ptrs = _col_ptrs(columns)
        T = len(cols[0]) if cols else 0
        out = np.empty((self.n_out, T), dtype=np.float64)
        err = ctypes.create_string_buffer(512)
        args = (self._h, ptrs, len(cols), T, out.ctypes.data_as(_dptr), err, len(err))
        if self._ticked:
            overflow = _Overflow()
            rc = self._lib.weir_batch_with_overflow(*args, ctypes.byref(overflow))
        else:
            rc = self._lib.weir_batch(*args)
        if rc != 0:
            raise RuntimeError(f"engine error: {err.value.decode()}")
        if self._ticked:
            warn_overflow(overflow.count, overflow.first_row, self._lots)
        return out

    def batch_panel(self, columns, presence, rows=None) -> np.ndarray:
        """Column schedule over a panel (design 0004), as ``PyProgram.batch_panel``:
        ``columns`` are (T, N) grids, one per input, ``presence`` the (T, N)
        mask, ``rows`` (T, N), if given, the long row of each cell for the
        overflow warning. Returns (n_outputs, T, N)."""
        presence = np.asarray(presence, dtype=bool)
        T, N = presence.shape
        _tf().tf_panel_checks(self.ir, columns, presence, rows)
        # the engine takes lane-major arrays: lane l's rows are contiguous
        cols, ptrs = _col_ptrs([np.asarray(c, dtype=np.float64).T for c in columns])
        mask = np.ascontiguousarray(presence.T, dtype=np.uint8)
        out = np.empty((self.n_out, N, T), dtype=np.float64)
        err = ctypes.create_string_buffer(512)
        overflow = _PanelOverflow()
        rc = self._lib.weir_panel_batch(self._h, ptrs, len(cols), mask.ctypes.data_as(_bptr), N, T,
                                        out.ctypes.data_as(_dptr), err, len(err), ctypes.byref(overflow))
        if rc != 0:
            raise RuntimeError(f"engine error: {err.value.decode()}")
        if self._ticked and overflow.count:
            r, lane = overflow.first_row, overflow.first_lane
            warn_overflow(overflow.count, int(rows[r, lane]) if rows is not None else r, self._lots)
        return out.transpose(0, 2, 1)

    def batch_panel_long(self, columns, t, lane, lanes: int, rows: int, cells=None, outputs=None) -> np.ndarray:
        """Column schedule over a panel given as its present cells (LUC-57), as
        ``PyProgram.batch_panel_long``: ``columns`` (R,) each, one per input,
        ``t`` / ``lane`` (R,) each cell's grid row and lane, timestamp-major
        (``t`` never decreases); ``lanes`` and ``rows`` the grid's shape.
        ``cells`` (R,), if given, labels each cell with its long row for the
        overflow warning. Returns (n_outputs, R), the bits ``batch_panel``
        gives those cells, in memory proportional to R. With ``outputs``
        (output indices, design 0017 phase 5), (len(outputs), R) through
        ``weir_panel_batch_long_outputs``: every output is computed, only
        those are stored, and each has the same bits."""
        R = len(t)
        sel = _tf().output_selection(outputs, self.n_out)
        _tf().tf_long_checks(self.ir, columns, t, lane, lanes, cells)
        cols, ptrs = _col_ptrs(columns)
        row_ix, lane_ix = _usize(t), _usize(lane)
        sp = ctypes.POINTER(ctypes.c_size_t)
        out = np.empty((self.n_out if sel is None else len(sel), R), dtype=np.float64)
        err = ctypes.create_string_buffer(512)
        overflow = _PanelOverflow()
        if sel is None:
            rc = self._lib.weir_panel_batch_long(self._h, ptrs, len(cols), row_ix.ctypes.data_as(sp),
                                                 lane_ix.ctypes.data_as(sp), R, lanes, rows,
                                                 out.ctypes.data_as(_dptr), err, len(err), ctypes.byref(overflow))
        else:
            sel = _usize(sel)
            rc = self._lib.weir_panel_batch_long_outputs(self._h, ptrs, len(cols), row_ix.ctypes.data_as(sp),
                                                         lane_ix.ctypes.data_as(sp), R, lanes, rows,
                                                         sel.ctypes.data_as(sp), len(sel),
                                                         out.ctypes.data_as(_dptr), err, len(err),
                                                         ctypes.byref(overflow))
        if rc != 0:
            raise RuntimeError(f"engine error: {err.value.decode()}")
        if self._ticked and overflow.count:
            i = int(np.flatnonzero((row_ix == overflow.first_row) & (lane_ix == overflow.first_lane))[0])
            warn_overflow(overflow.count, int(cells[i]) if cells is not None else i, self._lots)
        return out

    @property
    def fingerprint(self) -> int:
        return self._lib.weir_program_fingerprint(self._h)

    def stream(self) -> "RustStream":
        return RustStream(self)

    def panel_stream(self) -> "RustPanelStream":
        return RustPanelStream(self)

    def restore(self, data) -> "RustStream":
        """A stream restored from ``data`` (``Stream::restore``); raises a ``weir.snapshot.SnapshotError``."""
        return RustStream(self, _restore(self._lib, self._lib.weir_stream_restore, self._h, data))

    def restore_panel(self, data) -> "RustPanelStream":
        """A panel stream restored from ``data`` (``PanelStream::restore``)."""
        return RustPanelStream(self, _restore(self._lib, self._lib.weir_panel_stream_restore, self._h, data))


class RustStream:
    def __init__(self, program: RustProgram, handle=None):
        self._program = program  # keep the program alive
        self._lib = program._lib
        self._h = handle if handle is not None else self._lib.weir_stream_new(program._h)
        self._n = len(program.ir.inputs)
        self._buf = (ctypes.c_double * max(1, self._n))()
        self._update = self._lib.weir_stream_update
        self._failed = self._lib.weir_stream_last_error
        self._n_out = program.n_out
        self._out = (ctypes.c_double * self._n_out)()

    def __del__(self):
        h = getattr(self, "_h", None)
        if h:
            self._lib.weir_stream_free(h)
            self._h = None

    def update(self, values) -> float:
        buf = self._buf
        for i, v in enumerate(values):
            buf[i] = v
        v = self._update(self._h, buf, self._n)
        # NaN is also what a rejected tick returns; the engine says which it was
        if v != v and self._failed(self._h, None, None, 0):
            raise self._error("updating")
        return v

    def _error(self, what: str) -> Exception:
        """The exception for a call the engine rejected; it changed nothing."""
        detail = _TickError()
        msg = ctypes.create_string_buffer(512)
        if not self._lib.weir_stream_last_error(self._h, ctypes.byref(detail), msg, len(msg)):
            return RuntimeError(f"engine error while {what}")
        names = [n for n, _ in self._program.ir.inputs]
        row = None if detail.row < 0 else detail.row
        if detail.kind == _TIME_WENT_BACK:
            return clock.time_error(names[detail.input], row, detail.last, detail.got)
        if detail.kind == _TIME_IS_NAN:
            return clock.time_nan_error(names[detail.input], row)
        err = _tf_error(self._program.ir, detail, row)
        if err is not None:
            return err
        return ValueError(f"engine rejected the call while {what}: {msg.value.decode()}")

    @property
    def overflowed(self) -> int:
        return self._lib.weir_stream_overflowed(self._h)

    @property
    def ticks(self) -> int:
        return self._lib.weir_stream_ticks(self._h)

    def snapshot(self) -> bytes:
        """The stream's exact state (``Stream::snapshot``)."""
        return _snapshot(self._lib.weir_stream_snapshot, self._h)

    def update_all(self, values) -> list:
        buf = self._buf
        for i, v in enumerate(values):
            buf[i] = v
        if self._lib.weir_stream_update_into(self._h, buf, self._n, self._out, self._n_out) != 0:
            raise self._error("updating")
        return list(self._out)

    def feed(self, columns) -> np.ndarray:
        """Ticks through the row schedule; returns (n_outputs, T)."""
        cols, ptrs = _col_ptrs(columns)
        T = len(cols[0]) if cols else 0
        out = np.empty((self._n_out, T), dtype=np.float64)
        if self._lib.weir_stream_feed(self._h, ptrs, len(cols), T, out.ctypes.data_as(_dptr)) != 0:
            raise self._error("feeding ticks")
        return out


class RustPanelStream:
    """A live panel (design 0004): one cross-section per ``update``."""

    def __init__(self, program: RustProgram, handle=None):
        self._program = program  # keep the program alive
        self._lib = program._lib
        self._h = handle if handle is not None else self._lib.weir_panel_stream_new(program._h)
        self._n = len(program.ir.inputs)
        self._n_out = program.n_out

    def __del__(self):
        h = getattr(self, "_h", None)
        if h:
            self._lib.weir_panel_stream_free(h)
            self._h = None

    @property
    def overflowed(self) -> int:
        return self._lib.weir_panel_stream_overflowed(self._h)

    @property
    def lanes(self) -> int:
        return self._lib.weir_panel_stream_lanes(self._h)

    def snapshot(self) -> bytes:
        """The panel's exact state, every lane so far (``PanelStream::snapshot``)."""
        return _snapshot(self._lib.weir_panel_stream_snapshot, self._h)

    @property
    def ticks(self) -> int:
        """Cross-sections accepted (the C ABI has no getter: read from the snapshot's header)."""
        return _snap.header_of(self.snapshot())["ticks"]

    def reserve_lanes(self, lanes: int) -> None:
        """Room for ``lanes`` lanes in total, so adding them later doesn't grow the shared scratch space."""
        self._lib.weir_panel_stream_reserve_lanes(self._h, lanes)

    def update(self, values, presence) -> np.ndarray:
        """``values`` (N, inputs), ``presence`` (N,) -> outputs (N, n_outputs), NaN where absent.
        More lanes than before adds lanes with fresh state."""
        presence = np.ascontiguousarray(presence, dtype=np.uint8)
        N = len(presence)
        vals = np.ascontiguousarray(values, dtype=np.float64).reshape(N * self._n)
        out = np.empty((N, self._n_out), dtype=np.float64)
        rc = self._lib.weir_stream_update_panel(self._h, vals.ctypes.data_as(_dptr), vals.size,
                                                presence.ctypes.data_as(_bptr), N, out.ctypes.data_as(_dptr), out.size)
        if rc != 0:
            detail = _TickError()
            msg = ctypes.create_string_buffer(512)
            if self._lib.weir_panel_stream_last_error(self._h, ctypes.byref(detail), msg, len(msg)):
                err = _tf_error(self._program.ir, detail, None)
                raise ValueError(f"engine rejected the cross-section: {err if err is not None else msg.value.decode()}")
            raise RuntimeError("engine error while updating a panel")
        return out
