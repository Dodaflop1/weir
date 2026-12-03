"""ctypes binding to the Rust engine (``engine/``), built by ``scripts/build_engine.py``."""

from __future__ import annotations

import ctypes
import os
import sys

import numpy as np

from .ticks import warn_overflow

_HERE = os.path.dirname(os.path.abspath(__file__))
_NAMES = {"win32": "weir_engine.dll", "darwin": "libweir_engine.dylib"}
_LIB_PATH = os.environ.get("WEIR_ENGINE_LIB") or os.path.join(_HERE, "_lib", _NAMES.get(sys.platform, "libweir_engine.so"))

_lib = None
_load_error = None

_dptr = ctypes.POINTER(ctypes.c_double)


class _Overflow(ctypes.Structure):
    _fields_ = [("count", ctypes.c_uint64), ("first_row", ctypes.c_size_t)]


def _load():
    global _lib, _load_error
    if _lib is not None or _load_error is not None:
        return _lib
    if os.environ.get("WEIR_ENGINE") == "python":
        _load_error = "disabled by WEIR_ENGINE=python"
        return None
    try:
        lib = ctypes.CDLL(_LIB_PATH)
    except OSError as e:
        _load_error = str(e)
        return None
    lib.weir_compile.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.weir_compile.restype = ctypes.c_void_p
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
    lib.weir_stream_feed.argtypes = [ctypes.c_void_p, ctypes.POINTER(_dptr), ctypes.c_size_t, ctypes.c_size_t, _dptr]
    lib.weir_stream_feed.restype = ctypes.c_int
    lib.weir_program_outputs.argtypes = [ctypes.c_void_p]
    lib.weir_program_outputs.restype = ctypes.c_size_t
    lib.weir_stream_update_into.argtypes = [ctypes.c_void_p, _dptr, ctypes.c_size_t, _dptr, ctypes.c_size_t]
    lib.weir_stream_update_into.restype = ctypes.c_int
    _lib = lib
    return lib


def available() -> bool:
    return _load() is not None


def _col_ptrs(columns):
    cols = [np.ascontiguousarray(c, dtype=np.float64) for c in columns]
    arr = (_dptr * max(1, len(cols)))(*[c.ctypes.data_as(_dptr) for c in cols])
    return cols, arr


class RustProgram:
    def __init__(self, ir):
        lib = _load()
        if lib is None:
            raise RuntimeError(f"Rust engine unavailable: {_load_error}")
        self._lib = lib
        self.ir = ir
        self._ticked = getattr(ir, "ticked", False)
        err = ctypes.create_string_buffer(512)
        h = lib.weir_compile(ir.to_text().encode(), err, len(err))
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
            warn_overflow(overflow.count, overflow.first_row)
        return out

    def stream(self) -> "RustStream":
        return RustStream(self)


class RustStream:
    def __init__(self, program: RustProgram):
        self._program = program  # keep the program alive
        self._lib = program._lib
        self._h = self._lib.weir_stream_new(program._h)
        self._n = len(program.ir.inputs)
        self._buf = (ctypes.c_double * max(1, self._n))()
        self._update = self._lib.weir_stream_update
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
        return self._update(self._h, buf, self._n)

    @property
    def overflowed(self) -> int:
        return self._lib.weir_stream_overflowed(self._h) if self._program._ticked else 0

    def update_all(self, values) -> list:
        buf = self._buf
        for i, v in enumerate(values):
            buf[i] = v
        if self._lib.weir_stream_update_into(self._h, buf, self._n, self._out, self._n_out) != 0:
            raise RuntimeError("engine error while updating")
        return list(self._out)

    def feed(self, columns) -> np.ndarray:
        """Ticks through the row schedule; returns (n_outputs, T)."""
        cols, ptrs = _col_ptrs(columns)
        T = len(cols[0]) if cols else 0
        out = np.empty((self._n_out, T), dtype=np.float64)
        if self._lib.weir_stream_feed(self._h, ptrs, len(cols), T, out.ctypes.data_as(_dptr)) != 0:
            raise RuntimeError("engine error while feeding ticks")
        return out
