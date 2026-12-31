"""ctypes binding to the Rust engine's C ABI (``engine-capi/``, over the ``weir-signals``
crate in ``engine/``), built by ``scripts/build_engine.py``.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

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


class _AbsentFill(ctypes.Structure):
    _fields_ = [("row", ctypes.c_size_t), ("lane", ctypes.c_size_t), ("qty", ctypes.c_double),
                ("price", ctypes.c_double), ("cost", ctypes.c_double), ("reason", ctypes.c_double)]


class _SnapshotError(ctypes.Structure):
    """``WeirSnapshotError`` in ``engine-capi/include/weir.h``: why a snapshot was refused."""
    _fields_ = [("kind", ctypes.c_uint32), ("expected", ctypes.c_uint64), ("found", ctypes.c_uint64),
                ("offset", ctypes.c_size_t), ("needed", ctypes.c_size_t), ("got", ctypes.c_size_t)]


_TIME_WENT_BACK, _TIME_IS_NAN = 4, 5
_CALENDAR_RANGE, _TOO_CLOSE = 10, 11  # design 0018: a timeframe's calendar range and `bar=` spacing
# design 0023: event inputs (`WEIR_TICK_EVENT_*` in weir.h)
_EVENT_QUEUE_FULL, _EVENT_TIME_WENT_BACK, _EVENT_VALUES, _EVENT_TIME, _EVENT_INPUT = 12, 13, 14, 15, 16
_EVENT_REVISION, _EVENT_ROW, _GLOBAL_EVENT_ROWS, _LISTING, _EVENT_PERIOD = 17, 18, 19, 20, 22
_ACTIONS_FULL = 23  # design 0020 (`WEIR_TICK_ACTIONS_FULL`); `actions.validate` refuses an invalid action (24) first


def _read_memo(get) -> bytes:
    """A stream's splits memo (design 0020): its length, then its bytes."""
    n = get(None, 0)
    if not n:
        return b""
    buf = ctypes.create_string_buffer(n)
    get(buf, n)
    return buf.raw[:n]


class _AdjustState:
    """A Rust stream's adjust kernel as the live checks read it (design 0020; ``engine_py.AdjustState``'s fields):
    ``d`` and ``s`` from the last update, ``prev`` and ``exposed`` the checks' memory, written back into the engine
    so that snapshots keep it."""

    __slots__ = ("_get", "_set")

    def __init__(self, get, set_memo):
        self._get, self._set = get, set_memo

    def _state(self):
        buf = (ctypes.c_double * 9)()
        self._get(buf, 9)
        return list(buf)

    def rolled(self) -> tuple:
        """The product of the rolls and the sum of their gaps (``engine_py.AdjustState.rolled``, for W0217)."""
        st = self._state()
        return st[2], st[8]

    r = property(lambda self: self._state()[2])
    d = property(lambda self: self._state()[3])
    s = property(lambda self: self._state()[4])
    pending_count = property(lambda self: int(self._state()[7]))

    @property
    def prev(self):
        return self._state()[5]

    @prev.setter
    def prev(self, v):
        self._set(float(v), self._state()[6])

    @property
    def exposed(self):
        return self._state()[6]

    @exposed.setter
    def exposed(self, v):
        self._set(self._state()[5], float(v))


class _EventTable(ctypes.Structure):
    """``WeirEventTable`` in ``engine-capi/include/weir.h``: one event input's table for a backtest."""
    _fields_ = [("known_at", ctypes.POINTER(ctypes.c_double)), ("len", ctypes.c_size_t),
                ("fields", ctypes.POINTER(ctypes.POINTER(ctypes.c_double))), ("n_fields", ctypes.c_size_t),
                ("period", ctypes.POINTER(ctypes.c_double)), ("revision", ctypes.POINTER(ctypes.c_double)),
                ("lane", ctypes.POINTER(ctypes.c_size_t))]


class _TakenEvent(ctypes.Structure):
    """``WeirTakenEvent``: an event an update took, in the order applied."""
    _fields_ = [("e", ctypes.c_double), ("seq", ctypes.c_uint64), ("known_at", ctypes.c_double),
                ("late_for_open", ctypes.c_int)]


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
        from .clock import calendar_field
        for field, key, src in getattr(ir, "derived", ()):  # `session_close(..., calendar=)`, computed in Rust
            if src == detail.input:
                try:
                    calendar_field(field, key, np.array([detail.got]))
                except ValueError as e:
                    return e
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
    _declare_events(lib)
    for kind in ("stream", "panel_stream"):
        snap, restore = getattr(lib, f"weir_{kind}_snapshot"), getattr(lib, f"weir_{kind}_restore")
        snap.argtypes = [ctypes.c_void_p, _bptr, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        snap.restype = ctypes.c_int
        restore.argtypes = [ctypes.c_void_p, _bptr, ctypes.c_size_t, ctypes.POINTER(_SnapshotError)]
        restore.restype = ctypes.c_void_p


def _declare_events(lib) -> None:
    """Design 0023's entry points: event backtests, pushes, listings and the events an update took."""
    v, sz, d, i32 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_double, ctypes.c_int
    sp, u64p, ip = ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int)
    tp, ep = ctypes.POINTER(_EventTable), ctypes.POINTER(_TakenEvent)
    sigs = {
        "weir_batch_events": ([v, ctypes.POINTER(_dptr), sz, sz, tp, sz, _dptr, ctypes.c_char_p, sz,
                               ctypes.POINTER(_Overflow)], i32),
        "weir_panel_batch_long_events": ([v, ctypes.POINTER(_dptr), sz, sp, sp, sz, sz, sz, tp, sz, sp, sz, _dptr,
                                          ctypes.c_char_p, sz, ctypes.POINTER(_PanelOverflow)], i32),
        # design 0020: adjusted prices (the capacity, the adjust kernel's state and the live checks' memory)
        "weir_batch_events_actions": ([v, ctypes.POINTER(_dptr), sz, sz, tp, sz, sz, _dptr, ctypes.c_char_p, sz,
                                       ctypes.POINTER(_Overflow)], i32),
        "weir_panel_batch_long_events_actions": ([v, ctypes.POINTER(_dptr), sz, sp, sp, sz, sz, sz, tp, sz, sp, sz,
                                                  sz, _dptr, ctypes.c_char_p, sz, ctypes.POINTER(_PanelOverflow)],
                                                 i32),
        # LUC-172: with the fills of a portfolio with absent="last_close" in lanes without a cell on the row
        "weir_panel_batch_long_absent_fills": ([v, ctypes.POINTER(_dptr), sz, sp, sp, sz, sz, sz, tp, sz, sp, sz, sz,
                                                _dptr, ctypes.POINTER(_AbsentFill), sz, sp, ctypes.c_char_p, sz,
                                                ctypes.POINTER(_PanelOverflow)], i32),
        # design 0032: backtests in chunks
        "weir_batch_run_new": ([v], v),
        "weir_batch_run_free": ([v], None),
        "weir_batch_run_rows": ([v, ctypes.POINTER(_dptr), sz, sz, _dptr, ctypes.c_char_p, sz,
                                 ctypes.POINTER(_Overflow)], i32),
        "weir_panel_batch_run_new": ([v, sz], v),
        "weir_panel_batch_run_free": ([v], None),
        "weir_panel_batch_run_add_lanes": ([v, sz], i32),
        "weir_panel_batch_run_lanes": ([v], sz),
        "weir_panel_batch_run_rows": ([v, ctypes.POINTER(_dptr), sz, sp, sp, sz, sz, _dptr, ctypes.c_char_p, sz,
                                       ctypes.POINTER(_PanelOverflow)], i32),
        "weir_panel_batch_run_absent_fills": ([v, ctypes.POINTER(_AbsentFill), sz], sz),
        "weir_stream_reserve_actions": ([v, sz], i32),
        "weir_stream_adjust_state": ([v, _dptr, sz], i32),
        "weir_stream_set_adjust_memo": ([v, d, d], i32),
        "weir_panel_stream_reserve_actions": ([v, sz], i32),
        "weir_panel_stream_adjust_state": ([v, sz, _dptr, sz], i32),
        "weir_panel_stream_set_adjust_memo": ([v, sz, d, d], i32),
        # design 0020, phase 3: the splits memo snapshots keep
        "weir_stream_split_memo": ([v, ctypes.c_char_p, sz], sz),
        "weir_stream_set_split_memo": ([v, ctypes.c_char_p, sz], i32),
        "weir_panel_stream_split_memo": ([v, ctypes.c_char_p, sz], sz),
        "weir_panel_stream_set_split_memo": ([v, ctypes.c_char_p, sz], i32),
        "weir_stream_push_event_raw": ([v, sz, d, _dptr, sz, i32, u64p, ip], i32),
        "weir_stream_reserve_events": ([v, sz, sz], i32),
        "weir_stream_events_taken": ([v, sz, ep, sz, _dptr, sz], sz),
        "weir_stream_event_end": ([v], d),
        "weir_panel_stream_push_event_raw": ([v, sz, ctypes.c_int64, d, _dptr, sz, i32, u64p, ip], i32),
        "weir_panel_stream_push_listing": ([v, sz, sz, d, _dptr, sz, i32, i32, u64p, ip], i32),
        "weir_panel_stream_drop_listing": ([v, sz], i32),
        "weir_panel_stream_listings": ([v], sz),
        "weir_panel_stream_update_listings": ([v, _dptr, sz, _bptr, sz, sp, sp, sz, _dptr, sz], i32),
        "weir_panel_stream_reserve_events": ([v, sz, sz], i32),
        "weir_panel_stream_events_taken": ([v, sz, ctypes.c_int64, ep, sz, _dptr, sz], sz),
        "weir_panel_stream_event_end": ([v], d),
        # design 0038, phase 3: futures chains
        "weir_chain_run": ([v, _dptr, sp, ctypes.POINTER(_dptr), sz, _dptr, sp, _dptr, sz, _dptr, _dptr, _dptr, sp, sp,
                            ip, ctypes.POINTER(_TickError)], i32),
        "weir_stream_update_chain": ([v, d, sp, _dptr, sz, _dptr, sz, ip], i32),
        "weir_stream_open_interest": ([v, sz, d, d], i32),
        "weir_stream_retract_open_interest": ([v, sz], i32),
        "weir_stream_reserve_chain": ([v, sz, sz], i32),
        "weir_stream_chain_state": ([v, _dptr, _dptr, _dptr, _dptr], i32),
    }
    for name, (args, res) in sigs.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, res


def _tf():
    from . import engine_py
    return engine_py


def _event_tables(ir, events):
    """``WeirEventTable``s for a backtest's event tables (``(\"global\", table)`` or ``(\"lanes\", [table per lane])``,
    validated and sorted by the Python package): ``(array, keep)``, ``keep`` holding what the pointers point into.
    Revisions aren't passed: the tables were checked in their own order (an event log's is the order published),
    and outputs don't depend on them."""
    keep = []
    arr = (_EventTable * max(1, len(events)))()

    def ptr(a, kind=ctypes.c_double):
        a = np.ascontiguousarray(a, dtype=np.float64 if kind is ctypes.c_double else np.uintp)
        keep.append(a)
        return a.ctypes.data_as(ctypes.POINTER(kind))
    for k, (spec, (how, tables)) in enumerate(zip(ir.events, events)):
        decl = spec.decl
        nf = len(decl.fields)
        parts = [tables] if how == "global" else list(tables)
        known = np.concatenate([np.asarray(tb.known_at, dtype=np.float64) for tb in parts]) if parts else np.empty(0)
        cols = [np.concatenate([np.asarray(tb.columns[j], dtype=np.float64) for tb in parts]) if parts else np.empty(0)
                for j in range(nf + 2)]
        fields = (_dptr * max(1, nf))(*[ptr(c) for c in cols[:nf]])
        keep.append(fields)
        t = arr[k]
        t.known_at, t.len, t.fields, t.n_fields = ptr(known), len(known), fields, nf
        if decl.period:
            t.period = ptr(cols[nf + 1])
        if how == "lanes":
            t.lane = ptr(np.concatenate([np.full(len(tb), j, dtype=np.uintp) for j, tb in enumerate(parts)])
                         if parts else np.empty(0, dtype=np.uintp), ctypes.c_size_t)
    return arr, keep


def _event_row_error(ir, detail, row=None):
    """The Python engine's exception for a row an event input can't join (``WEIR_TICK_EVENT_ROW``): the same
    check, run by the Python engine on the same two timestamps."""
    decl = ir.events[detail.expected].decl
    try:
        _tf()._ends_after(decl, [detail.got], detail.last if detail.last == detail.last else -np.inf)
    except ValueError as e:
        return e
    return None


def _event_error(ir, detail, msg, panel=False):
    """The Python engine's exception for an event call the Rust engine rejected (design 0023), or None."""
    k = detail.kind
    name = ir.events[detail.input].decl.name if detail.input < len(ir.events) else str(detail.input)
    if k == _EVENT_TIME:
        return ValueError(f"`known_at` must be whole microseconds below 2^53, not {detail.got!r}")
    if k == _EVENT_TIME_WENT_BACK:
        return ValueError(f"`known_at` went back: {detail.got:.0f} us after {detail.last:.0f} us; within one input "
                          "and instrument, events are pushed in order of `known_at`")
    if k == _EVENT_REVISION:
        return ValueError(f"`revision` goes down within a period ({detail.got:g} after {detail.last:g})")
    if k == _EVENT_VALUES:
        return ValueError(f"an event needs {detail.expected} values (fields, period, revision, reported, pushed), "
                          f"got {detail.got_count}")
    if k == _EVENT_INPUT:
        if detail.input < len(ir.events) and ir.events[detail.input].decl.scope == "global":
            return ValueError(f"event input {detail.input} is global: push it without a lane")
        return ValueError(f"event input {detail.input} is per instrument: push it to one of the {detail.expected} "
                          f"lanes, not {(None if detail.lane < 0 else detail.lane)!r}")
    if k == _EVENT_ROW:
        return _event_row_error(ir, detail)
    if k == _GLOBAL_EVENT_ROWS:
        name = ir.events[detail.expected].decl.name
        why = {1: f"the global event input `{name}` is one state for every instrument, so the instruments of a "
                  "cross-section must end their rows at the same time (design 0023, D7)",
               2: f"the program reads `{name}.at_open`, one state for every instrument, so the instruments of a "
                  "cross-section must start their rows at the same time",
               3: f"the rows of the global event input `{name}` must end after the previous cross-section's: an event "
                  "pushed between two cross-sections ending together would be visible to the first in a backtest"}
        return ValueError(f"engine rejected the cross-section: {why.get(detail.got_count, msg)}")
    if k == _LISTING:
        if detail.lane >= 0:
            return ValueError(f"engine rejected the cross-section: listing {detail.expected} for lane {detail.lane}, "
                              "which isn't new, or a listing given to two lanes")
        return ValueError(f"no listing {detail.expected}: there are {detail.got_count}")
    if k == _EVENT_PERIOD:
        return ValueError(f"an event of `{name}` needs `period`, the end of the period it describes")
    if k == _EVENT_QUEUE_FULL:
        return ValueError(f"event input `{name}`'s queue is full: {msg}")
    if k == _ACTIONS_FULL:  # design 0020, §6.1: the Python engine's exception
        err = _tf().ActionsFull(detail.input, None if detail.lane < 0 else detail.lane,
                                None if detail.row < 0 else detail.row, detail.expected)
        return ValueError(f"engine rejected the cross-section: {err}") if panel else err
    return None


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
    return bytes(memoryview(buf)[:n.value])  # not `buf[:n]`, a list of one int per byte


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

    def batch(self, columns, events=None, actions=None) -> np.ndarray:
        """Column schedule; returns (n_outputs, T). ``events`` (design 0023): per event input,
        ``("global", EventTable)``, as ``PyProgram.batch``; ``actions`` the adjust kernel's capacity (design
        0020, 8 by default)."""
        _tf().tf_checks(self.ir, columns)  # a timeframe's checks, with the Python engine's messages
        cols, ptrs = _col_ptrs(columns)
        T = len(cols[0]) if cols else 0
        out = np.empty((self.n_out, T), dtype=np.float64)
        err = ctypes.create_string_buffer(512)
        if self.ir.events:
            if events is None:
                raise ValueError("this program has event inputs: pass their tables")
            for spec in self.ir.events:  # the rows' checks, with the Python engine's messages
                _tf()._lane_horizons(spec.decl, np.asarray(cols[spec.decl.t_input], dtype=np.float64))
            tables, keep = _event_tables(self.ir, events)
            overflow = _Overflow()
            cap = _tf().DEFAULT_ACTION_CAPACITY if actions is None else int(actions)
            rc = self._lib.weir_batch_events_actions(self._h, ptrs, len(cols), T, tables, len(events), cap,
                                                     out.ctypes.data_as(_dptr), err, len(err), ctypes.byref(overflow))
            del keep
            if rc != 0:
                raise RuntimeError(f"engine error: {err.value.decode()}")
            if self._ticked:
                warn_overflow(overflow.count, overflow.first_row, self._lots)
            return out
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

    def batch_panel_long(self, columns, t, lane, lanes: int, rows: int, cells=None, outputs=None,
                         events=None, actions=None, absent_fills=None) -> np.ndarray:
        """Column schedule over a panel given as its present cells (LUC-57), as
        ``PyProgram.batch_panel_long``: ``columns`` (R,) each, one per input,
        ``t`` / ``lane`` (R,) each cell's grid row and lane, timestamp-major
        (``t`` never decreases); ``lanes`` and ``rows`` the grid's shape.
        ``cells`` (R,), if given, labels each cell with its long row for the
        overflow warning. Returns (n_outputs, R), the bits ``batch_panel``
        gives those cells, in memory proportional to R. With ``outputs``
        (output indices, design 0017 phase 5), (len(outputs), R) through
        ``weir_panel_batch_long_outputs``: every output is computed, only
        those are stored, and each has the same bits. ``absent_fills``: a list
        that gets the portfolio's fills in absent lanes, as
        ``PyProgram.batch_panel_long`` gives them."""
        R = len(t)
        sel = _tf().output_selection(outputs, self.n_out)
        _tf().tf_long_checks(self.ir, columns, t, lane, lanes, cells)
        cols, ptrs = _col_ptrs(columns)
        row_ix, lane_ix = _usize(t), _usize(lane)
        sp = ctypes.POINTER(ctypes.c_size_t)
        out = np.empty((self.n_out if sel is None else len(sel), R), dtype=np.float64)
        err = ctypes.create_string_buffer(512)
        overflow = _PanelOverflow()
        if self.ir.events or absent_fills is not None:
            if self.ir.events and events is None:
                raise ValueError("this program has event inputs: pass their tables")
            events = events or []
            # the rows' checks, lane by lane, with the Python engine's messages (`PyProgram.batch_panel_long`)
            present = _tf().lane_cells(np.asarray(lane, dtype=np.intp), lanes)
            label = np.arange(R) if cells is None else np.asarray(cells)
            for spec in self.ir.events:
                tcol = np.asarray(cols[spec.decl.t_input], dtype=np.float64)
                for p in present:
                    _tf()._lane_horizons(spec.decl, tcol[p], [int(r) for r in label[p]])
            tables, keep = _event_tables(self.ir, events)
            selp = None if sel is None else _usize(sel)
            cap = _tf().DEFAULT_ACTION_CAPACITY if actions is None else int(actions)
            args = (self._h, ptrs, len(cols), row_ix.ctypes.data_as(sp), lane_ix.ctypes.data_as(sp), R, lanes, rows,
                    tables, len(events), None if selp is None else selp.ctypes.data_as(sp),
                    0 if selp is None else len(selp), cap, out.ctypes.data_as(_dptr))
            if absent_fills is None:
                rc = self._lib.weir_panel_batch_long_events_actions(*args, err, len(err), ctypes.byref(overflow))
            else:
                # a lane that leaves makes at most two (its waiting order's, then the one that closes it), so the
                # second pass is a guard; the pages of an empty array that nothing writes cost no memory
                room, n = 2 * R + 1, ctypes.c_size_t(0)
                while True:
                    made = np.empty(room, dtype=np.dtype(_AbsentFill))
                    rc = self._lib.weir_panel_batch_long_absent_fills(
                        *args, made.ctypes.data_as(ctypes.POINTER(_AbsentFill)), room, ctypes.byref(n), err, len(err),
                        ctypes.byref(overflow))
                    if rc != 0 or n.value <= room:
                        break
                    room = n.value
                absent_fills += made[:n.value].tolist() if rc == 0 else []
            del keep
        elif sel is None:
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

    def batch_run(self) -> "RustBatchRun":
        """``batch`` in several calls (design 0032, D3), as ``PyProgram.batch_run``."""
        return RustBatchRun(self)

    def panel_batch_run(self, lanes: int) -> "RustPanelBatchRun":
        """``batch_panel_long`` in several calls, as ``PyProgram.panel_batch_run``."""
        return RustPanelBatchRun(self, lanes)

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


class RustBatchRun:
    """``weir_signals::BatchRun``, as ``engine_py.PyBatchRun``: a backtest given its rows in chunks."""

    _free = "weir_batch_run_free"

    def __init__(self, program: RustProgram):
        self.program, self._lib = program, program._lib
        self.rows, self._count, self._first = 0, 0, None
        self._h = self._lib.weir_batch_run_new(program._h)
        if not self._h:
            raise RuntimeError("engine error: " + (self._lib.weir_last_error() or b"").decode())

    def __del__(self):
        if getattr(self, "_h", None):
            getattr(self._lib, self._free)(self._h)
            self._h = None

    def run(self, columns) -> np.ndarray:
        cols, ptrs = _col_ptrs(columns)
        T = len(cols[0]) if cols else 0
        out = np.empty((self.program.n_out, T), dtype=np.float64)
        err = ctypes.create_string_buffer(512)
        overflow = _Overflow()
        rc = self._lib.weir_batch_run_rows(self._h, ptrs, len(cols), T, out.ctypes.data_as(_dptr), err, len(err),
                                           ctypes.byref(overflow))
        if rc != 0:
            raise RuntimeError(f"engine error in the rows from {self.rows}: {err.value.decode()}")
        if overflow.count:
            self._first = self.rows + overflow.first_row if self._first is None else self._first
            self._count += overflow.count
        self.rows += T
        return out

    @property
    def overflows(self) -> tuple:
        return (self._count, self._first) if self.program._ticked else (0, None)


class RustPanelBatchRun:
    """``weir_signals::PanelBatchRun``, as ``engine_py.PyPanelBatchRun``: a panel backtest given its rows in
    chunks."""

    _free = "weir_panel_batch_run_free"
    __del__, overflows = RustBatchRun.__del__, RustBatchRun.overflows

    def __init__(self, program: RustProgram, lanes: int):
        self.program, self._lib = program, program._lib
        self.cells, self._count, self._first = 0, 0, None
        self._h = self._lib.weir_panel_batch_run_new(program._h, lanes)
        if not self._h:
            raise RuntimeError("engine error: " + (self._lib.weir_last_error() or b"").decode())

    @property
    def lanes(self) -> int:
        return self._lib.weir_panel_batch_run_lanes(self._h)

    def add_lanes(self, n: int) -> None:
        if self._lib.weir_panel_batch_run_add_lanes(self._h, n) != 0:
            raise RuntimeError("engine error: " + (self._lib.weir_last_error() or b"").decode())

    def run(self, columns, t, lane, rows: int, absent_fills=None) -> np.ndarray:
        R = len(t)
        cols, ptrs = _col_ptrs(columns)
        row_ix, lane_ix = _usize(t), _usize(lane)
        sp = ctypes.POINTER(ctypes.c_size_t)
        out = np.empty((self.program.n_out, R), dtype=np.float64)
        err = ctypes.create_string_buffer(512)
        overflow = _PanelOverflow()
        rc = self._lib.weir_panel_batch_run_rows(self._h, ptrs, len(cols), row_ix.ctypes.data_as(sp),
                                                 lane_ix.ctypes.data_as(sp), R, rows, out.ctypes.data_as(_dptr), err,
                                                 len(err), ctypes.byref(overflow))
        if rc != 0:
            raise RuntimeError(f"engine error in the cells from {self.cells}: {err.value.decode()}")
        if absent_fills is not None:
            n = self._lib.weir_panel_batch_run_absent_fills(self._h, None, 0)
            made = np.empty(n, dtype=np.dtype(_AbsentFill))
            self._lib.weir_panel_batch_run_absent_fills(self._h, made.ctypes.data_as(ctypes.POINTER(_AbsentFill)), n)
            absent_fills += made.tolist()
        if overflow.count:
            if self._first is None:
                at = np.flatnonzero((row_ix == overflow.first_row) & (lane_ix == overflow.first_lane))[0]
                self._first = self.cells + int(at)
            self._count += overflow.count
        self.cells += R
        return out


class _Events:
    """What a Rust stream of a program with event inputs reports to a live object (design 0023), as the Python
    engine's ``EventInputs``: the events taken by the updates since the last ``drain_events``, and the late ones.
    The Rust engine's queue holds 64 events until reserved: a push into a full one reserves twice as many and
    pushes again, so a live object never sees the limit (as the Python engine's unbounded queue)."""

    def __init__(self, ir):
        self.ir = ir
        self.widths = [len(spec.decl.fields) + 4 for spec in ir.events]
        self.capacity = [64] * len(ir.events)
        self.taken: list = []
        self.late: list = []
        self._evs = (_TakenEvent * 64)()
        self._vals = (ctypes.c_double * (64 * max(self.widths, default=1)))()

    def push(self, k, lane, known_at, values, call, reserve) -> tuple:
        """Push through ``call(values array, n, seq, late)``; returns ``(seq, late)``."""
        vals = (ctypes.c_double * max(1, len(values)))(*[float(v) for v in values])
        seq, late = ctypes.c_uint64(), ctypes.c_int()
        while True:
            rc = call(vals, len(values), ctypes.byref(seq), ctypes.byref(late))
            if rc == 0:
                break
            detail = self.error()
            if detail is None or detail.kind != _EVENT_QUEUE_FULL:
                return None
            self.capacity[k] *= 2
            if reserve(k, self.capacity[k]) != 0:  # no such input: never, after a push to it was checked
                return None
        if late.value:
            self.late.append((k, lane, int(seq.value), float(known_at), float("nan")))
        return int(seq.value), bool(late.value)

    def collect(self, k, lane, count) -> None:
        """Read the events input ``k`` (on ``lane``) took: ``count(evs, cap, vals, vals_cap)`` copies them."""
        n = count(None, 0, None, 0)
        if not n:
            return
        w = self.widths[k]
        if n > len(self._evs) or n * w > len(self._vals):
            self._evs = (_TakenEvent * n)()
            self._vals = (ctypes.c_double * (n * max(self.widths)))()
        count(self._evs, n, self._vals, n * w)
        vals = list(self._vals[:n * w])
        for i in range(n):
            ev = self._evs[i]
            e, seq, known = float(ev.e), int(ev.seq), float(ev.known_at)
            self.taken.append((k, lane, [e, seq, known, vals[i * w:(i + 1) * w]]))
            if ev.late_for_open:
                self.late.append((k, lane, seq, known, e))

    def drain(self) -> tuple:
        out = (self.taken, self.late)
        self.taken, self.late = [], []
        return out


_CHAIN, _CHAIN_INPUT = 26, 27  # design 0038: the chain stage refused a row; an input a chain doesn't give
ROLL_FIELDS = 11  # `WEIR_ROLL_FIELDS`: from, to, factor, decided row, decided, known_at, forced, reason, carried,
#                   filled row, filled
ROLL_REASONS = ("rule", "backstop", "backstop, no factor")


def _chain_error(detail, msg: str) -> Exception:
    """Design 0038: a chain stage's refusal as Python's stage raises it (a ValueError), or a KeyError for a contract
    not in the table."""
    if detail.got_count == 1:
        return KeyError(msg)
    return ValueError(msg)


def run_chain(program: "RustProgram", nc: int, t, k, ohlcv, oi=None) -> dict:
    """Design 0038, phase 3: the Rust engine's chain stage over long contract bars (``Program::run_chain``):
    ``{"columns": 13 x rows array, "rolls": [...], "pending": roll or None, "counts": 6 values}``."""
    lib = program._lib
    t = np.ascontiguousarray(t, dtype=np.float64)
    k = np.ascontiguousarray(k, dtype=np.uintp)
    n = len(t)
    cols = [np.ascontiguousarray(c, dtype=np.float64) for c in ohlcv]
    ptrs = (_dptr * 5)(*[c.ctypes.data_as(_dptr) for c in cols])
    if oi is None:
        ok, kk, ov = np.zeros(0), np.zeros(0, dtype=np.uintp), np.zeros(0)
    else:
        ok, kk, ov = (np.ascontiguousarray(oi[0], dtype=np.float64), np.ascontiguousarray(oi[1], dtype=np.uintp),
                      np.ascontiguousarray(oi[2], dtype=np.float64))
    out = np.empty(13 * max(n, 1))
    rolls = np.empty(ROLL_FIELDS * (nc + 1))
    counts = np.empty(6)
    rows, n_rolls, pending = ctypes.c_size_t(), ctypes.c_size_t(), ctypes.c_int()
    detail = _TickError()
    sp = ctypes.POINTER(ctypes.c_size_t)
    rc = lib.weir_chain_run(program._h, t.ctypes.data_as(_dptr), k.ctypes.data_as(sp), ptrs, n,
                            ok.ctypes.data_as(_dptr), kk.ctypes.data_as(sp), ov.ctypes.data_as(_dptr), len(ok),
                            out.ctypes.data_as(_dptr), rolls.ctypes.data_as(_dptr), counts.ctypes.data_as(_dptr),
                            ctypes.byref(rows), ctypes.byref(n_rolls), ctypes.byref(pending), ctypes.byref(detail))
    if rc != 0:
        msg = (lib.weir_last_error() or b"").decode()
        if rc == 1 and detail.kind == _CHAIN:
            raise _chain_error(detail, msg)
        raise RuntimeError(f"the Rust engine's chain stage failed: {msg}")
    r = rows.value
    m = n_rolls.value + pending.value
    return {"columns": out[:13 * r].reshape(13, r), "rolls": rolls[:ROLL_FIELDS * m].reshape(m, ROLL_FIELDS),
            "n_filled": n_rolls.value, "counts": counts}


class RustStream:
    def __init__(self, program: RustProgram, handle=None):
        self._program = program  # keep the program alive
        self._lib = program._lib
        self._h = handle if handle is not None else self._lib.weir_stream_new(program._h)
        self._n = len(program.ir.inputs)
        self._buf = (ctypes.c_double * max(1, self._n))()
        self._n_out = program.n_out
        self._out = (ctypes.c_double * self._n_out)()
        self._one = ctypes.c_double()
        # Audit 0.8, S5: the tick calls take ctypes objects built once (``_bind``), through function pointers of
        # their own without ``argtypes``, so a call converts nothing. Same exports, same status codes.
        self._update = self._lib["weir_stream_update_checked"]
        self._update.argtypes, self._update.restype = None, ctypes.c_int
        self._update_into = self._lib["weir_stream_update_into"]
        self._update_into.argtypes, self._update_into.restype = None, ctypes.c_int
        self._bind()
        self.events = _Events(program.ir) if getattr(program.ir, "events", None) else None
        if self.events is not None:
            self.events.error = self._detail

    def _bind(self) -> None:
        """The tick calls' arguments for the current handle; called again whenever ``_h`` is replaced."""
        h, n = ctypes.c_void_p(self._h), ctypes.c_size_t(self._n)
        self._update_args = (h, self._buf, n, ctypes.byref(self._one))
        self._update_into_args = (h, self._buf, n, self._out, ctypes.c_size_t(self._n_out))

    def _fill(self, values) -> None:
        """The input buffer from one tick's values: by slice, or one by one (as before) for anything a slice
        assignment refuses, such as a different length or a generator, so its errors are unchanged."""
        try:
            self._buf[:self._n] = values
        except (TypeError, ValueError):
            buf = self._buf
            for i, v in enumerate(values):
                buf[i] = v

    # --- event inputs (design 0023) ---------------------------------------------------
    def _detail(self):
        detail = _TickError()
        if not self._lib.weir_stream_last_error(self._h, ctypes.byref(detail), None, 0):
            return None
        return detail

    def push_event(self, k, known_at, values, revisions=True) -> tuple:
        """Queue an event of input ``k`` (``PyStream.push_event``): ``values`` its fields, then ``period``,
        ``revision``, the time the vendor gave and the live clock when pushed. Returns ``(seq, late)``; a
        rejected push changes nothing."""
        lib, h = self._lib, self._h
        out = self.events.push(
            k, None, known_at, values,
            lambda vals, n, seq, late: lib.weir_stream_push_event_raw(h, k, float(known_at), vals, n,
                                                                      1 if revisions else 0, seq, late),
            lambda k, n: lib.weir_stream_reserve_events(h, k, n))
        if out is None:
            raise self._error("pushing an event")
        return out

    def drain_events(self) -> tuple:
        """``(taken, late)`` since the last call, as ``PyStream.drain_events``."""
        return self.events.drain()

    @property
    def event_end(self) -> float:
        return self._lib.weir_stream_event_end(self._h)

    @property
    def split_memo(self) -> bytes:
        """Design 0020, phase 3: the splits memo snapshots keep (``PyStream.split_memo``)."""
        return _read_memo(lambda buf, n: self._lib.weir_stream_split_memo(self._h, buf, n))

    @split_memo.setter
    def split_memo(self, memo: bytes) -> None:
        self._lib.weir_stream_set_split_memo(self._h, memo, len(memo))

    def adjust_state(self):
        """Design 0020: the adjust kernel after the last update (``PyStream.adjust_state``), or None."""
        if not self._lib.weir_stream_adjust_state(self._h, None, 0):
            return None
        return _AdjustState(lambda buf, n: self._lib.weir_stream_adjust_state(self._h, buf, n),
                            lambda prev, exposed: self._lib.weir_stream_set_adjust_memo(self._h, prev, exposed))

    def reserve_actions(self, n) -> None:
        """Design 0020, §6.1: room for ``n`` pending actions (``Stream::reserve_actions``; at least 1)."""
        if self._lib.weir_stream_reserve_actions(self._h, int(n)) != 0:
            raise ValueError(f"`reserve_actions` takes a whole number of actions, at least 1, not {n!r}")

    def _taken(self) -> None:
        if self.events is None:
            return
        lib, h = self._lib, self._h
        for k in range(len(self.events.widths)):
            self.events.collect(k, None, lambda evs, cap, vals, vcap: lib.weir_stream_events_taken(
                h, k, evs, cap, vals, vcap))

    def __del__(self):
        h = getattr(self, "_h", None)
        if h:
            self._lib.weir_stream_free(h)
            self._h = None

    # --- design 0038, phase 3: futures chains ----------------------------------------
    def update_chain(self, t, bars) -> tuple:
        """One live row of contract bars (``Stream::update_chain``): ``bars`` is ``[(contract index, (open, high,
        low, close, volume)), ...]``. Returns ``(ran, outputs)``; a refused row changes nothing."""
        n = len(bars)
        ks = (ctypes.c_size_t * max(1, n))(*[int(k) for k, _ in bars])
        vals = (ctypes.c_double * max(1, 5 * n))(*[float(x) for _, b in bars for x in b])
        ran = ctypes.c_int()
        if self._lib.weir_stream_update_chain(self._h, float(t), ks, vals, n, self._out, self._n_out,
                                              ctypes.byref(ran)) != 0:
            raise self._error("updating the chain")
        self._taken()
        return bool(ran.value), list(self._out)

    def open_interest(self, k, known_at, value) -> None:
        if self._lib.weir_stream_open_interest(self._h, int(k), float(known_at), float(value)) != 0:
            raise self._error("pushing open interest")

    def retract_open_interest(self, n) -> None:
        if self._lib.weir_stream_retract_open_interest(self._h, int(n)) != 0:
            raise self._error("taking back open interest")

    def reserve_chain(self, bars, open_interest) -> None:
        if self._lib.weir_stream_reserve_chain(self._h, int(bars), int(open_interest)) != 0:
            raise self._error("reserving the chain")

    def chain_state(self) -> dict:
        """The chain after the last row: ``row`` (the stage's 13 columns), ``pending`` and ``last`` rolls
        (``ROLL_FIELDS`` values, or None), ``filled_now``, ``counts`` (forced, deferred, carried), ``held``,
        ``last_row`` (the last row accepted), ``position`` (a strategy's, after the last row that reached the
        program), ``queued`` (open-interest values waiting) and ``capacity`` (the room for them)."""
        row, pend, last, counts = (ctypes.c_double * 13)(), (ctypes.c_double * ROLL_FIELDS)(), \
            (ctypes.c_double * ROLL_FIELDS)(), (ctypes.c_double * 8)()
        mask = self._lib.weir_stream_chain_state(self._h, row, pend, last, counts)
        if mask < 0:
            raise ValueError("the stream's program doesn't trade a futures chain")
        return {"row": list(row), "pending": list(pend) if mask & 1 else None, "last": list(last) if mask & 2 else None,
                "filled_now": bool(mask & 4), "counts": list(counts[:3]), "held": counts[3],
                "last_row": counts[4], "position": counts[5], "queued": int(counts[6]), "capacity": int(counts[7])}

    def update(self, values) -> float:
        self._fill(values)
        # a status code, so a NaN output needs no second call to tell it from a rejected tick
        if self._update(*self._update_args):
            raise self._error("updating")
        self._taken()
        return self._one.value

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
        if detail.kind == _CHAIN:
            return _chain_error(detail, msg.value.decode())
        if detail.kind == _CHAIN_INPUT:
            return ValueError(msg.value.decode())
        err = _tf_error(self._program.ir, detail, row)
        if err is not None:
            return err
        if detail.kind >= _EVENT_QUEUE_FULL and getattr(self._program.ir, "events", None):
            err = _event_error(self._program.ir, detail, msg.value.decode())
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
        self._fill(values)
        if self._update_into(*self._update_into_args):
            raise self._error("updating")
        self._taken()
        return self._out[:]  # a list, as list() gives, for a third of the cost

    def feed(self, columns, events=None) -> np.ndarray:
        """Ticks through the row schedule; returns (n_outputs, T). ``events`` (design 0023): per event input,
        ``(how, EventTable)``; each event is pushed just before the first row whose end reaches it, the rest
        after the last row (``PyStream.feed``). A rejected history changes nothing."""
        if self.events is not None:
            return self._feed_events(columns, events)
        cols, ptrs = _col_ptrs(columns)
        T = len(cols[0]) if cols else 0
        out = np.empty((self._n_out, T), dtype=np.float64)
        if self._lib.weir_stream_feed(self._h, ptrs, len(cols), T, out.ctypes.data_as(_dptr)) != 0:
            raise self._error("feeding ticks")
        return out


    def _feed_events(self, columns, events) -> np.ndarray:
        if events is None:
            raise ValueError("this program has event inputs: pass their tables")
        ir = self._program.ir
        cols = [np.ascontiguousarray(c, dtype=np.float64) for c in columns]
        T = len(cols[0]) if cols else 0
        # each input's row ends (its rows' own checks first; the engine checks the first row against the last)
        ends = [_tf()._lane_horizons(spec.decl, cols[spec.decl.t_input]) for spec in ir.events]
        saved = self.snapshot()  # a rejected history changes nothing: restore on any error
        out = np.empty((self._n_out, T))
        pos = [0] * len(ends)
        adjust = self.adjust_state()
        self.adjust_fed = np.empty((T, 4)) if adjust is not None else None  # design 0020: each row's (D, step, R, G)
        try:
            for t in range(T):
                for k, h in enumerate(ends):
                    pos[k] = self._push_table(k, events[k][1], pos[k], h[t])
                out[:, t] = self.update_all([c[t] for c in cols])
                if adjust is not None:
                    st = adjust._state()
                    self.adjust_fed[t] = (st[3], st[4], st[2], st[8])
            for k in range(len(ends)):
                self._push_table(k, events[k][1], pos[k], np.inf)
        except BaseException:
            fresh = _restore(self._lib, self._lib.weir_stream_restore, self._program._h, saved)
            self._lib.weir_stream_free(self._h)
            self._h = fresh
            self._bind()
            self.events.taken, self.events.late = [], []
            raise
        return out

    def _push_table(self, k, table, pos, bound) -> int:
        while pos < len(table) and table.e[pos] <= bound:
            self.push_event(k, table.known_at[pos], table.values(pos), revisions=False)
            pos += 1
        return pos


class RustPanelStream:
    """A live panel (design 0004): one cross-section per ``update``."""

    def __init__(self, program: RustProgram, handle=None):
        self._program = program  # keep the program alive
        self._lib = program._lib
        self._h = handle if handle is not None else self._lib.weir_panel_stream_new(program._h)
        self._n = len(program.ir.inputs)
        self._n_out = program.n_out
        ir = program.ir
        self.events = _Events(ir) if getattr(ir, "events", None) else None
        if self.events is not None:
            self.events.error = self._detail
            self._global = [spec.decl.scope == "global" for spec in ir.events]

    # --- event inputs (design 0023) ---------------------------------------------------
    def _detail(self):
        detail = _TickError()
        if not self._lib.weir_panel_stream_last_error(self._h, ctypes.byref(detail), None, 0):
            return None
        return detail

    def _raise(self, what):
        detail = _TickError()
        msg = ctypes.create_string_buffer(512)
        if not self._lib.weir_panel_stream_last_error(self._h, ctypes.byref(detail), msg, len(msg)):
            raise RuntimeError(f"engine error while {what}")
        err = _event_error(self._program.ir, detail, msg.value.decode(), panel=True)
        raise err if err is not None else ValueError(f"engine rejected the call while {what}: {msg.value.decode()}")

    def push_event(self, k, lane, known_at, values, revisions=True) -> tuple:
        """Queue an event of input ``k`` for ``lane`` (None for a global input), as ``PyPanelStream.push_event``."""
        lib, h = self._lib, self._h
        if self._global[k] and lane is not None:
            raise ValueError(f"event input {k} is global: push it without a lane")
        if not self._global[k] and (lane is None or not 0 <= lane < self.lanes):
            raise ValueError(f"event input {k} is per instrument: push it to one of the {self.lanes} lanes, not "
                             f"{lane!r}")
        c_lane = -1 if lane is None else int(lane)
        out = self.events.push(
            k, lane, known_at, values,
            lambda vals, n, seq, late: lib.weir_panel_stream_push_event_raw(h, k, c_lane, float(known_at), vals, n,
                                                                            1 if revisions else 0, seq, late),
            lambda k, n: lib.weir_panel_stream_reserve_events(h, k, n))
        if out is None:
            self._raise("pushing an event")
        return out

    def push_listing(self, j, k, known_at, values, revisions=True) -> tuple:
        """Queue an event for an instrument with no lane yet (listing ``j``), as ``PyPanelStream.push_listing``."""
        lib, h = self._lib, self._h
        if self._global[k]:
            raise ValueError(f"event input {k} is global: push it without a listing")
        n = lib.weir_panel_stream_listings(h)
        if not 0 <= j <= n:
            raise ValueError(f"no listing {j}: there are {n}")
        out = self.events.push(
            k, None, known_at, values,
            lambda vals, n, seq, late: lib.weir_panel_stream_push_listing(h, j, k, float(known_at), vals, n, 1,
                                                                          1 if revisions else 0, seq, late),
            lambda k, n: lib.weir_panel_stream_reserve_events(h, k, n))
        if out is None:
            self._raise("pushing an event")
        return out

    def drop_listing(self, j) -> None:
        if self._lib.weir_panel_stream_drop_listing(self._h, j) != 0:
            self._raise("dropping a listing")

    @property
    def listings(self) -> list:
        """One entry per listing (only its length is read)."""
        return [None] * self._lib.weir_panel_stream_listings(self._h)

    def drain_events(self) -> tuple:
        return self.events.drain()

    @property
    def event_end(self) -> float:
        return self._lib.weir_panel_stream_event_end(self._h)

    @property
    def split_memo(self) -> bytes:
        """Design 0020, phase 3: the splits memo snapshots keep (``PyPanelStream.split_memo``)."""
        return _read_memo(lambda buf, n: self._lib.weir_panel_stream_split_memo(self._h, buf, n))

    @split_memo.setter
    def split_memo(self, memo: bytes) -> None:
        self._lib.weir_panel_stream_set_split_memo(self._h, memo, len(memo))

    def adjust_state(self, lane):
        """Design 0020: lane ``lane``'s adjust kernel after the last update (``PyPanelStream.adjust_state``)."""
        lib, h = self._lib, self._h
        if not lib.weir_panel_stream_adjust_state(h, lane, None, 0):
            return None
        return _AdjustState(lambda buf, n: lib.weir_panel_stream_adjust_state(h, lane, buf, n),
                            lambda prev, exposed: lib.weir_panel_stream_set_adjust_memo(h, lane, prev, exposed))

    def reserve_actions(self, n) -> None:
        """Design 0020, §6.1: room for ``n`` pending actions in every lane (``PanelStream::reserve_actions``)."""
        if self._lib.weir_panel_stream_reserve_actions(self._h, int(n)) != 0:
            raise ValueError(f"`reserve_actions` takes a whole number of actions, at least 1, not {n!r}")

    def _taken(self, presence) -> None:
        lib, h = self._lib, self._h
        n_ev = len(self.events.widths)
        for k in range(n_ev):  # the global inputs first, then each present lane's (`PyPanelStream._advance`)
            if self._global[k]:
                self.events.collect(k, None, lambda evs, cap, vals, vcap: lib.weir_panel_stream_events_taken(
                    h, k, -1, evs, cap, vals, vcap))
        for j in np.flatnonzero(presence):
            j = int(j)
            for k in range(n_ev):
                if not self._global[k]:
                    self.events.collect(k, j, lambda evs, cap, vals, vcap: lib.weir_panel_stream_events_taken(
                        h, k, j, evs, cap, vals, vcap))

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

    def update(self, values, presence, listings=None) -> np.ndarray:
        """``values`` (N, inputs), ``presence`` (N,) -> outputs (N, n_outputs), NaN where absent.
        More lanes than before adds lanes with fresh state. ``listings`` (design 0023): ``{new lane: listing}``,
        as ``PyPanelStream.update``."""
        presence = np.ascontiguousarray(presence, dtype=np.uint8)
        N = len(presence)
        vals = np.ascontiguousarray(values, dtype=np.float64).reshape(N * self._n)
        out = np.empty((N, self._n_out), dtype=np.float64)
        if self.events is not None:
            pairs = sorted((listings or {}).items())
            if len({j for _, j in pairs}) < len(pairs):
                raise ValueError("engine rejected the cross-section: a listing given to two lanes")
            lanes_ = np.array([lane for lane, _ in pairs], dtype=np.uintp)
            ids = np.array([j for _, j in pairs], dtype=np.uintp)
            sp = ctypes.POINTER(ctypes.c_size_t)
            rc = self._lib.weir_panel_stream_update_listings(
                self._h, vals.ctypes.data_as(_dptr), vals.size, presence.ctypes.data_as(_bptr), N,
                lanes_.ctypes.data_as(sp), ids.ctypes.data_as(sp), len(pairs), out.ctypes.data_as(_dptr), out.size)
        else:
            rc = self._lib.weir_stream_update_panel(self._h, vals.ctypes.data_as(_dptr), vals.size,
                                                    presence.ctypes.data_as(_bptr), N, out.ctypes.data_as(_dptr),
                                                    out.size)
        if rc != 0:
            detail = _TickError()
            msg = ctypes.create_string_buffer(512)
            if self._lib.weir_panel_stream_last_error(self._h, ctypes.byref(detail), msg, len(msg)):
                if detail.kind >= _EVENT_QUEUE_FULL and self.events is not None:
                    err = _event_error(self._program.ir, detail, msg.value.decode(), panel=True)
                    if err is not None:
                        raise err
                err = _tf_error(self._program.ir, detail, None)
                raise ValueError(f"engine rejected the cross-section: {err if err is not None else msg.value.decode()}")
            raise RuntimeError("engine error while updating a panel")
        if self.events is not None:
            self._taken(presence)
        return out
