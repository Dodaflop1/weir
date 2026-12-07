//! The C ABI of Weir's engine, loaded from Python via ctypes.
//!
//! A thin layer over `weir_signals`' public API, and nothing else: anything
//! this layer can do, a Rust user can do too. Every entry point catches
//! panics, which the API promises never to raise, as a last line of defence.
//!
//! Status codes: 0 is success; 1 is a rejected call, whose details
//! `weir_stream_last_error` gives when it was a [`TickError`]; 2 is a panic.
//! Snapshots (`weir_stream_snapshot`, `weir_stream_restore` and the panel
//! equivalents) report a [`SnapshotError`] as a `WeirSnapshotError`.
//! Every failure also records a message for `weir_last_error`, per thread.
//!
//! `include/weir.h` declares every function here, one to one, for C callers;
//! `tests/c/smoke.c` compiles against it in CI.

use std::cell::RefCell;
use std::ffi::{c_char, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};

use weir_signals::{PanelStream, Program, SnapshotError, Stream, TickError};

/// The last failure on this thread, for `weir_last_error`. A rejected tick is
/// kept as the `TickError` itself (numbers only), so rejecting a tick doesn't
/// allocate; its message is built when `weir_last_error` asks for it.
enum Last {
    None,
    Static(&'static str),
    Message(String),
    Tick(TickError),
    Snapshot(SnapshotError),
}

thread_local! {
    static LAST: RefCell<Last> = const { RefCell::new(Last::None) };
    /// The text `weir_last_error` last returned, NUL-terminated.
    static LAST_TEXT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn set_last(last: Last) {
    let _ = LAST.try_with(|l| {
        if let Ok(mut l) = l.try_borrow_mut() {
            *l = last;
        }
    });
}

/// A stream handle: the stream, plus the error its last call was rejected with.
pub struct CStream {
    stream: Stream,
    error: Option<TickError>,
}

/// Fixed-point overflows of one run, as `weir_batch_with_overflow` reports them.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct WeirOverflow {
    pub count: u64,
    /// Zero-based; meaningful when `count` is nonzero.
    pub first_row: usize,
}

/// The details of a rejected tick (see `weir_signals::TickError`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct WeirTickError {
    /// 1: input count, 2: output count, 3: column length, 4: a timestamp went
    /// backwards, 5: a timestamp is NaN, 6: a panel's presence mask has the
    /// wrong length, 7: a panel stream call gave fewer lanes than it has, 8:
    /// a lane's timestamp went backwards, 9: a lane's timestamp is NaN.
    pub kind: u32,
    /// The input concerned (kinds 3 to 5, 8 to 11).
    pub input: usize,
    /// The row of history, or -1 for a single tick (kinds 4, 5, 8 to 11).
    pub row: i64,
    /// The expected count and the count given (kinds 1 to 3).
    pub expected: usize,
    pub got_count: usize,
    /// The previous timestamp and the rejected one (kinds 4, 8 and 11; kind 10: the rejected one).
    pub last: f64,
    pub got: f64,
    /// The lane concerned (kinds 8 and 9; 10 and 11 in a panel), or -1.
    pub lane: i64,
}

impl WeirTickError {
    fn from(e: &TickError) -> Self {
        let row = |r: &Option<usize>| r.map_or(-1, |r| r as i64);
        let mut d = WeirTickError { row: -1, lane: -1, ..Default::default() };
        match e {
            TickError::InputCount { expected, got } => (d.kind, d.expected, d.got_count) = (1, *expected, *got),
            TickError::OutputCount { expected, got } => (d.kind, d.expected, d.got_count) = (2, *expected, *got),
            TickError::ColumnLength { input, expected, got } => {
                (d.kind, d.input, d.expected, d.got_count) = (3, *input, *expected, *got)
            }
            TickError::TimeWentBack { input, row: r, last, got } => {
                (d.kind, d.input, d.row, d.last, d.got) = (4, *input, row(r), *last, *got)
            }
            TickError::TimeIsNan { input, row: r } => (d.kind, d.input, d.row) = (5, *input, row(r)),
            TickError::PresenceLength { expected, got } => (d.kind, d.expected, d.got_count) = (6, *expected, *got),
            TickError::LaneCount { lanes, got } => (d.kind, d.expected, d.got_count) = (7, *lanes, *got),
            TickError::LaneTimeWentBack { input, lane, row: r, last, got } => {
                (d.kind, d.input, d.lane, d.row, d.last, d.got) = (8, *input, *lane as i64, row(r), *last, *got)
            }
            TickError::LaneTimeIsNan { input, lane, row: r } => {
                (d.kind, d.input, d.lane, d.row) = (9, *input, *lane as i64, row(r))
            }
            TickError::CalendarRange { input, lane, row: r, got, .. } => {
                (d.kind, d.input, d.lane, d.row, d.got) = (10, *input, lane.map_or(-1, |l| l as i64), row(r), *got)
            }
            TickError::TooClose { input, lane, row: r, last, got, .. } => {
                (d.kind, d.input, d.lane, d.row, d.last, d.got) =
                    (11, *input, lane.map_or(-1, |l| l as i64), row(r), *last, *got)
            }
            _ => d.kind = u32::MAX,
        }
        d
    }
}

fn write_err(buf: *mut c_char, len: usize, msg: &str) {
    if buf.is_null() || len == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(len - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf as *mut u8, n);
        *buf.add(n) = 0;
    }
}

/// `n` values at `p`, or an empty slice when `n` is 0 (where `p` may be null).
///
/// # Safety
/// For `n > 0`, `p` must be non-null and valid for `n` reads.
unsafe fn slice<'a, T>(p: *const T, n: usize) -> &'a [T] {
    if n == 0 { &[] } else { unsafe { std::slice::from_raw_parts(p, n) } }
}

/// # Safety
/// For `n > 0`, `p` must be non-null and valid for `n` writes.
unsafe fn slice_mut<'a, T>(p: *mut T, n: usize) -> &'a mut [T] {
    if n == 0 { &mut [] } else { unsafe { std::slice::from_raw_parts_mut(p, n) } }
}

/// `n_cols` columns of `len` values each, or `None` if a pointer is null.
///
/// # Safety
/// `cols` must be null or valid for `n_cols` reads, each column null or valid for `len` reads.
unsafe fn columns<'a>(cols: *const *const f64, n_cols: usize, len: usize) -> Option<Vec<&'a [f64]>> {
    if cols.is_null() && n_cols > 0 {
        return None;
    }
    let ptrs = unsafe { slice(cols, n_cols) };
    ptrs.iter().map(|&c| if c.is_null() && len > 0 { None } else { Some(unsafe { slice(c, len) }) }).collect()
}

/// Compile IR text. Returns a program handle, or null with a message in `err`.
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given.
#[no_mangle]
pub unsafe extern "C" fn weir_compile(ir: *const c_char, err: *mut c_char, err_len: usize) -> *mut Program {
    unsafe { weir_compile_with_time_inputs(ir, std::ptr::null(), 0, err, err_len) }
}

/// Compile IR text, marking `n_time` inputs listed in `time` as timestamps,
/// which a stream then refuses to see go backwards. Returns a program
/// handle, or null with a message in `err`.
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given.
#[no_mangle]
pub unsafe extern "C" fn weir_compile_with_time_inputs(
    ir: *const c_char,
    time: *const usize,
    n_time: usize,
    err: *mut c_char,
    err_len: usize,
) -> *mut Program {
    let r = catch_unwind(|| {
        if ir.is_null() || (time.is_null() && n_time > 0) {
            return Err("null pointer".to_string());
        }
        let text = unsafe { CStr::from_ptr(ir) }.to_str().map_err(|e| e.to_string())?;
        let program = Program::from_ir(text).map_err(|e| e.to_string())?;
        if n_time == 0 {
            return Ok(program);
        }
        program.with_time_inputs(unsafe { slice(time, n_time) }).map_err(|e| e.to_string())
    });
    match r {
        Ok(Ok(p)) => Box::into_raw(Box::new(p)),
        Ok(Err(e)) => {
            write_err(err, err_len, &e);
            set_last(Last::Message(e));
            std::ptr::null_mut()
        }
        Err(_) => {
            write_err(err, err_len, "panic while compiling IR");
            set_last(Last::Static("panic while compiling IR"));
            std::ptr::null_mut()
        }
    }
}

/// Load a program from IR text (`signal.save()`'s file contents, or
/// `signal.ir.to_text()`). Returns a program handle, or null: then
/// `weir_last_error` says why.
///
/// # Safety
/// `ir` must be null or a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn weir_program_from_ir(ir: *const c_char) -> *mut Program {
    unsafe { weir_compile_with_time_inputs(ir, std::ptr::null(), 0, std::ptr::null_mut(), 0) }
}

/// Read and load an IR file, usually one saved by Python's `signal.save(path)`.
/// Returns a program handle, or null: then `weir_last_error` says why.
///
/// # Safety
/// `path` must be null or a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn weir_program_load(path: *const c_char) -> *mut Program {
    let r = catch_unwind(|| {
        if path.is_null() {
            return Err("null pointer".to_string());
        }
        let path = unsafe { CStr::from_ptr(path) }.to_str().map_err(|_| "the path is not UTF-8".to_string())?;
        Program::load(path).map_err(|e| e.to_string())
    });
    match r {
        Ok(Ok(p)) => Box::into_raw(Box::new(p)),
        Ok(Err(e)) => {
            set_last(Last::Message(e));
            std::ptr::null_mut()
        }
        Err(_) => {
            set_last(Last::Static("panic while loading IR"));
            std::ptr::null_mut()
        }
    }
}

/// The last failure on this thread, as text: `""` if there was none. The
/// pointer stays valid until the next call to `weir_last_error` on the same
/// thread; copy the text to keep it. Never null.
#[no_mangle]
pub extern "C" fn weir_last_error() -> *const c_char {
    static EMPTY: &[u8] = b"\0";
    let r = catch_unwind(|| {
        let text = LAST.with(|l| match &*l.borrow() {
            Last::None => String::new(),
            Last::Static(m) => (*m).to_string(),
            Last::Message(m) => m.clone(),
            Last::Tick(e) => e.to_string(),
            Last::Snapshot(e) => e.to_string(),
        });
        LAST_TEXT.with(|t| {
            let mut t = t.borrow_mut();
            t.clear();
            t.extend(text.bytes().filter(|&b| b != 0));
            t.push(0);
            t.as_ptr() as *const c_char
        })
    });
    r.unwrap_or(EMPTY.as_ptr() as *const c_char)
}

/// Copy `name` into `buf` as `snprintf` does: at most `len - 1` bytes and a
/// NUL. Returns the name's full length in bytes.
fn copy_name(name: &str, buf: *mut c_char, len: usize) -> usize {
    write_err(buf, len, name);
    name.len()
}

/// The name of input `i`, copied into `buf` (at most `len - 1` bytes, then a
/// NUL, as `snprintf`). Returns the name's full length in bytes, so a
/// return value of `len` or more means it was cut short; `SIZE_MAX` if `p` is
/// null or there is no input `i`. `buf` may be null when `len` is 0.
///
/// # Safety
/// `p` must be null or a live program handle; `buf` null or valid for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn weir_program_input_name(p: *const Program, i: usize, buf: *mut c_char, len: usize) -> usize {
    match (!p.is_null()).then(|| unsafe { &*p }).and_then(|p| p.inputs().get(i)) {
        Some(spec) => copy_name(spec.name(), buf, len),
        None => usize::MAX,
    }
}

/// As `weir_program_input_name`, for output `i`.
///
/// # Safety
/// `p` must be null or a live program handle; `buf` null or valid for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn weir_program_output_name(p: *const Program, i: usize, buf: *mut c_char, len: usize) -> usize {
    match (!p.is_null()).then(|| unsafe { &*p }).and_then(|p| p.outputs().get(i)) {
        Some(spec) => copy_name(spec.name(), buf, len),
        None => usize::MAX,
    }
}

/// 1 if input `i` is a timestamp, 0 if not, -1 if `p` is null or there is no input `i`.
///
/// # Safety
/// `p` must be null or a live program handle.
#[no_mangle]
pub unsafe extern "C" fn weir_program_input_is_time(p: *const Program, i: usize) -> i32 {
    match (!p.is_null()).then(|| unsafe { &*p }).and_then(|p| p.inputs().get(i)) {
        Some(spec) => i32::from(spec.is_time()),
        None => -1,
    }
}

/// The program's fingerprint (`Program::fingerprint`), or 0 for a null handle.
///
/// # Safety
/// `p` must be null or a live program handle.
#[no_mangle]
pub unsafe extern "C" fn weir_program_fingerprint(p: *const Program) -> u64 {
    if p.is_null() { 0 } else { unsafe { (*p).fingerprint() } }
}

/// The IR version the program was written in, or 0 for a null handle.
///
/// # Safety
/// `p` must be null or a live program handle.
#[no_mangle]
pub unsafe extern "C" fn weir_program_ir_version(p: *const Program) -> u32 {
    if p.is_null() { 0 } else { unsafe { (*p).ir_version() } }
}

/// # Safety
/// `p` must be null or a program handle from this library, not yet freed.
#[no_mangle]
pub unsafe extern "C" fn weir_program_free(p: *mut Program) {
    if !p.is_null() {
        unsafe { drop(Box::from_raw(p)) };
    }
}

/// Number of inputs the program takes per tick.
///
/// # Safety
/// `p` must be null or a live program handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_program_inputs(p: *const Program) -> usize {
    if p.is_null() {
        return 0;
    }
    unsafe { (*p).inputs().len() }
}

/// Number of outputs the signal produces per tick.
///
/// # Safety
/// `p` must be null or a live program handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_program_outputs(p: *const Program) -> usize {
    if p.is_null() {
        return 0;
    }
    unsafe { (*p).outputs().len() }
}

/// Backtest: run over `len` rows. `cols` points to `n_cols` column pointers.
/// `out` must hold `outputs * len` values: output j occupies `out[j*len .. (j+1)*len]`.
/// Returns 0 on success, non-zero with a message in `err` on failure.
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given (handles must come from this library).
#[no_mangle]
pub unsafe extern "C" fn weir_batch(
    p: *const Program,
    cols: *const *const f64,
    n_cols: usize,
    len: usize,
    out: *mut f64,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    unsafe { weir_batch_with_overflow(p, cols, n_cols, len, out, err, err_len, std::ptr::null_mut()) }
}

/// Backtest as in `weir_batch`, also reporting the count and first row of tick overflows.
///
/// # Safety
/// The same requirements as `weir_batch`. If non-null, `overflow` must be valid for writing.
#[no_mangle]
pub unsafe extern "C" fn weir_batch_with_overflow(
    p: *const Program,
    cols: *const *const f64,
    n_cols: usize,
    len: usize,
    out: *mut f64,
    err: *mut c_char,
    err_len: usize,
    overflow: *mut WeirOverflow,
) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if p.is_null() || (out.is_null() && len > 0) {
            return Err("null pointer".to_string());
        }
        let prog = unsafe { &*p };
        let inputs = unsafe { columns(cols, n_cols, len) }.ok_or("null column")?;
        let out = unsafe { slice_mut(out, len * prog.outputs().len()) };
        prog.backtest(&inputs, out).map_err(|e| e.to_string())
    }));
    match r {
        Ok(Err(ref e)) => set_last(Last::Message(e.clone())),
        Err(_) => set_last(Last::Static("panic during batch run")),
        Ok(Ok(_)) => {}
    }
    match r {
        Ok(Ok(report)) => {
            if !overflow.is_null() {
                let o = WeirOverflow { count: report.count, first_row: report.first_row.unwrap_or(0) };
                unsafe { overflow.write(o) };
            }
            0
        }
        Ok(Err(e)) => {
            write_err(err, err_len, &e);
            1
        }
        Err(_) => {
            write_err(err, err_len, "panic during batch run");
            2
        }
    }
}

/// A new stream over the program, or null.
///
/// # Safety
/// `p` must be null or a live program handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_stream_new(p: *const Program) -> *mut CStream {
    if p.is_null() {
        return std::ptr::null_mut();
    }
    match catch_unwind(|| unsafe { &*p }.stream()) {
        Ok(stream) => Box::into_raw(Box::new(CStream { stream, error: None })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `s` must be null or a stream handle from this library, not yet freed.
#[no_mangle]
pub unsafe extern "C" fn weir_stream_free(s: *mut CStream) {
    if !s.is_null() {
        unsafe { drop(Box::from_raw(s)) };
    }
}

/// Number of fixed-point overflows so far, shared by all stream update methods.
///
/// # Safety
/// `s` must be null or point to a live stream handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_stream_overflowed(s: *const CStream) -> u64 {
    if s.is_null() {
        return 0;
    }
    unsafe { (*s).stream.overflowed() }
}

/// Record the outcome of a stream call: 0, or 1 with the error kept for
/// `weir_stream_last_error` and `weir_last_error`. Doesn't allocate.
fn status(cs: &mut CStream, r: Result<(), TickError>) -> i32 {
    match r {
        Ok(()) => {
            cs.error = None;
            0
        }
        Err(e) => {
            set_last(Last::Tick(e.clone()));
            cs.error = Some(e);
            1
        }
    }
}

/// A rejected call that never reached the engine (a null pointer).
fn null_pointer() -> i32 {
    set_last(Last::Static("null pointer"));
    1
}

/// A panic caught at the boundary (it shouldn't ever happen).
fn panicked() -> i32 {
    set_last(Last::Static("panic in the engine"));
    2
}

/// Live: feed one tick of `n` input values; returns the (first) output, or
/// NaN if the tick was rejected. After a NaN, `weir_stream_last_error` says
/// whether the tick was rejected (nothing changed) or the value is NaN.
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given (handles must come from this library).
#[no_mangle]
pub unsafe extern "C" fn weir_stream_update(s: *mut CStream, values: *const f64, n: usize) -> f64 {
    let mut out = f64::NAN;
    if unsafe { weir_stream_update_checked(s, values, n, &mut out) } != 0 {
        return f64::NAN;
    }
    out
}

/// Live: feed one tick of `n` input values, writing the (first) output to
/// `out`. Returns 0, or 1 if the tick was rejected (nothing changed; see
/// `weir_stream_last_error`).
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given (handles must come from this library).
#[no_mangle]
pub unsafe extern "C" fn weir_stream_update_checked(s: *mut CStream, values: *const f64, n: usize, out: *mut f64) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() || (values.is_null() && n > 0) || out.is_null() {
            return null_pointer();
        }
        let cs = unsafe { &mut *s };
        let r = cs.stream.update(unsafe { slice(values, n) }).map(|v| unsafe { out.write(v) });
        status(cs, r)
    }));
    r.unwrap_or_else(|_| panicked())
}

/// Live: feed one tick; writes all `n_out` outputs to `out`. Returns 0 on
/// success, 1 if the tick was rejected (nothing changed).
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given (handles must come from this library).
#[no_mangle]
pub unsafe extern "C" fn weir_stream_update_into(s: *mut CStream, values: *const f64, n: usize, out: *mut f64, n_out: usize) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() || (values.is_null() && n > 0) || (out.is_null() && n_out > 0) {
            return null_pointer();
        }
        let cs = unsafe { &mut *s };
        let r = cs.stream.update_into(unsafe { slice(values, n) }, unsafe { slice_mut(out, n_out) });
        status(cs, r)
    }));
    r.unwrap_or_else(|_| panicked())
}

/// Feed `len` ticks through the live (row) schedule. `out` holds `outputs * len`
/// values, laid out as in `weir_batch`. Everything is checked first, so a
/// rejected call (1) changes nothing.
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given (handles must come from this library).
#[no_mangle]
pub unsafe extern "C" fn weir_stream_feed(s: *mut CStream, cols: *const *const f64, n_cols: usize, len: usize, out: *mut f64) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() || (out.is_null() && len > 0) {
            return null_pointer();
        }
        let cs = unsafe { &mut *s };
        let Some(inputs) = (unsafe { columns(cols, n_cols, len) }) else {
            return null_pointer();
        };
        let out = unsafe { slice_mut(out, len * cs.stream.program().outputs().len()) };
        let r = cs.stream.warmup_into(&inputs, out);
        status(cs, r)
    }));
    r.unwrap_or_else(|_| panicked())
}

/// Feed `len` ticks of history through the live schedule, e.g. at start-up,
/// without writing the outputs (`Stream::warmup`). `cols` points to `n_cols`
/// columns of `len` values. Everything is checked first, so a rejected call
/// (1) changes nothing.
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given (handles must come from this library).
#[no_mangle]
pub unsafe extern "C" fn weir_stream_warmup(s: *mut CStream, cols: *const *const f64, n_cols: usize, len: usize) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() {
            return null_pointer();
        }
        let cs = unsafe { &mut *s };
        let Some(inputs) = (unsafe { columns(cols, n_cols, len) }) else {
            return null_pointer();
        };
        let r = cs.stream.warmup(&inputs);
        status(cs, r)
    }));
    r.unwrap_or_else(|_| panicked())
}

/// Reserve room for `n` points in every time window, so that updates don't
/// allocate until a window holds more (`Stream::reserve_time_windows`).
/// Returns 0, or 1 for a null handle.
///
/// # Safety
/// `s` must be null or a live stream handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_stream_reserve_time_windows(s: *mut CStream, n: usize) -> i32 {
    if s.is_null() {
        return null_pointer();
    }
    let r = catch_unwind(AssertUnwindSafe(|| unsafe { (*s).stream.reserve_time_windows(n) }));
    r.map_or_else(|_| panicked(), |()| 0)
}

/// The number of ticks the stream has accepted, or 0 for a null handle.
///
/// # Safety
/// `s` must be null or a live stream handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_stream_ticks(s: *const CStream) -> u64 {
    if s.is_null() { 0 } else { unsafe { (*s).stream.ticks() } }
}

/// The error the stream's last call was rejected with: returns 1 and fills
/// `detail` (if non-null) and `msg` (if non-null) with it, or returns 0 if
/// the last call was not rejected by the engine.
///
/// # Safety
/// `s` must be null or a live stream handle; `detail` null or valid for writing; `msg` null or valid for `msg_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn weir_stream_last_error(s: *const CStream, detail: *mut WeirTickError, msg: *mut c_char, msg_len: usize) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        let Some(e) = (if s.is_null() { None } else { unsafe { (*s).error.as_ref() } }) else {
            return 0;
        };
        if !detail.is_null() {
            unsafe { detail.write(WeirTickError::from(e)) };
        }
        write_err(msg, msg_len, &e.to_string());
        1
    }));
    r.unwrap_or(0)
}

// ------------------------------------------------------------------ panels

/// Fixed-point overflows of a panel run, as `weir_panel_batch` reports them.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct WeirPanelOverflow {
    pub count: u64,
    /// The earliest grid row and, on it, the lowest lane with an overflow;
    /// meaningful when `count` is nonzero.
    pub first_row: usize,
    pub first_lane: usize,
}

/// Backtest over a panel of `lanes` instruments and `rows` timestamps (design
/// 0004). Everything is lane-major: `cols` points to `n_cols` input columns of
/// `lanes * rows` values each, input c of lane l at row r being
/// `cols[c][l * rows + r]`; `presence` holds `lanes * rows` bytes, nonzero
/// where lane l has row r; `out` holds `outputs * lanes * rows` values, output
/// j of lane l at row r at `out[(j * lanes + l) * rows + r]`, NaN where the
/// lane is absent. Returns 0, or 1 with a message in `err` (nothing written
/// to `overflow`), or 2 for a panic. `overflow` may be null.
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given (handles must come from this library).
#[no_mangle]
pub unsafe extern "C" fn weir_panel_batch(
    p: *const Program,
    cols: *const *const f64,
    n_cols: usize,
    presence: *const u8,
    lanes: usize,
    rows: usize,
    out: *mut f64,
    err: *mut c_char,
    err_len: usize,
    overflow: *mut WeirPanelOverflow,
) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        let cells = lanes.checked_mul(rows).ok_or("lanes x rows overflows")?;
        if p.is_null() || (presence.is_null() && cells > 0) {
            return Err("null pointer".to_string());
        }
        let prog = unsafe { &*p };
        let n_out = cells.checked_mul(prog.outputs().len()).ok_or("the output size overflows")?;
        if out.is_null() && n_out > 0 {
            return Err("null pointer".to_string());
        }
        let inputs = unsafe { columns(cols, n_cols, cells) }.ok_or("null column")?;
        let mask: Vec<bool> = unsafe { slice(presence, cells) }.iter().map(|&b| b != 0).collect();
        let out = unsafe { slice_mut(out, n_out) };
        prog.backtest_panel(&inputs, &mask, lanes, rows, out).map_err(|e| e.to_string())
    }));
    match r {
        Ok(Err(ref e)) => set_last(Last::Message(e.clone())),
        Err(_) => set_last(Last::Static("panic during panel batch run")),
        Ok(Ok(_)) => {}
    }
    match r {
        Ok(Ok(report)) => {
            if !overflow.is_null() {
                let (first_row, first_lane) = report.first.unwrap_or((0, 0));
                unsafe { overflow.write(WeirPanelOverflow { count: report.count, first_row, first_lane }) };
            }
            0
        }
        Ok(Err(e)) => {
            write_err(err, err_len, &e);
            1
        }
        Err(_) => {
            write_err(err, err_len, "panic during panel batch run");
            2
        }
    }
}

/// Backtest over a panel given as its present cells only (LUC-57): the same
/// run as `weir_panel_batch`, with memory proportional to the cells rather
/// than `lanes * rows`. Cell i sits at grid row `row[i]` of lane `lane[i]`,
/// timestamp-major (`row` never decreases; within a row any lane order, each
/// lane at most once). `cols` points to `n_cols` input columns of `cells`
/// values each, input c of cell i being `cols[c][i]`; `out` holds
/// `outputs * cells` values, output j of cell i at `out[j * cells + i]`.
/// Returns 0, or 1 with a message in `err` (nothing written to `overflow`), or
/// 2 for a panic. `overflow` may be null; it reports grid rows and lanes, as
/// `weir_panel_batch` does.
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given (handles must come from this library).
#[no_mangle]
pub unsafe extern "C" fn weir_panel_batch_long(
    p: *const Program,
    cols: *const *const f64,
    n_cols: usize,
    row: *const usize,
    lane: *const usize,
    cells: usize,
    lanes: usize,
    rows: usize,
    out: *mut f64,
    err: *mut c_char,
    err_len: usize,
    overflow: *mut WeirPanelOverflow,
) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if p.is_null() || ((row.is_null() || lane.is_null()) && cells > 0) {
            return Err("null pointer".to_string());
        }
        let prog = unsafe { &*p };
        let n_out = cells.checked_mul(prog.outputs().len()).ok_or("the output size overflows")?;
        if out.is_null() && n_out > 0 {
            return Err("null pointer".to_string());
        }
        let inputs = unsafe { columns(cols, n_cols, cells) }.ok_or("null column")?;
        let (row, lane) = unsafe { (slice(row, cells), slice(lane, cells)) };
        let out = unsafe { slice_mut(out, n_out) };
        prog.backtest_panel_long(&inputs, row, lane, lanes, rows, out).map_err(|e| e.to_string())
    }));
    match r {
        Ok(Err(ref e)) => set_last(Last::Message(e.clone())),
        Err(_) => set_last(Last::Static("panic during panel batch run")),
        Ok(Ok(_)) => {}
    }
    match r {
        Ok(Ok(report)) => {
            if !overflow.is_null() {
                let (first_row, first_lane) = report.first.unwrap_or((0, 0));
                unsafe { overflow.write(WeirPanelOverflow { count: report.count, first_row, first_lane }) };
            }
            0
        }
        Ok(Err(e)) => {
            write_err(err, err_len, &e);
            1
        }
        Err(_) => {
            write_err(err, err_len, "panic during panel batch run");
            2
        }
    }
}

/// `weir_panel_batch_long`, storing only the outputs listed in `outputs`
/// (design 0017, phase 5): `outputs` points to `n_outputs` output indices,
/// in the order they are written, and `out` holds `n_outputs * cells`
/// values, output `outputs[m]` of cell i at `out[m * cells + i]`. The other
/// outputs are computed but not stored: every stored value has the bits
/// `weir_panel_batch_long` writes, and `overflow` is the same. An index may
/// repeat; one that is not an output is rejected. Returns 0, or 1 with a
/// message in `err` (nothing written to `overflow`), or 2 for a panic.
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given (handles must come from this library).
#[no_mangle]
pub unsafe extern "C" fn weir_panel_batch_long_outputs(
    p: *const Program,
    cols: *const *const f64,
    n_cols: usize,
    row: *const usize,
    lane: *const usize,
    cells: usize,
    lanes: usize,
    rows: usize,
    outputs: *const usize,
    n_outputs: usize,
    out: *mut f64,
    err: *mut c_char,
    err_len: usize,
    overflow: *mut WeirPanelOverflow,
) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if p.is_null() || ((row.is_null() || lane.is_null()) && cells > 0) || (outputs.is_null() && n_outputs > 0) {
            return Err("null pointer".to_string());
        }
        let prog = unsafe { &*p };
        let n_out = cells.checked_mul(n_outputs).ok_or("the output size overflows")?;
        if out.is_null() && n_out > 0 {
            return Err("null pointer".to_string());
        }
        let inputs = unsafe { columns(cols, n_cols, cells) }.ok_or("null column")?;
        let (row, lane, select) = unsafe { (slice(row, cells), slice(lane, cells), slice(outputs, n_outputs)) };
        let out = unsafe { slice_mut(out, n_out) };
        prog.backtest_panel_long_outputs(&inputs, row, lane, lanes, rows, select, out).map_err(|e| e.to_string())
    }));
    match r {
        Ok(Err(ref e)) => set_last(Last::Message(e.clone())),
        Err(_) => set_last(Last::Static("panic during panel batch run")),
        Ok(Ok(_)) => {}
    }
    match r {
        Ok(Ok(report)) => {
            if !overflow.is_null() {
                let (first_row, first_lane) = report.first.unwrap_or((0, 0));
                unsafe { overflow.write(WeirPanelOverflow { count: report.count, first_row, first_lane }) };
            }
            0
        }
        Ok(Err(e)) => {
            write_err(err, err_len, &e);
            1
        }
        Err(_) => {
            write_err(err, err_len, "panic during panel batch run");
            2
        }
    }
}

/// A panel stream handle: the stream, the error its last call was rejected
/// with, and a reusable presence buffer.
pub struct CPanelStream {
    stream: PanelStream,
    error: Option<TickError>,
    mask: Vec<bool>,
}

/// A new panel stream over the program (no lanes yet), or null.
///
/// # Safety
/// `p` must be null or a live program handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_panel_stream_new(p: *const Program) -> *mut CPanelStream {
    if p.is_null() {
        return std::ptr::null_mut();
    }
    match catch_unwind(|| unsafe { &*p }.panel_stream()) {
        Ok(stream) => Box::into_raw(Box::new(CPanelStream { stream, error: None, mask: Vec::new() })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `s` must be null or a panel stream handle from this library, not yet freed.
#[no_mangle]
pub unsafe extern "C" fn weir_panel_stream_free(s: *mut CPanelStream) {
    if !s.is_null() {
        unsafe { drop(Box::from_raw(s)) };
    }
}

/// Live: one timestamp's cross-section over `lanes` lanes. `values` holds
/// `lanes * inputs` values (input c of lane l at `values[l * inputs + c]`),
/// `presence` `lanes` bytes (nonzero where the lane is in the cross-section),
/// and `out` gets `lanes * outputs` values (output j of lane l at
/// `out[l * outputs + j]`, NaN where absent). More lanes than the stream has
/// adds lanes with fresh state; fewer is rejected. Returns 0, 1 if the call
/// was rejected (nothing changed; see `weir_panel_stream_last_error`), 2 for
/// a panic.
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given (handles must come from this library).
#[no_mangle]
pub unsafe extern "C" fn weir_stream_update_panel(
    s: *mut CPanelStream,
    values: *const f64,
    n_values: usize,
    presence: *const u8,
    lanes: usize,
    out: *mut f64,
    n_out: usize,
) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() || (values.is_null() && n_values > 0) || (presence.is_null() && lanes > 0)
            || (out.is_null() && n_out > 0) {
            return null_pointer();
        }
        let cs = unsafe { &mut *s };
        // `mask` keeps its room between calls: it allocates only when the lanes grow
        cs.mask.clear();
        cs.mask.extend(unsafe { slice(presence, lanes) }.iter().map(|&b| b != 0));
        let r = cs.stream.update(unsafe { slice(values, n_values) }, &cs.mask, unsafe { slice_mut(out, n_out) });
        match r {
            Ok(()) => {
                cs.error = None;
                0
            }
            Err(e) => {
                set_last(Last::Tick(e.clone()));
                cs.error = Some(e);
                1
            }
        }
    }));
    r.unwrap_or_else(|_| panicked())
}

/// Reserve room for `lanes` lanes in total (`PanelStream::reserve_lanes`).
/// Returns 0, or 1 for a null handle.
///
/// # Safety
/// `s` must be null or a live panel stream handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_panel_stream_reserve_lanes(s: *mut CPanelStream, lanes: usize) -> i32 {
    if s.is_null() {
        return null_pointer();
    }
    let r = catch_unwind(AssertUnwindSafe(|| {
        let cs = unsafe { &mut *s };
        cs.stream.reserve_lanes(lanes);
        cs.mask.reserve(lanes.saturating_sub(cs.mask.len()));
    }));
    r.map_or_else(|_| panicked(), |()| 0)
}

/// Reserve room for `n` points in every time window of every lane, and of
/// lanes added later (`PanelStream::reserve_time_windows`). Returns 0, or 1
/// for a null handle.
///
/// # Safety
/// `s` must be null or a live panel stream handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_panel_stream_reserve_time_windows(s: *mut CPanelStream, n: usize) -> i32 {
    if s.is_null() {
        return null_pointer();
    }
    let r = catch_unwind(AssertUnwindSafe(|| unsafe { (*s).stream.reserve_time_windows(n) }));
    r.map_or_else(|_| panicked(), |()| 0)
}

/// The number of lanes a panel stream has.
///
/// # Safety
/// `s` must be null or a live panel stream handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_panel_stream_lanes(s: *const CPanelStream) -> usize {
    if s.is_null() {
        return 0;
    }
    unsafe { (*s).stream.lanes() }
}

/// Fixed-point overflows so far in a panel stream.
///
/// # Safety
/// `s` must be null or a live panel stream handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_panel_stream_overflowed(s: *const CPanelStream) -> u64 {
    if s.is_null() {
        return 0;
    }
    unsafe { (*s).stream.overflowed() }
}

/// As `weir_stream_last_error`, for a panel stream.
///
/// # Safety
/// `s` must be null or a live panel stream handle; `detail` null or valid for writing; `msg` null or valid for `msg_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn weir_panel_stream_last_error(s: *const CPanelStream, detail: *mut WeirTickError, msg: *mut c_char,
                                                      msg_len: usize) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        let Some(e) = (if s.is_null() { None } else { unsafe { (*s).error.as_ref() } }) else {
            return 0;
        };
        if !detail.is_null() {
            unsafe { detail.write(WeirTickError::from(e)) };
        }
        write_err(msg, msg_len, &e.to_string());
        1
    }));
    r.unwrap_or(0)
}

// --------------------------------------------------------------- snapshots

/// Why a snapshot couldn't be restored or written (see `weir_signals::SnapshotError`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct WeirSnapshotError {
    /// 0: none, or a null pointer or a panic (see `weir_last_error`); 1: the
    /// snapshot is of another program; 2: an unsupported format version; 3:
    /// corrupt; 4: truncated; 5: of the other kind of stream; 6: the buffer
    /// is too small.
    pub kind: u32,
    /// Kind 1: the program's fingerprint; kind 2: the newest version read.
    pub expected: u64,
    /// Kind 1: the snapshot's fingerprint; kind 2: its version; kind 5: 1 if
    /// the snapshot is of a panel stream, 0 if of a stream.
    pub found: u64,
    /// Kind 3: the byte offset of the problem.
    pub offset: usize,
    /// Kinds 4 and 6: the bytes needed, and the bytes given.
    pub needed: usize,
    pub got: usize,
}

impl WeirSnapshotError {
    fn from(e: &SnapshotError) -> Self {
        let mut d = WeirSnapshotError::default();
        match e {
            SnapshotError::WrongProgram { expected, found } => (d.kind, d.expected, d.found) = (1, *expected, *found),
            SnapshotError::UnsupportedVersion { found, max, .. } => {
                (d.kind, d.expected, d.found) = (2, u64::from(*max), u64::from(*found))
            }
            SnapshotError::Corrupt { offset, .. } => (d.kind, d.offset) = (3, *offset),
            SnapshotError::Truncated { needed, got } => (d.kind, d.needed, d.got) = (4, *needed, *got),
            SnapshotError::WrongKind { panel } => (d.kind, d.found) = (5, u64::from(*panel)),
            SnapshotError::BufferTooSmall { needed, got } => (d.kind, d.needed, d.got) = (6, *needed, *got),
            _ => d.kind = u32::MAX,
        }
        d
    }
}

/// The two-call snapshot protocol over `snapshot_into`: with `buf` null,
/// write the size to `len`; otherwise fill `buf` (`cap` bytes) and write the
/// length, or reject with the size needed in `len`.
///
/// # Safety
/// `buf` null or valid for `cap` writes; `len` null or valid for writing.
unsafe fn snapshot_to(snapshot_into: impl FnOnce(&mut [u8]) -> Result<usize, SnapshotError>, buf: *mut u8,
                      cap: usize, len: *mut usize) -> i32 {
    if len.is_null() {
        return null_pointer();
    }
    let out = if buf.is_null() { &mut [][..] } else { unsafe { slice_mut(buf, cap) } };
    match snapshot_into(out) {
        Ok(n) => {
            unsafe { len.write(n) };
            0
        }
        Err(SnapshotError::BufferTooSmall { needed, .. }) if buf.is_null() => {
            unsafe { len.write(needed) };
            0
        }
        Err(e) => {
            if let SnapshotError::BufferTooSmall { needed, .. } = e {
                unsafe { len.write(needed) };
            }
            set_last(Last::Snapshot(e));
            1
        }
    }
}

/// Record a failed restore in `err` (if non-null) and for `weir_last_error`.
///
/// # Safety
/// `err` null or valid for writing.
unsafe fn restore_failed<T>(e: Option<SnapshotError>, err: *mut WeirSnapshotError) -> *mut T {
    let detail = e.as_ref().map(WeirSnapshotError::from).unwrap_or_default();
    if !err.is_null() {
        unsafe { err.write(detail) };
    }
    match e {
        Some(e) => set_last(Last::Snapshot(e)),
        None => set_last(Last::Static("null pointer")),
    }
    std::ptr::null_mut()
}

/// Snapshot a stream's state (`Stream::snapshot_into`), in two calls: with
/// `buf` null, writes the snapshot's size to `len` and returns 0; then, with
/// a buffer of `cap` bytes, fills it and writes the length to `len`. A
/// buffer too small is rejected (1) with the size needed in `len`. Doesn't
/// allocate.
///
/// # Safety
/// `s` null or a live stream handle; `buf` null or valid for `cap` bytes; `len` null or valid for writing.
#[no_mangle]
pub unsafe extern "C" fn weir_stream_snapshot(s: *const CStream, buf: *mut u8, cap: usize, len: *mut usize) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() {
            return null_pointer();
        }
        let stream = unsafe { &(*s).stream };
        unsafe { snapshot_to(|out| stream.snapshot_into(out), buf, cap, len) }
    }));
    r.unwrap_or_else(|_| panicked())
}

/// A stream restored from `len` bytes of a snapshot of a stream of `p`
/// (`Stream::restore`): it continues bit for bit as the stream that took it
/// would have. Returns a new stream (free with `weir_stream_free`), or null
/// with the reason in `err` (may be null) and `weir_last_error`.
///
/// # Safety
/// `p` null or a live program handle; `bytes` null or valid for `len` reads; `err` null or valid for writing.
#[no_mangle]
pub unsafe extern "C" fn weir_stream_restore(p: *const Program, bytes: *const u8, len: usize,
                                             err: *mut WeirSnapshotError) -> *mut CStream {
    if p.is_null() || (bytes.is_null() && len > 0) {
        return unsafe { restore_failed(None, err) };
    }
    let r = catch_unwind(|| Stream::restore(unsafe { &*p }, unsafe { slice(bytes, len) }));
    match r {
        Ok(Ok(stream)) => {
            if !err.is_null() {
                unsafe { err.write(WeirSnapshotError::default()) };
            }
            Box::into_raw(Box::new(CStream { stream, error: None }))
        }
        Ok(Err(e)) => unsafe { restore_failed(Some(e), err) },
        Err(_) => {
            panicked();
            if !err.is_null() {
                unsafe { err.write(WeirSnapshotError::default()) };
            }
            std::ptr::null_mut()
        }
    }
}

/// As `weir_stream_snapshot`, for a panel stream (every lane so far).
///
/// # Safety
/// `s` null or a live panel stream handle; `buf` null or valid for `cap` bytes; `len` null or valid for writing.
#[no_mangle]
pub unsafe extern "C" fn weir_panel_stream_snapshot(s: *const CPanelStream, buf: *mut u8, cap: usize,
                                                    len: *mut usize) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() {
            return null_pointer();
        }
        let stream = unsafe { &(*s).stream };
        unsafe { snapshot_to(|out| stream.snapshot_into(out), buf, cap, len) }
    }));
    r.unwrap_or_else(|_| panicked())
}

/// As `weir_stream_restore`, for a panel stream (free with `weir_panel_stream_free`).
///
/// # Safety
/// `p` null or a live program handle; `bytes` null or valid for `len` reads; `err` null or valid for writing.
#[no_mangle]
pub unsafe extern "C" fn weir_panel_stream_restore(p: *const Program, bytes: *const u8, len: usize,
                                                   err: *mut WeirSnapshotError) -> *mut CPanelStream {
    if p.is_null() || (bytes.is_null() && len > 0) {
        return unsafe { restore_failed(None, err) };
    }
    let r = catch_unwind(|| PanelStream::restore(unsafe { &*p }, unsafe { slice(bytes, len) }));
    match r {
        Ok(Ok(stream)) => {
            if !err.is_null() {
                unsafe { err.write(WeirSnapshotError::default()) };
            }
            Box::into_raw(Box::new(CPanelStream { stream, error: None, mask: Vec::new() }))
        }
        Ok(Err(e)) => unsafe { restore_failed(Some(e), err) },
        Err(_) => {
            panicked();
            if !err.is_null() {
                unsafe { err.write(WeirSnapshotError::default()) };
            }
            std::ptr::null_mut()
        }
    }
}
