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
//! `tests/c/smoke.c` compiles against it in CI. Its last section holds the
//! functions private to Weir's Python package (design 0042, Appendix C);
//! `tests/header.rs` lists them.

use std::cell::RefCell;
use std::ffi::{c_char, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};

use weir_signals::{BatchRun, ChainBars, ChainOpenInterest, ChainRefusal, ChainRoll, ContractBar, EventRowReason, GlobalEventReason,
                   PanelBatchRun, PanelStream, Program, RollReason, SnapshotError, Stream, TickError};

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
    /// Scratch for a chain row of more than `CHAIN_ROW` bars, sized by `weir_stream_reserve_chain`.
    chain_row: Vec<ContractBar>,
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
    /// a lane's timestamp went backwards, 9: a lane's timestamp is NaN, 10: a
    /// timestamp outside a timeframe's calendar, 11: closer than a
    /// timeframe's bar. Design 0023's event inputs: 12: a full event queue,
    /// 13: `known_at` went back, 14: the wrong number of event values, 15: an
    /// invalid `known_at`, 16: no such event input or the wrong lane, 17: a
    /// revision going down, 18: a row its event input can't join, 19: a
    /// cross-section a global event input can't step on, 20: a listing, 21:
    /// the wrong number of event tables, 22: a NaN period (see `weir.h` for
    /// each kind's fields).
    pub kind: u32,
    /// The input concerned (kinds 3 to 5, 8 to 11); the event input (12 to
    /// 17, 22); the timestamp input (18); the actions input (23, 24).
    pub input: usize,
    /// The row of history, or -1 for a single tick (kinds 4, 5, 8 to 11);
    /// the table's row, or -1 for a push (15, 17, 22, 24); the row of
    /// history, or -1 (18); a backtest's row, or -1 live (23).
    pub row: i64,
    /// The expected count (kinds 1 to 3, 6; kind 7: the stream's lanes); the
    /// queue's capacity (12); the values it takes (14); the program's event
    /// inputs, or the panel's lanes (16); the event input (18, 19); the
    /// listing (20); the event inputs (21); the adjust kernel's capacity
    /// (23); the field, 0 effective, 1 split, 2 cash, 3 roll (24).
    pub expected: usize,
    /// The count given (kinds 1 to 3, 6, 7, 14, 21, 25); why (18, 19); the
    /// listings (20).
    pub got_count: usize,
    /// The previous timestamp (kinds 4, 8, 11, 18); the last `known_at`
    /// pushed (13); the highest revision so far (17).
    pub last: f64,
    /// The rejected timestamp (kinds 4, 8, 10, 11, 18); the rejected
    /// `known_at` (13, 15); the rejected revision (17); the rejected field's
    /// value (24).
    pub got: f64,
    /// The lane (kinds 8, 9; 10, 11, 18 and 23 in a panel; 16 and 20), or -1.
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
            TickError::EventQueueFull { input, capacity } => (d.kind, d.input, d.expected) = (12, *input, *capacity),
            TickError::EventTimeWentBack { input, last, got } => {
                (d.kind, d.input, d.last, d.got) = (13, *input, *last, *got)
            }
            TickError::EventValues { input, expected, got } => {
                (d.kind, d.input, d.expected, d.got_count) = (14, *input, *expected, *got)
            }
            TickError::EventTime { input, row: r, known_at } => {
                (d.kind, d.input, d.row, d.got) = (15, *input, row(r), *known_at)
            }
            TickError::NoEventInput { input, inputs } => (d.kind, d.input, d.expected) = (16, *input, *inputs),
            TickError::EventLane { input, lane, lanes } => {
                (d.kind, d.input, d.lane, d.expected) = (16, *input, lane.map_or(-1, |l| l as i64), *lanes)
            }
            TickError::EventRevision { input, row: r, last, got, .. } => {
                (d.kind, d.input, d.row, d.last, d.got) = (17, *input, row(r), *last, *got)
            }
            TickError::EventRow { event, input, lane, row: r, last, got, reason } => {
                let why = match reason {
                    EventRowReason::TooClose { .. } => 1,
                    EventRowReason::CalendarRange { .. } => 2,
                    EventRowReason::OutsideSession => 3,
                    _ => 4,
                };
                (d.kind, d.input, d.lane, d.row, d.last, d.got, d.expected, d.got_count) =
                    (18, *input, lane.map_or(-1, |l| l as i64), row(r), *last, *got, *event, why)
            }
            TickError::GlobalEventRows { event, reason } => {
                let why = match reason {
                    GlobalEventReason::EndsDiffer => 1,
                    GlobalEventReason::StartsDiffer => 2,
                    _ => 3,
                };
                (d.kind, d.expected, d.got_count) = (19, *event, why)
            }
            TickError::NoListing { listing, listings } => (d.kind, d.expected, d.got_count) = (20, *listing, *listings),
            TickError::BadListing { lane, listing } => (d.kind, d.expected, d.lane) = (20, *listing, *lane as i64),
            TickError::EventTables { expected, got } => (d.kind, d.expected, d.got_count) = (21, *expected, *got),
            TickError::EventPeriod { event, row: r } => (d.kind, d.input, d.row) = (22, *event, row(r)),
            TickError::ActionsFull { event, lane, row: r, capacity } => {
                (d.kind, d.input, d.lane, d.row, d.expected) =
                    (23, *event, lane.map_or(-1, |l| l as i64), row(r), *capacity)
            }
            TickError::ActionCapacity { capacity } => (d.kind, d.got_count) = (25, *capacity),
            TickError::ActionValue { input, row: r, field, value } => {
                (d.kind, d.input, d.row, d.expected, d.got) = (24, *input, row(r), *field, *value)
            }
            TickError::Chain { row: r, t, reason } => {
                // design 0038: expected = the contract (or the field, the most bars), got_count = why
                let (why, k, last) = match *reason {
                    ChainRefusal::NotAContract { contract } => (1, contract, f64::NAN),
                    ChainRefusal::AfterLastTrade { contract, last_trade } => (2, contract, last_trade),
                    ChainRefusal::OffGrid { contract, value, .. } => (3, contract, value),
                    ChainRefusal::TooClose { prev, .. } => (4, 0, prev),
                    ChainRefusal::SameSession { prev, .. } => (5, 0, prev),
                    ChainRefusal::BetweenSessions { open, .. } => (6, 0, open),
                    ChainRefusal::NotAfterLast { last, .. } => (7, 0, last),
                    ChainRefusal::TooManyBars { max } => (8, max, f64::NAN),
                    ChainRefusal::Duplicate { contract } => (9, contract, f64::NAN),
                    ChainRefusal::KnownAfterFill { known_at, .. } => (10, 0, known_at),
                    ChainRefusal::NoInitial { .. } => (11, 0, f64::NAN),
                    ChainRefusal::NoCutoff { contract } => (12, contract, f64::NAN),
                    ChainRefusal::NoRollDate { contract } => (13, contract, f64::NAN),
                    ChainRefusal::NoSession { after } => (14, 0, after),
                    ChainRefusal::Gap { contract, .. } => (15, contract, f64::NAN),
                    ChainRefusal::OpenInterestFull { capacity } => (16, capacity, f64::NAN),
                    ChainRefusal::NoChain => (17, 0, f64::NAN),
                    ChainRefusal::Retract { pushed } => (18, pushed, f64::NAN),
                    // a refusal added after this crate: `Refusal` is #[non_exhaustive], so this arm can't go; it
                    // gives why = SIZE_MAX (weir.h), never one of the codes above (audit 0.8, finding 5)
                    _ => (usize::MAX, 0, f64::NAN),
                };
                (d.kind, d.row, d.got, d.expected, d.got_count, d.last) = (26, row(r), *t, k, why, last)
            }
            TickError::ChainInput { input } => (d.kind, d.input) = (27, *input),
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

/// The version of this library, `"MAJOR.MINOR.PATCH"`: this crate's, which is released as weir-signals' (a test
/// compares the two). Static and NUL-terminated; never null.
#[no_mangle]
pub extern "C" fn weir_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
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
        Ok(stream) => Box::into_raw(Box::new(CStream { stream, error: None, chain_row: Vec::new() })),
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
            Box::into_raw(Box::new(CStream { stream, error: None, chain_row: Vec::new() }))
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

// ---------------------------------------------------- event inputs (design 0023)

/// One event input of a program (`weir_signals::EventInput`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct WeirEventInfo {
    /// Its fields.
    pub fields: usize,
    /// The values `weir_stream_push_event` takes: the fields, then the period and the revision if declared.
    pub values: usize,
    /// 1 for one table for every instrument of a panel (`scope="global"`), 0 for one per instrument.
    pub global: i32,
    /// 1 if its events carry a period, 0 if not.
    pub period: i32,
    /// 1 if they carry a revision, 0 if not.
    pub revision: i32,
    /// The rows' length in µs, or NaN for `bar="session"` (rows end at their session's close).
    pub bar: f64,
    /// The delay added to every `known_at`, in µs.
    pub delay: f64,
    /// The timestamp input whose rows its events join.
    pub time_input: usize,
}

/// One event input's table for `weir_batch_events` and `weir_panel_batch_long_events` (`EventColumns`): `len`
/// events; `fields` points to `n_fields` columns; `period` (when declared), `revision` (null skips the check)
/// and `lane` (a per-instrument input on a panel only) are null or `len` values.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WeirEventTable {
    pub known_at: *const f64,
    pub len: usize,
    pub fields: *const *const f64,
    pub n_fields: usize,
    pub period: *const f64,
    pub revision: *const f64,
    pub lane: *const usize,
}

/// An event the last update took (`TakenEvent`), in the order applied.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct WeirTakenEvent {
    /// The effective time it was applied at.
    pub e: f64,
    /// Its sequence number.
    pub seq: u64,
    /// The `known_at` pushed.
    pub known_at: f64,
    /// 1 if this row made it late for `at_open` (pushed after the row's open, though known before it).
    pub late_for_open: i32,
}

/// The number of event inputs, or 0 for a null handle.
///
/// # Safety
/// `p` must be null or a live program handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_program_event_inputs(p: *const Program) -> usize {
    if p.is_null() { 0 } else { unsafe { (*p).event_inputs().len() } }
}

/// Write event input `k`'s name (NUL-terminated, cut to `len - 1` bytes) to `buf` and return its full length in
/// bytes, as `weir_program_input_name`; 0 for no such input.
///
/// # Safety
/// `p` null or a live program handle; `buf` null or valid for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn weir_program_event_input_name(p: *const Program, k: usize, buf: *mut c_char, len: usize) -> usize {
    if p.is_null() {
        return 0;
    }
    match unsafe { (*p).event_inputs().get(k) } {
        Some(e) => {
            write_err(buf, len, e.name());
            e.name().len()
        }
        None => 0,
    }
}

/// Fill `info` with event input `k`'s declaration. Returns 0, or 1 for a null pointer or no such input.
///
/// # Safety
/// `p` null or a live program handle; `info` null or valid for writing.
#[no_mangle]
pub unsafe extern "C" fn weir_program_event_info(p: *const Program, k: usize, info: *mut WeirEventInfo) -> i32 {
    if p.is_null() || info.is_null() {
        return null_pointer();
    }
    let Some(e) = (unsafe { (*p).event_inputs().get(k) }) else {
        set_last(Last::Static("no such event input"));
        return 1;
    };
    let i = WeirEventInfo {
        fields: e.fields().len(),
        values: e.values(),
        global: i32::from(e.is_global()),
        period: i32::from(e.has_period()),
        revision: i32::from(e.has_revision()),
        bar: e.bar().unwrap_or(f64::NAN),
        delay: e.delay(),
        time_input: e.time_input(),
    };
    unsafe { info.write(i) };
    0
}

/// The tables as `EventColumns`, or a message. The returned field slices borrow `fields`.
///
/// # Safety
/// `tables` null or valid for `n` reads, each table's pointers null or valid for the sizes it gives.
unsafe fn event_tables<'a>(tables: *const WeirEventTable, n: usize, fields: &'a mut Vec<Vec<&'a [f64]>>)
                           -> Result<Vec<weir_signals::EventColumns<'a>>, String> {
    if tables.is_null() && n > 0 {
        return Err("null pointer".to_string());
    }
    let tables = unsafe { slice(tables, n) };
    for t in tables {
        if t.known_at.is_null() && t.len > 0 {
            return Err("null pointer".to_string());
        }
        fields.push(unsafe { columns(t.fields, t.n_fields, t.len) }.ok_or("null column")?);
    }
    let opt = |p: *const f64, len: usize| if p.is_null() { None } else { Some(unsafe { slice(p, len) }) };
    Ok(tables.iter().zip(fields.iter()).map(|(t, f)| weir_signals::EventColumns {
        known_at: unsafe { slice(t.known_at, t.len) },
        fields: f,
        period: opt(t.period, t.len),
        revision: opt(t.revision, t.len),
        lane: if t.lane.is_null() { None } else { Some(unsafe { slice(t.lane, t.len) }) },
    }).collect())
}

/// `weir_batch_with_overflow` for a program with event inputs: `tables` points to one table per event input, in
/// order (`Program::backtest_events`). Returns 0, or 1 with a message in `err`, or 2 for a panic.
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given (handles must come from this library).
#[no_mangle]
pub unsafe extern "C" fn weir_batch_events(
    p: *const Program,
    cols: *const *const f64,
    n_cols: usize,
    len: usize,
    tables: *const WeirEventTable,
    n_tables: usize,
    out: *mut f64,
    err: *mut c_char,
    err_len: usize,
    overflow: *mut WeirOverflow,
) -> i32 {
    unsafe { weir_batch_events_actions(p, cols, n_cols, len, tables, n_tables, 8, out, err, err_len, overflow) }
}

/// `weir_batch_events` with room for `actions` pending actions in a program with adjusted prices (design 0020,
/// `Program::backtest_events_with_actions`; `weir_batch_events` allows 8).
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given (handles must come from this library).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn weir_batch_events_actions(
    p: *const Program,
    cols: *const *const f64,
    n_cols: usize,
    len: usize,
    tables: *const WeirEventTable,
    n_tables: usize,
    actions: usize,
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
        let mut fields = Vec::new();
        let events = unsafe { event_tables(tables, n_tables, &mut fields) }?;
        let out = unsafe { slice_mut(out, len * prog.outputs().len()) };
        prog.backtest_events_with_actions(&inputs, &events, actions, out).map_err(|e| e.to_string())
    }));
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
            set_last(Last::Message(e));
            1
        }
        Err(_) => {
            write_err(err, err_len, "panic during batch run");
            set_last(Last::Static("panic during batch run"));
            2
        }
    }
}

/// `weir_panel_batch_long` (or, with `outputs` non-null, `weir_panel_batch_long_outputs`) for a program with
/// event inputs: `tables` points to one table per event input, in order; a per-instrument input's gives each
/// event's lane (`Program::backtest_panel_long_events`). Returns 0, or 1 with a message in `err`, or 2 for a panic.
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given (handles must come from this library).
#[no_mangle]
pub unsafe extern "C" fn weir_panel_batch_long_events(
    p: *const Program,
    cols: *const *const f64,
    n_cols: usize,
    row: *const usize,
    lane: *const usize,
    cells: usize,
    lanes: usize,
    rows: usize,
    tables: *const WeirEventTable,
    n_tables: usize,
    outputs: *const usize,
    n_outputs: usize,
    out: *mut f64,
    err: *mut c_char,
    err_len: usize,
    overflow: *mut WeirPanelOverflow,
) -> i32 {
    unsafe {
        weir_panel_batch_long_events_actions(p, cols, n_cols, row, lane, cells, lanes, rows, tables, n_tables, outputs,
                                             n_outputs, 8, out, err, err_len, overflow)
    }
}

/// `weir_panel_batch_long_events` with room for `actions` pending actions per lane in a program with adjusted
/// prices (design 0020, `Program::backtest_panel_long_events_with_actions`).
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given (handles must come from this library).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn weir_panel_batch_long_events_actions(
    p: *const Program,
    cols: *const *const f64,
    n_cols: usize,
    row: *const usize,
    lane: *const usize,
    cells: usize,
    lanes: usize,
    rows: usize,
    tables: *const WeirEventTable,
    n_tables: usize,
    outputs: *const usize,
    n_outputs: usize,
    actions: usize,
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
        let k = if outputs.is_null() { prog.outputs().len() } else { n_outputs };
        let n_out = cells.checked_mul(k).ok_or("the output size overflows")?;
        if out.is_null() && n_out > 0 {
            return Err("null pointer".to_string());
        }
        let inputs = unsafe { columns(cols, n_cols, cells) }.ok_or("null column")?;
        let mut fields = Vec::new();
        let events = unsafe { event_tables(tables, n_tables, &mut fields) }?;
        let (row, lane) = unsafe { (slice(row, cells), slice(lane, cells)) };
        let out = unsafe { slice_mut(out, n_out) };
        let select = if outputs.is_null() { None } else { Some(unsafe { slice(outputs, n_outputs) }) };
        prog.backtest_panel_long_events_with_actions(&inputs, row, lane, lanes, rows, &events, select, actions, out)
            .map_err(|e| e.to_string())
    }));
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
            set_last(Last::Message(e));
            1
        }
        Err(_) => {
            write_err(err, err_len, "panic during panel batch run");
            set_last(Last::Static("panic during panel batch run"));
            2
        }
    }
}

/// A fill in a lane without a cell on its grid row (`weir_panel_batch_long_absent_fills`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WeirAbsentFill {
    pub row: usize,
    pub lane: usize,
    pub qty: f64,
    pub price: f64,
    pub cost: f64,
    pub reason: f64,
}

/// `weir_panel_batch_long_events_actions` (without tables for a program without event inputs), also reporting the
/// fills a portfolio with `absent="last_close"` made in lanes without a cell on the row, which no output holds:
/// up to `fills_cap` of them are written to `fills`, by grid row, then lane, and their number to `n_fills`, which
/// is above `fills_cap` when some didn't fit.
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given (handles must come from this library).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn weir_panel_batch_long_absent_fills(
    p: *const Program,
    cols: *const *const f64,
    n_cols: usize,
    row: *const usize,
    lane: *const usize,
    cells: usize,
    lanes: usize,
    rows: usize,
    tables: *const WeirEventTable,
    n_tables: usize,
    outputs: *const usize,
    n_outputs: usize,
    actions: usize,
    out: *mut f64,
    fills: *mut WeirAbsentFill,
    fills_cap: usize,
    n_fills: *mut usize,
    err: *mut c_char,
    err_len: usize,
    overflow: *mut WeirPanelOverflow,
) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if p.is_null() || ((row.is_null() || lane.is_null()) && cells > 0) || n_fills.is_null()
            || (fills.is_null() && fills_cap > 0) {
            return Err("null pointer".to_string());
        }
        let prog = unsafe { &*p };
        let k = if outputs.is_null() { prog.outputs().len() } else { n_outputs };
        let n_out = cells.checked_mul(k).ok_or("the output size overflows")?;
        if out.is_null() && n_out > 0 {
            return Err("null pointer".to_string());
        }
        let inputs = unsafe { columns(cols, n_cols, cells) }.ok_or("null column")?;
        let mut fields = Vec::new();
        let events = unsafe { event_tables(tables, n_tables, &mut fields) }?;
        let (row, lane) = unsafe { (slice(row, cells), slice(lane, cells)) };
        let out = unsafe { slice_mut(out, n_out) };
        let select = if outputs.is_null() { None } else { Some(unsafe { slice(outputs, n_outputs) }) };
        prog.backtest_panel_long_absent_fills(&inputs, row, lane, lanes, rows, &events, select, actions, out)
            .map_err(|e| e.to_string())
    }));
    match r {
        Ok(Ok((report, made))) => {
            for (i, f) in made.iter().take(fills_cap).enumerate() {
                let f = WeirAbsentFill { row: f.row, lane: f.lane, qty: f.qty, price: f.price, cost: f.cost,
                                         reason: f.reason };
                unsafe { fills.add(i).write(f) };
            }
            unsafe { n_fills.write(made.len()) };
            if !overflow.is_null() {
                let (first_row, first_lane) = report.first.unwrap_or((0, 0));
                unsafe { overflow.write(WeirPanelOverflow { count: report.count, first_row, first_lane }) };
            }
            0
        }
        Ok(Err(e)) => {
            write_err(err, err_len, &e);
            set_last(Last::Message(e));
            1
        }
        Err(_) => {
            write_err(err, err_len, "panic during panel batch run");
            set_last(Last::Static("panic during panel batch run"));
            2
        }
    }
}

// ------------------------------------------------------------ backtests in chunks (design 0032)

/// A backtest in chunks: `weir_signals::BatchRun`.
pub struct CBatchRun {
    run: BatchRun,
}

/// A panel backtest in chunks: `weir_signals::PanelBatchRun`, and the last chunk's fills in absent lanes.
pub struct CPanelBatchRun {
    run: PanelBatchRun,
    fills: Vec<weir_signals::AbsentFill>,
}

/// Status 0, or a rejected chunk's or a panic's message in `err` and for `weir_last_error`.
fn chunk_status(r: std::thread::Result<Result<(), String>>, err: *mut c_char, err_len: usize) -> i32 {
    match r {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            write_err(err, err_len, &e);
            set_last(Last::Message(e));
            1
        }
        Err(_) => {
            write_err(err, err_len, "panic during batch run");
            set_last(Last::Static("panic during batch run"));
            2
        }
    }
}

/// A backtest to be given its rows in chunks (`Program::batch_run`). Null if `p` is.
///
/// # Safety
/// `p` must be null or a valid program handle.
#[no_mangle]
pub unsafe extern "C" fn weir_batch_run_new(p: *const Program) -> *mut CBatchRun {
    if p.is_null() {
        set_last(Last::Static("null pointer"));
        return std::ptr::null_mut();
    }
    catch_unwind(AssertUnwindSafe(|| Box::into_raw(Box::new(CBatchRun { run: unsafe { &*p }.batch_run() }))))
        .unwrap_or_else(|_| {
            set_last(Last::Static("panic while starting a batch run"));
            std::ptr::null_mut()
        })
}

/// Free a batch run. Null is a no-op.
///
/// # Safety
/// `r` must be null or a handle from `weir_batch_run_new`, not used afterwards.
#[no_mangle]
pub unsafe extern "C" fn weir_batch_run_free(r: *mut CBatchRun) {
    if !r.is_null() {
        drop(unsafe { Box::from_raw(r) });
    }
}

/// Run the next `len` rows (`BatchRun::run`): the arguments of `weir_batch_with_overflow`, for these rows only.
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given (handles must come from this library).
#[no_mangle]
pub unsafe extern "C" fn weir_batch_run_rows(
    r: *mut CBatchRun,
    cols: *const *const f64,
    n_cols: usize,
    len: usize,
    out: *mut f64,
    err: *mut c_char,
    err_len: usize,
    overflow: *mut WeirOverflow,
) -> i32 {
    let done = catch_unwind(AssertUnwindSafe(|| {
        if r.is_null() || (out.is_null() && len > 0) {
            return Err("null pointer".to_string());
        }
        let run = &mut unsafe { &mut *r }.run;
        let n_out = len.checked_mul(run.program().outputs().len()).ok_or("the output size overflows")?;
        let inputs = unsafe { columns(cols, n_cols, len) }.ok_or("null column")?;
        let report = run.run(&inputs, unsafe { slice_mut(out, n_out) }).map_err(|e| e.to_string())?;
        if !overflow.is_null() {
            let o = WeirOverflow { count: report.count, first_row: report.first_row.unwrap_or(0) };
            unsafe { overflow.write(o) };
        }
        Ok(())
    }));
    chunk_status(done, err, err_len)
}

/// A panel backtest of `lanes` instruments to be given its rows in chunks (`Program::panel_batch_run`). Null if
/// `p` is.
///
/// # Safety
/// `p` must be null or a valid program handle.
#[no_mangle]
pub unsafe extern "C" fn weir_panel_batch_run_new(p: *const Program, lanes: usize) -> *mut CPanelBatchRun {
    if p.is_null() {
        set_last(Last::Static("null pointer"));
        return std::ptr::null_mut();
    }
    catch_unwind(AssertUnwindSafe(|| {
        Box::into_raw(Box::new(CPanelBatchRun { run: unsafe { &*p }.panel_batch_run(lanes), fills: Vec::new() }))
    }))
    .unwrap_or_else(|_| {
        set_last(Last::Static("panic while starting a batch run"));
        std::ptr::null_mut()
    })
}

/// Free a panel batch run. Null is a no-op.
///
/// # Safety
/// `r` must be null or a handle from `weir_panel_batch_run_new`, not used afterwards.
#[no_mangle]
pub unsafe extern "C" fn weir_panel_batch_run_free(r: *mut CPanelBatchRun) {
    if !r.is_null() {
        drop(unsafe { Box::from_raw(r) });
    }
}

/// Add `lanes` lanes after the ones it has (`PanelBatchRun::add_lanes`).
///
/// # Safety
/// `r` must be null or a valid handle.
#[no_mangle]
pub unsafe extern "C" fn weir_panel_batch_run_add_lanes(r: *mut CPanelBatchRun, lanes: usize) -> i32 {
    if r.is_null() {
        return null_pointer();
    }
    if unsafe { &*r }.run.lanes().checked_add(lanes).is_none() {
        set_last(Last::Static("more lanes than a size_t counts"));
        return 1;
    }
    match catch_unwind(AssertUnwindSafe(|| unsafe { &mut *r }.run.add_lanes(lanes))) {
        Ok(()) => 0,
        Err(_) => panicked(),
    }
}

/// The number of lanes; 0 for null.
///
/// # Safety
/// `r` must be null or a valid handle.
#[no_mangle]
pub unsafe extern "C" fn weir_panel_batch_run_lanes(r: *const CPanelBatchRun) -> usize {
    if r.is_null() { 0 } else { unsafe { &*r }.run.lanes() }
}

/// Run the next `rows` grid rows (`PanelBatchRun::run`): the arguments of `weir_panel_batch_long`, for these rows
/// only (`row` counts from 0 at each call).
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given (handles must come from this library).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn weir_panel_batch_run_rows(
    r: *mut CPanelBatchRun,
    cols: *const *const f64,
    n_cols: usize,
    row: *const usize,
    lane: *const usize,
    cells: usize,
    rows: usize,
    out: *mut f64,
    err: *mut c_char,
    err_len: usize,
    overflow: *mut WeirPanelOverflow,
) -> i32 {
    let done = catch_unwind(AssertUnwindSafe(|| {
        if r.is_null() || ((row.is_null() || lane.is_null() || out.is_null()) && cells > 0) {
            return Err("null pointer".to_string());
        }
        let CPanelBatchRun { run, fills } = unsafe { &mut *r };
        let n_out = cells.checked_mul(run.program().outputs().len()).ok_or("the output size overflows")?;
        let inputs = unsafe { columns(cols, n_cols, cells) }.ok_or("null column")?;
        let (row, lane) = unsafe { (slice(row, cells), slice(lane, cells)) };
        let (report, made) = run.run_absent_fills(&inputs, row, lane, rows, unsafe { slice_mut(out, n_out) })
            .map_err(|e| e.to_string())?;
        *fills = made;
        if !overflow.is_null() {
            let (first_row, first_lane) = report.first.unwrap_or((0, 0));
            unsafe { overflow.write(WeirPanelOverflow { count: report.count, first_row, first_lane }) };
        }
        Ok(())
    }));
    chunk_status(done, err, err_len)
}

/// The fills a portfolio with `absent="last_close"` made, on the last chunk run, in lanes without a cell on the row,
/// by grid row (of that chunk), then lane: up to `cap` of them are written to `fills`. Returns how many there were.
///
/// # Safety
/// `r` must be null or a valid handle, and `fills` null (with `cap` 0) or valid for writing `cap` of them.
#[no_mangle]
pub unsafe extern "C" fn weir_panel_batch_run_absent_fills(r: *const CPanelBatchRun, fills: *mut WeirAbsentFill,
                                                           cap: usize) -> usize {
    if r.is_null() || (fills.is_null() && cap > 0) {
        set_last(Last::Static("null pointer"));
        return 0;
    }
    let made = &unsafe { &*r }.fills;
    for (i, f) in made.iter().take(cap).enumerate() {
        let f = WeirAbsentFill { row: f.row, lane: f.lane, qty: f.qty, price: f.price, cost: f.cost, reason: f.reason };
        unsafe { fills.add(i).write(f) };
    }
    made.len()
}

/// Write a push's outcome to `seq` and `late` (each may be null).
///
/// # Safety
/// `seq` and `late` null or valid for writing.
unsafe fn pushed(p: weir_signals::EventPush, seq: *mut u64, late: *mut i32) {
    if !seq.is_null() {
        unsafe { seq.write(p.seq) };
    }
    if !late.is_null() {
        unsafe { late.write(i32::from(p.late)) };
    }
}

/// Push an event of event input `input` (`Stream::push_event_at`): `values` holds its fields, then its period
/// and revision if declared (`WeirEventInfo.values` of them); `clock` is the live clock when it arrived (µs; NaN
/// for none). Writes its sequence number to `seq` and 1 to `late` if it is late (each may be null). Returns 0, 1
/// if rejected (nothing changed; see `weir_stream_last_error`), or 2 for a panic.
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given (handles must come from this library).
#[no_mangle]
pub unsafe extern "C" fn weir_stream_push_event(s: *mut CStream, input: usize, known_at: f64, values: *const f64,
                                                n: usize, clock: f64, seq: *mut u64, late: *mut i32) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() || (values.is_null() && n > 0) {
            return null_pointer();
        }
        let cs = unsafe { &mut *s };
        let r = cs.stream.push_event_at(input, known_at, unsafe { slice(values, n) }, clock)
            .map(|p| unsafe { pushed(p, seq, late) });
        status(cs, r)
    }));
    r.unwrap_or_else(|_| panicked())
}

/// The push Weir's Python package makes (`Stream::push_event_raw`): `values` holds every value an event keeps
/// (its fields, period, revision, the time the vendor gave and the clock, NaN where there is none);
/// `check_revisions` 0 skips the revision check.
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given (handles must come from this library).
#[no_mangle]
pub unsafe extern "C" fn weir_stream_push_event_raw(s: *mut CStream, input: usize, known_at: f64, values: *const f64,
                                                    n: usize, check_revisions: i32, seq: *mut u64,
                                                    late: *mut i32) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() || (values.is_null() && n > 0) {
            return null_pointer();
        }
        let cs = unsafe { &mut *s };
        let r = cs.stream.push_event_raw(input, known_at, unsafe { slice(values, n) }, check_revisions != 0)
            .map(|p| unsafe { pushed(p, seq, late) });
        status(cs, r)
    }));
    r.unwrap_or_else(|_| panicked())
}

/// Room for `n` queued events of input `input` (`Stream::reserve_events`; 64 until then). Returns 0, or 1 for a
/// null handle or no such input. Allocates.
///
/// # Safety
/// `s` must be null or a live stream handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_stream_reserve_events(s: *mut CStream, input: usize, n: usize) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() {
            return null_pointer();
        }
        let cs = unsafe { &mut *s };
        let r = cs.stream.reserve_events(input, n);
        status(cs, r)
    }));
    r.unwrap_or_else(|_| panicked())
}

/// Room for `n` pending actions in a program with adjusted prices (design 0020, `Stream::reserve_actions`; 8 until
/// then). Returns 0, or 1 for a null handle or `n` 0 (`WEIR_TICK_ACTION_CAPACITY`). Allocates.
///
/// # Safety
/// `s` must be null or a live stream handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_stream_reserve_actions(s: *mut CStream, n: usize) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() {
            return null_pointer();
        }
        let cs = unsafe { &mut *s };
        let r = cs.stream.reserve_actions(n);
        status(cs, r)
    }));
    r.unwrap_or_else(|_| panicked())
}

/// The adjust kernel after the last update (design 0020, `Stream::adjust_state`): writes `[first row's start,
/// product of the splits, product of the rolls, the row's cash, the row's step, the live checks' last close, their
/// exposure, pending actions, sum of the difference rolls' gaps]` into `out` (up to `len` values). Returns 1 if the program adjusts, 0 if it doesn't (or
/// for a null handle). Weir's Python package reads it for its live checks (W0217, W0218).
///
/// # Safety
/// `s` must be null or a live stream handle from this library; `out` null or valid for `len` writes.
#[no_mangle]
pub unsafe extern "C" fn weir_stream_adjust_state(s: *const CStream, out: *mut f64, len: usize) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() {
            return 0;
        }
        write_adjust(unsafe { &*s }.stream.adjust_state(), out, len)
    }));
    r.unwrap_or(0)
}

/// Write the live checks' memory (the last raw close, the exposure held into the next row) into the adjust kernel
/// (design 0020, `Stream::set_adjust_memo`), which snapshots keep. Returns 1 if the program adjusts, else 0.
///
/// # Safety
/// `s` must be null or a live stream handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_stream_set_adjust_memo(s: *mut CStream, prev: f64, exposed: f64) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() {
            return 0;
        }
        i32::from(unsafe { &mut *s }.stream.set_adjust_memo(prev, exposed))
    }));
    r.unwrap_or(0)
}

fn write_adjust(state: Option<[f64; 9]>, out: *mut f64, len: usize) -> i32 {
    match state {
        Some(v) => {
            if !out.is_null() {
                let dst = unsafe { slice_mut(out, len.min(v.len())) };
                dst.copy_from_slice(&v[..dst.len()]);
            }
            1
        }
        None => 0,
    }
}

/// Copy taken events into `evs` (up to `cap` of them) and their values (`width` each: the fields, period,
/// revision, the time the vendor gave and the clock) into `values` (up to `values_cap`); return how many there are.
///
/// # Safety
/// `evs` null or valid for `cap` writes; `values` null or valid for `values_cap` writes.
unsafe fn copy_taken<'a>(taken: impl Iterator<Item = weir_signals::TakenEvent<'a>>, evs: *mut WeirTakenEvent,
                         cap: usize, values: *mut f64, values_cap: usize) -> usize {
    let mut n = 0;
    let mut at = 0;
    for t in taken {
        if n < cap && !evs.is_null() {
            let ev = WeirTakenEvent { e: t.e, seq: t.seq, known_at: t.known_at, late_for_open: i32::from(t.late_for_open) };
            unsafe { evs.add(n).write(ev) };
        }
        if !values.is_null() {
            for &v in t.values {
                if at < values_cap {
                    unsafe { values.add(at).write(v) };
                }
                at += 1;
            }
        }
        n += 1;
    }
    n
}

/// The events of input `input` the last update took, in the order applied (`Stream::taken_events`): copies up to
/// `cap` of them into `evs` and their values into `values` (`fields + 4` each, up to `values_cap`), and returns
/// how many there are. Call with `cap` 0 to count. 0 for a null handle or no such input.
///
/// # Safety
/// `s` null or a live stream handle; `evs` null or valid for `cap` writes; `values` null or valid for `values_cap`.
#[no_mangle]
pub unsafe extern "C" fn weir_stream_events_taken(s: *const CStream, input: usize, evs: *mut WeirTakenEvent, cap: usize,
                                                  values: *mut f64, values_cap: usize) -> usize {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() {
            return 0;
        }
        unsafe { copy_taken((*s).stream.taken_events(input), evs, cap, values, values_cap) }
    }));
    r.unwrap_or(0)
}

/// The latest row end of the last update (`Stream::event_end`), or NaN.
///
/// # Safety
/// `s` must be null or a live stream handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_stream_event_end(s: *const CStream) -> f64 {
    if s.is_null() { f64::NAN } else { unsafe { (*s).stream.event_end() } }
}

/// `lane` as an option: -1 (any negative) for none.
fn lane_of(lane: i64) -> Option<usize> {
    usize::try_from(lane).ok()
}

/// Record the outcome of a panel stream call, as `status`.
fn panel_status(cs: &mut CPanelStream, r: Result<(), TickError>) -> i32 {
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

/// `weir_stream_push_event` on a panel (`PanelStream::push_event_at`): `lane` is the lane of a per-instrument
/// input, -1 for a global one.
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given (handles must come from this library).
#[no_mangle]
pub unsafe extern "C" fn weir_panel_stream_push_event(s: *mut CPanelStream, input: usize, lane: i64, known_at: f64,
                                                      values: *const f64, n: usize, clock: f64, seq: *mut u64,
                                                      late: *mut i32) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() || (values.is_null() && n > 0) {
            return null_pointer();
        }
        let cs = unsafe { &mut *s };
        let r = cs.stream.push_event_at(input, lane_of(lane), known_at, unsafe { slice(values, n) }, clock)
            .map(|p| unsafe { pushed(p, seq, late) });
        panel_status(cs, r)
    }));
    r.unwrap_or_else(|_| panicked())
}

/// `weir_stream_push_event_raw` on a panel (`PanelStream::push_event_raw`).
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given (handles must come from this library).
#[no_mangle]
pub unsafe extern "C" fn weir_panel_stream_push_event_raw(s: *mut CPanelStream, input: usize, lane: i64, known_at: f64,
                                                          values: *const f64, n: usize, check_revisions: i32,
                                                          seq: *mut u64, late: *mut i32) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() || (values.is_null() && n > 0) {
            return null_pointer();
        }
        let cs = unsafe { &mut *s };
        let r = cs.stream.push_event_raw(input, lane_of(lane), known_at, unsafe { slice(values, n) }, check_revisions != 0)
            .map(|p| unsafe { pushed(p, seq, late) });
        panel_status(cs, r)
    }));
    r.unwrap_or_else(|_| panicked())
}

/// Push an event of a per-instrument input for an instrument with no lane yet: listing `listing`
/// (`PanelStream::push_listing`; `listing` equal to `weir_panel_stream_listings` starts a new one). With `raw`
/// nonzero, `values` holds every value an event keeps, as `weir_panel_stream_push_event_raw`, and
/// `check_revisions` applies; otherwise the declared values, as `weir_panel_stream_push_event`.
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given (handles must come from this library).
#[no_mangle]
pub unsafe extern "C" fn weir_panel_stream_push_listing(s: *mut CPanelStream, listing: usize, input: usize,
                                                        known_at: f64, values: *const f64, n: usize, raw: i32,
                                                        check_revisions: i32, seq: *mut u64, late: *mut i32) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() || (values.is_null() && n > 0) {
            return null_pointer();
        }
        let cs = unsafe { &mut *s };
        let values = unsafe { slice(values, n) };
        let r = if raw != 0 {
            cs.stream.push_listing_raw(listing, input, known_at, values, check_revisions != 0)
        } else {
            cs.stream.push_listing(listing, input, known_at, values)
        };
        let r = r.map(|p| unsafe { pushed(p, seq, late) });
        panel_status(cs, r)
    }));
    r.unwrap_or_else(|_| panicked())
}

/// Forget listing `listing`'s events (`PanelStream::drop_listing`). Returns 0, or 1 if there is no such listing.
///
/// # Safety
/// `s` must be null or a live panel stream handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_panel_stream_drop_listing(s: *mut CPanelStream, listing: usize) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() {
            return null_pointer();
        }
        let cs = unsafe { &mut *s };
        let r = cs.stream.drop_listing(listing);
        panel_status(cs, r)
    }));
    r.unwrap_or_else(|_| panicked())
}

/// How many listings hold events, or 0 for a null handle.
///
/// # Safety
/// `s` must be null or a live panel stream handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_panel_stream_listings(s: *const CPanelStream) -> usize {
    if s.is_null() { 0 } else { unsafe { (*s).stream.listings() } }
}

/// `weir_stream_update_panel` whose new lanes take listings (`PanelStream::update_listings`): new lane
/// `listing_lanes[i]` takes listing `listing_ids[i]`, for `n_listings` pairs.
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given (handles must come from this library).
#[no_mangle]
pub unsafe extern "C" fn weir_panel_stream_update_listings(
    s: *mut CPanelStream,
    values: *const f64,
    n_values: usize,
    presence: *const u8,
    lanes: usize,
    listing_lanes: *const usize,
    listing_ids: *const usize,
    n_listings: usize,
    out: *mut f64,
    n_out: usize,
) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() || (values.is_null() && n_values > 0) || (presence.is_null() && lanes > 0)
            || (out.is_null() && n_out > 0) || ((listing_lanes.is_null() || listing_ids.is_null()) && n_listings > 0) {
            return null_pointer();
        }
        let cs = unsafe { &mut *s };
        cs.mask.clear();
        cs.mask.extend(unsafe { slice(presence, lanes) }.iter().map(|&b| b != 0));
        let pairs: Vec<(usize, usize)> = unsafe { slice(listing_lanes, n_listings) }.iter().copied()
            .zip(unsafe { slice(listing_ids, n_listings) }.iter().copied()).collect();
        let r = cs.stream.update_listings(unsafe { slice(values, n_values) }, &cs.mask, &pairs,
                                          unsafe { slice_mut(out, n_out) });
        panel_status(cs, r)
    }));
    r.unwrap_or_else(|_| panicked())
}

/// Room for `n` queued events of input `input` in every lane, listing and global source, and those added later
/// (`PanelStream::reserve_events`). Returns 0, or 1 for a null handle or no such input. Allocates.
///
/// # Safety
/// `s` must be null or a live panel stream handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_panel_stream_reserve_events(s: *mut CPanelStream, input: usize, n: usize) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() {
            return null_pointer();
        }
        let cs = unsafe { &mut *s };
        let r = cs.stream.reserve_events(input, n);
        panel_status(cs, r)
    }));
    r.unwrap_or_else(|_| panicked())
}

/// Room for `n` pending actions in every lane's adjust kernel, and in lanes and listings added later (design 0020,
/// `PanelStream::reserve_actions`). Returns 0, or 1 for a null handle or `n` 0. Allocates.
///
/// # Safety
/// `s` must be null or a live panel stream handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_panel_stream_reserve_actions(s: *mut CPanelStream, n: usize) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() {
            return null_pointer();
        }
        let cs = unsafe { &mut *s };
        let r = cs.stream.reserve_actions(n);
        panel_status(cs, r)
    }));
    r.unwrap_or_else(|_| panicked())
}

/// `weir_stream_adjust_state` for lane `lane` of a panel (`PanelStream::adjust_state`).
///
/// # Safety
/// `s` must be null or a live panel stream handle from this library; `out` null or valid for `len` writes.
#[no_mangle]
pub unsafe extern "C" fn weir_panel_stream_adjust_state(s: *const CPanelStream, lane: usize, out: *mut f64,
                                                        len: usize) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() {
            return 0;
        }
        write_adjust(unsafe { &*s }.stream.adjust_state(lane), out, len)
    }));
    r.unwrap_or(0)
}

/// `weir_stream_set_adjust_memo` for lane `lane` of a panel (`PanelStream::set_adjust_memo`).
///
/// # Safety
/// `s` must be null or a live panel stream handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_panel_stream_set_adjust_memo(s: *mut CPanelStream, lane: usize, prev: f64,
                                                           exposed: f64) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() {
            return 0;
        }
        i32::from(unsafe { &mut *s }.stream.set_adjust_memo(lane, prev, exposed))
    }));
    r.unwrap_or(0)
}

/// Copy up to `cap` bytes of a stream's splits memo (design 0020 phase 3, `Stream::split_memo`) into `out`, and
/// return its length (call with `cap` 0 to size it). Weir's Python package keeps what it derives a bar's `_split`
/// from in it, so snapshots carry it; 0 for a null handle.
///
/// # Safety
/// `s` must be null or a live stream handle from this library; `out` null or valid for `cap` writes.
#[no_mangle]
pub unsafe extern "C" fn weir_stream_split_memo(s: *const CStream, out: *mut u8, cap: usize) -> usize {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() {
            return 0;
        }
        copy_memo(unsafe { &*s }.stream.split_memo(), out, cap)
    }));
    r.unwrap_or(0)
}

/// Replace a stream's splits memo with `len` bytes from `memo` (`Stream::set_split_memo`). Allocates. Returns 0, or
/// -1 for a null handle (or a null `memo` with `len` above 0).
///
/// # Safety
/// `s` must be null or a live stream handle from this library; `memo` null or valid for `len` reads.
#[no_mangle]
pub unsafe extern "C" fn weir_stream_set_split_memo(s: *mut CStream, memo: *const u8, len: usize) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() || (memo.is_null() && len > 0) {
            return -1;
        }
        let bytes = if len == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(memo, len) } };
        unsafe { &mut *s }.stream.set_split_memo(bytes);
        0
    }));
    r.unwrap_or(-1)
}

/// `weir_stream_split_memo` on a panel (`PanelStream::split_memo`).
///
/// # Safety
/// `s` must be null or a live panel stream handle from this library; `out` null or valid for `cap` writes.
#[no_mangle]
pub unsafe extern "C" fn weir_panel_stream_split_memo(s: *const CPanelStream, out: *mut u8, cap: usize) -> usize {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() {
            return 0;
        }
        copy_memo(unsafe { &*s }.stream.split_memo(), out, cap)
    }));
    r.unwrap_or(0)
}

/// `weir_stream_set_split_memo` on a panel (`PanelStream::set_split_memo`).
///
/// # Safety
/// `s` must be null or a live panel stream handle from this library; `memo` null or valid for `len` reads.
#[no_mangle]
pub unsafe extern "C" fn weir_panel_stream_set_split_memo(s: *mut CPanelStream, memo: *const u8, len: usize) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() || (memo.is_null() && len > 0) {
            return -1;
        }
        let bytes = if len == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(memo, len) } };
        unsafe { &mut *s }.stream.set_split_memo(bytes);
        0
    }));
    r.unwrap_or(-1)
}

fn copy_memo(memo: &[u8], out: *mut u8, cap: usize) -> usize {
    if !out.is_null() {
        let n = memo.len().min(cap);
        // SAFETY: the caller gave `cap` writable bytes at `out`
        unsafe { std::ptr::copy_nonoverlapping(memo.as_ptr(), out, n) };
    }
    memo.len()
}

/// `weir_stream_events_taken` on a panel (`PanelStream::taken_events`): lane `lane`'s events of a per-instrument
/// input, or a global input's (`lane` -1).
///
/// # Safety
/// `s` null or a live panel stream handle; `evs` null or valid for `cap` writes; `values` null or valid for `values_cap`.
#[no_mangle]
pub unsafe extern "C" fn weir_panel_stream_events_taken(s: *const CPanelStream, input: usize, lane: i64,
                                                        evs: *mut WeirTakenEvent, cap: usize, values: *mut f64,
                                                        values_cap: usize) -> usize {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() {
            return 0;
        }
        unsafe { copy_taken((*s).stream.taken_events(input, lane_of(lane)), evs, cap, values, values_cap) }
    }));
    r.unwrap_or(0)
}

/// The latest row end among the lanes of the last cross-section (`PanelStream::event_end`), or NaN.
///
/// # Safety
/// `s` must be null or a live panel stream handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_panel_stream_event_end(s: *const CPanelStream) -> f64 {
    if s.is_null() { f64::NAN } else { unsafe { (*s).stream.event_end() } }
}


// --- design 0038, phase 3: futures chains --------------------------------------------------------------------------

/// The number of contracts in a futures program's table, 0 for a program without a chain (or a null handle).
///
/// # Safety
/// `p` must be null or a live program handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_program_contracts(p: *const Program) -> usize {
    (!p.is_null()).then(|| unsafe { &*p }).and_then(|p| p.contracts()).map_or(0, |c| c.len())
}

/// Contract `k`'s name, as `weir_program_input_name`; `usize::MAX` for no such contract.
///
/// # Safety
/// `p` must be null or a live program handle; `buf` null or valid for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn weir_program_contract_name(p: *const Program, k: usize, buf: *mut c_char, len: usize) -> usize {
    match (!p.is_null()).then(|| unsafe { &*p }).and_then(|p| p.contracts()).and_then(|c| c.get(k)) {
        Some(name) => copy_name(name, buf, len),
        None => usize::MAX,
    }
}

/// Contract `k`'s last trade and first notice (NaN for none), µs, into `out[0..2]`. Returns 0, or 1 for no such
/// contract (or a null pointer).
///
/// # Safety
/// `p` must be null or a live program handle; `out` null or valid for 2 values.
#[no_mangle]
pub unsafe extern "C" fn weir_program_contract_dates(p: *const Program, k: usize, out: *mut f64) -> i32 {
    if p.is_null() || out.is_null() {
        return 1;
    }
    match unsafe { &*p }.contract_dates(k) {
        Some((l, f)) => {
            let o = unsafe { slice_mut(out, 2) };
            o[0] = l;
            o[1] = f;
            0
        }
        None => 1,
    }
}

/// The values of one roll in `weir_chain_run`'s and `weir_stream_chain_state`'s roll arrays.
pub const WEIR_ROLL_FIELDS: usize = 11;

fn roll_values(p: &ChainRoll, out: &mut [f64]) {
    let reason = match p.reason {
        RollReason::Rule => 0.0,
        RollReason::Backstop => 1.0,
        _ => 2.0,
    };
    let v = [p.from as f64, p.to as f64, p.factor, p.decided_row as f64, p.decided, p.known_at,
             if p.forced { 1.0 } else { 0.0 }, reason, p.carried as f64, p.filled_row as f64, p.filled];
    out[..WEIR_ROLL_FIELDS].copy_from_slice(&v);
}

/// One call's chain bars, from C arrays of `n` values each.
unsafe fn chain_bars<'a>(t: *const f64, contract: *const usize, ohlcv: *const *const f64, n: usize)
                         -> Option<ChainBars<'a>> {
    if n > 0 && (t.is_null() || contract.is_null() || ohlcv.is_null()) {
        return None;
    }
    let cols = unsafe { columns(ohlcv, if n > 0 { 5 } else { 0 }, n) }?;
    let empty: &[f64] = &[];
    let c = |j: usize| cols.get(j).copied().unwrap_or(empty);
    Some(ChainBars { t: unsafe { slice(t, n) }, contract: unsafe { slice(contract, n) }, open: c(0), high: c(1),
                     low: c(2), close: c(3), volume: c(4) })
}

/// The chain stage over a futures program's chain (design 0038, `Program::run_chain`): `n` contract bars in long
/// format (`t`, `contract`, and `ohlcv` five columns: open, high, low, close, volume), sorted by `t`, and `n_oi`
/// open-interest values (`oi_known_at`, `oi_contract`, `oi_value`; may be null when `n_oi` is 0, and are ignored
/// unless the program's rule reads open interest). Writes the stage's columns (`weir_signals::STAGE_COLUMNS`, 13
/// of them, column after column over `*rows` rows) into `columns` (room for `13 * n`), every filled roll into
/// `rolls` (`WEIR_ROLL_FIELDS` values each; room for `WEIR_ROLL_FIELDS * (contracts + 1)`), then the pending
/// roll, if any, after them, and into `counts` (6 values): rolls forced, bars deferred, bars carried, and the
/// first row of each (NaN for none). `*n_rolls` is the filled rolls, `*pending` 1 if a pending roll follows them.
/// Returns WEIR_OK, WEIR_REJECTED (`err` and `weir_last_error` say why, `detail` (may be null) the details) or
/// WEIR_PANIC.
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn weir_chain_run(
    p: *const Program, t: *const f64, contract: *const usize, ohlcv: *const *const f64, n: usize,
    oi_known_at: *const f64, oi_contract: *const usize, oi_value: *const f64, n_oi: usize,
    columns_out: *mut f64, rolls_out: *mut f64, counts: *mut f64, rows: *mut usize, n_rolls: *mut usize,
    pending: *mut i32, detail: *mut WeirTickError,
) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| -> Result<(), Option<TickError>> {
        if p.is_null() || columns_out.is_null() || rolls_out.is_null() || counts.is_null() || rows.is_null()
            || n_rolls.is_null() || pending.is_null() {
            return Err(None);
        }
        let prog = unsafe { &*p };
        let bars = unsafe { chain_bars(t, contract, ohlcv, n) }.ok_or(None)?;
        let oi = if n_oi > 0 {
            if oi_known_at.is_null() || oi_contract.is_null() || oi_value.is_null() {
                return Err(None);
            }
            Some(ChainOpenInterest { known_at: unsafe { slice(oi_known_at, n_oi) },
                                     contract: unsafe { slice(oi_contract, n_oi) },
                                     value: unsafe { slice(oi_value, n_oi) } })
        } else {
            None
        };
        let run = prog.run_chain(&bars, oi.as_ref()).map_err(Some)?;
        let nc = prog.contracts().map_or(0, |c| c.len());
        let dst = unsafe { slice_mut(columns_out, 13 * n) };
        dst[..13 * run.rows].copy_from_slice(&run.columns);
        let rolls = unsafe { slice_mut(rolls_out, WEIR_ROLL_FIELDS * (nc + 1)) };
        for (k, p) in run.rolls.iter().chain(run.pending.iter()).enumerate() {
            if let Some(dst) = rolls.get_mut(k * WEIR_ROLL_FIELDS..(k + 1) * WEIR_ROLL_FIELDS) {
                roll_values(p, dst);
            }
        }
        let f = |v: Option<u64>| v.map_or(f64::NAN, |x| x as f64);
        let cdst = unsafe { slice_mut(counts, 6) };
        cdst.copy_from_slice(&[run.forced as f64, run.deferred as f64, run.carried as f64,
                                                           f(run.first_forced), f(run.first_deferred),
                                                           f(run.first_carried)]);
        unsafe {
            rows.write(run.rows);
            n_rolls.write(run.rolls.len());
            pending.write(i32::from(run.pending.is_some()));
        }
        Ok(())
    }));
    match r {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            let msg = e.as_ref().map_or_else(|| "null pointer".to_string(), |e| e.to_string());
            if let (Some(e), false) = (&e, detail.is_null()) {
                unsafe { detail.write(WeirTickError::from(e)) };
            }
            set_last(Last::Message(msg));
            1
        }
        Err(_) => {
            set_last(Last::Static("panic during a chain run"));
            2
        }
    }
}

/// A futures program on its chain (design 0038, `Program::backtest_chain`): the chain stage, then the program on
/// its rows. The bars and open interest as for `weir_chain_run`; `out` has room for `outputs * n` values and gets
/// output `j` at row `i` at `out[j * rows + i]`, with `*rows` the rows that reached the program. Returns WEIR_OK,
/// WEIR_REJECTED (`detail`, may be null) or WEIR_PANIC.
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn weir_chain_backtest(
    p: *const Program, t: *const f64, contract: *const usize, ohlcv: *const *const f64, n: usize,
    oi_known_at: *const f64, oi_contract: *const usize, oi_value: *const f64, n_oi: usize,
    out: *mut f64, rows: *mut usize, detail: *mut WeirTickError,
) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| -> Result<(), Option<TickError>> {
        if p.is_null() || out.is_null() || rows.is_null() {
            return Err(None);
        }
        let prog = unsafe { &*p };
        let bars = unsafe { chain_bars(t, contract, ohlcv, n) }.ok_or(None)?;
        let oi = if n_oi > 0 {
            if oi_known_at.is_null() || oi_contract.is_null() || oi_value.is_null() {
                return Err(None);
            }
            Some(ChainOpenInterest { known_at: unsafe { slice(oi_known_at, n_oi) },
                                     contract: unsafe { slice(oi_contract, n_oi) },
                                     value: unsafe { slice(oi_value, n_oi) } })
        } else {
            None
        };
        let o = unsafe { slice_mut(out, prog.outputs().len() * n) };
        let (run, _) = prog.backtest_chain(&bars, oi.as_ref(), o).map_err(Some)?;
        unsafe { rows.write(run.rows) };
        Ok(())
    }));
    match r {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            let msg = e.as_ref().map_or_else(|| "null pointer".to_string(), |e| e.to_string());
            if let (Some(e), false) = (&e, detail.is_null()) {
                unsafe { detail.write(WeirTickError::from(e)) };
            }
            set_last(Last::Message(msg));
            1
        }
        Err(_) => {
            set_last(Last::Static("panic during a chain backtest"));
            2
        }
    }
}

/// The contract bars a chain row holds on the stack; more use the stream's scratch.
const CHAIN_ROW: usize = 64;

/// Live: one row of a futures program (design 0038, `Stream::update_chain`): `n` contract bars, `contracts[i]` a
/// contract's index and `bars[5 * i .. 5 * i + 5]` its open, high, low, close and volume. Writes every output to
/// `out` (`n_out` values) and `*ran` 1 if the row reached the program, 0 if not (no held or next contract bar).
/// Returns WEIR_OK, WEIR_REJECTED (nothing changed; see `weir_stream_last_error`) or WEIR_PANIC. Allocates nothing.
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given (handles must come from this library).
#[no_mangle]
pub unsafe extern "C" fn weir_stream_update_chain(s: *mut CStream, t: f64, contracts: *const usize, bars: *const f64,
                                                  n: usize, out: *mut f64, n_out: usize, ran: *mut i32) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() || ((contracts.is_null() || bars.is_null()) && n > 0) || (out.is_null() && n_out > 0)
            || ran.is_null() {
            return null_pointer();
        }
        let cs = unsafe { &mut *s };
        let mut short = [(0usize, [0.0f64; 5]); CHAIN_ROW];
        let room = CHAIN_ROW.max(cs.chain_row.len());
        if n > room {
            let e = TickError::Chain { row: None, t, reason: ChainRefusal::TooManyBars { max: room } };
            return status(cs, Err(e));
        }
        let row = if n > CHAIN_ROW { &mut cs.chain_row[..n] } else { &mut short[..n] };
        let (ks, vs) = (unsafe { slice(contracts, n) }, unsafe { slice(bars, 5 * n) });
        for i in 0..n {
            row[i].0 = ks[i];
            row[i].1.copy_from_slice(&vs[5 * i..5 * i + 5]);
        }
        let r = cs.stream.update_chain(t, row, unsafe { slice_mut(out, n_out) });
        let r = r.map(|x| unsafe { ran.write(i32::from(x)) });
        status(cs, r)
    }));
    r.unwrap_or_else(|_| panicked())
}

/// Live: an open-interest value of contract `contract` known at `known_at` µs (`Stream::open_interest`). Returns
/// WEIR_OK, WEIR_REJECTED (see `weir_stream_last_error`) or WEIR_PANIC.
///
/// # Safety
/// `s` must be null or a live stream handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_stream_open_interest(s: *mut CStream, contract: usize, known_at: f64, value: f64) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() {
            return null_pointer();
        }
        let cs = unsafe { &mut *s };
        let r = cs.stream.open_interest(contract, known_at, value);
        status(cs, r)
    }));
    r.unwrap_or_else(|_| panicked())
}

/// Live: take back the last `n` open-interest values pushed since the last row accepted
/// (`Stream::retract_open_interest`). Returns WEIR_OK, WEIR_REJECTED or WEIR_PANIC.
///
/// # Safety
/// `s` must be null or a live stream handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_stream_retract_open_interest(s: *mut CStream, n: usize) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() {
            return null_pointer();
        }
        let cs = unsafe { &mut *s };
        let r = cs.stream.retract_open_interest(n);
        status(cs, r)
    }));
    r.unwrap_or_else(|_| panicked())
}

/// Room for `bars` contract bars per row (at most 64, or the number of contracts in the program's table if
/// that is more) and `open_interest` waiting values (at most 2^20) (`Stream::reserve_chain`); WEIR_REJECTED above
/// either. Allocates.
///
/// # Safety
/// `s` must be null or a live stream handle from this library.
#[no_mangle]
pub unsafe extern "C" fn weir_stream_reserve_chain(s: *mut CStream, bars: usize, open_interest: usize) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() {
            return null_pointer();
        }
        let cs = unsafe { &mut *s };
        let r = cs.stream.reserve_chain(bars, open_interest);
        if r.is_ok() {
            cs.chain_row = vec![(0, [0.0; 5]); if bars > CHAIN_ROW { bars } else { 0 }];
        }
        status(cs, r)
    }));
    r.unwrap_or_else(|_| panicked())
}

/// A futures stream's chain after its last row: the stage's 13 columns for the last row that reached the program
/// into `row` (NaN before the first), the pending roll into `pending_roll` and the last roll filled into
/// `last_roll` (`WEIR_ROLL_FIELDS` values each), and into `counts` (8 values): rolls forced, bars deferred, bars
/// carried, the contract held (NaN before the first row), the last row accepted (µs, NaN before the first), a
/// strategy's position after the last row that reached the program (NaN otherwise), the open-interest values
/// waiting and the room for them (`weir_stream_reserve_chain`). Returns a bit mask: 1 a pending roll, 2 a roll
/// filled, 4 filled on the last row; -1 for a stream without a chain or a null pointer.
///
/// # Safety
/// Pointer arguments must be null or valid for the sizes given.
#[no_mangle]
pub unsafe extern "C" fn weir_stream_chain_state(s: *const CStream, row: *mut f64, pending_roll: *mut f64,
                                                 last_roll: *mut f64, counts: *mut f64) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() || row.is_null() || pending_roll.is_null() || last_roll.is_null() || counts.is_null() {
            return -1;
        }
        let st = &unsafe { &*s }.stream;
        let Some(c) = st.chain_counts() else { return -1 };
        let mut mask = 0;
        let r = unsafe { slice_mut(row, 13) };
        match st.chain_row() {
            Some(v) => r.copy_from_slice(v),
            None => r.iter_mut().for_each(|x| *x = f64::NAN),
        }
        let pr = unsafe { slice_mut(pending_roll, WEIR_ROLL_FIELDS) };
        pr.iter_mut().for_each(|x| *x = f64::NAN);
        if let Some(p) = st.pending_roll() {
            roll_values(&p, pr);
            mask |= 1;
        }
        let lr = unsafe { slice_mut(last_roll, WEIR_ROLL_FIELDS) };
        lr.iter_mut().for_each(|x| *x = f64::NAN);
        if let Some((p, now)) = st.last_roll() {
            roll_values(&p, lr);
            mask |= 2 | if now { 4 } else { 0 };
        }
        let held = st.held_contract().map_or(f64::NAN, |k| k as f64);
        let l = st.chain_live_state().unwrap_or([f64::NAN; 4]);
        let cdst = unsafe { slice_mut(counts, 8) };
        cdst.copy_from_slice(&[c[0] as f64, c[1] as f64, c[2] as f64, held, l[0], l[1], l[2], l[3]]);
        mask
    }));
    r.unwrap_or(-1)
}

#[cfg(test)]
mod boundary_tests;
