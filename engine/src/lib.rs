//! Weir execution engine with a small C ABI (loaded from Python via ctypes).
//!
//! No dependencies. Every entry point catches panics so nothing unwinds across
//! the FFI boundary.

pub mod kernels;
pub mod program;

use program::{Program, Stream};
use std::ffi::{c_char, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};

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

/// Compile IR text. Returns a program handle, or null with a message in `err`.
#[no_mangle]
pub extern "C" fn weir_compile(ir: *const c_char, err: *mut c_char, err_len: usize) -> *mut Program {
    let r = catch_unwind(|| {
        if ir.is_null() {
            return Err("null IR".to_string());
        }
        let text = unsafe { CStr::from_ptr(ir) }.to_str().map_err(|e| e.to_string())?;
        Program::parse(text)
    });
    match r {
        Ok(Ok(p)) => Box::into_raw(Box::new(p)),
        Ok(Err(e)) => {
            write_err(err, err_len, &e);
            std::ptr::null_mut()
        }
        Err(_) => {
            write_err(err, err_len, "panic while compiling IR");
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn weir_program_free(p: *mut Program) {
    if !p.is_null() {
        unsafe { drop(Box::from_raw(p)) };
    }
}

#[no_mangle]
pub extern "C" fn weir_program_inputs(p: *const Program) -> usize {
    if p.is_null() {
        return 0;
    }
    unsafe { (*p).n_inputs }
}

/// Backtest: run over `len` rows. `cols` points to `n_cols` column pointers.
/// Returns 0 on success, non-zero with a message in `err` on failure.
#[no_mangle]
pub extern "C" fn weir_batch(
    p: *const Program,
    cols: *const *const f64,
    n_cols: usize,
    len: usize,
    out: *mut f64,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if p.is_null() || (out.is_null() && len > 0) || (cols.is_null() && n_cols > 0) {
            return Err("null pointer".to_string());
        }
        let prog = unsafe { &*p };
        let ptrs = if n_cols == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(cols, n_cols) } };
        let mut inputs: Vec<&[f64]> = Vec::with_capacity(n_cols);
        for &c in ptrs {
            if c.is_null() && len > 0 {
                return Err("null column".to_string());
            }
            inputs.push(if len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(c, len) } });
        }
        let out = if len == 0 { &mut [][..] } else { unsafe { std::slice::from_raw_parts_mut(out, len) } };
        prog.batch(&inputs, out)
    }));
    match r {
        Ok(Ok(())) => 0,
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

#[no_mangle]
pub extern "C" fn weir_stream_new(p: *const Program) -> *mut Stream {
    if p.is_null() {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(unsafe { &*p }.stream()))
}

#[no_mangle]
pub extern "C" fn weir_stream_free(s: *mut Stream) {
    if !s.is_null() {
        unsafe { drop(Box::from_raw(s)) };
    }
}

/// Live: feed one tick of `n` input values; returns the signal value.
#[no_mangle]
pub extern "C" fn weir_stream_update(s: *mut Stream, values: *const f64, n: usize) -> f64 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() || (values.is_null() && n > 0) {
            return f64::NAN;
        }
        let st = unsafe { &mut *s };
        if n != st.n_inputs {
            return f64::NAN;
        }
        let vals = if n == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(values, n) } };
        st.update(vals)
    }));
    r.unwrap_or(f64::NAN)
}

/// Feed `len` ticks through the live (row) schedule; outputs go to `out`.
#[no_mangle]
pub extern "C" fn weir_stream_feed(s: *mut Stream, cols: *const *const f64, n_cols: usize, len: usize, out: *mut f64) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() || (len > 0 && (out.is_null() || (cols.is_null() && n_cols > 0))) {
            return 1;
        }
        let st = unsafe { &mut *s };
        if n_cols != st.n_inputs {
            return 1;
        }
        let ptrs = if n_cols == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(cols, n_cols) } };
        let mut row = vec![0.0f64; n_cols];
        for t in 0..len {
            for (j, &c) in ptrs.iter().enumerate() {
                row[j] = unsafe { *c.add(t) };
            }
            unsafe { *out.add(t) = st.update(&row) };
        }
        0
    }));
    r.unwrap_or(2)
}
