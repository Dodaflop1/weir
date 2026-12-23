//! The C boundary itself: every function given a null handle or a null pointer says so (its documented value, and
//! "null pointer" for `weir_last_error`), and a panic in the engine comes back as status 2. `tests/c/smoke.c` checks
//! what the functions compute.

use std::ffi::{CStr, CString};
use std::ptr::{null, null_mut};

use super::*;

const NAN: f64 = f64::NAN;

fn last_error() -> String {
    unsafe { CStr::from_ptr(weir_last_error()) }.to_str().unwrap().to_string()
}

/// `weir_version` is this crate's version, set by hand beside `weir-signals`' at each release: they must agree.
#[test]
fn the_version_is_the_engines() {
    let manifest = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../engine/Cargo.toml")).unwrap();
    let engine = manifest.lines().find_map(|l| l.strip_prefix("version = \"")?.strip_suffix('"'));
    let version = unsafe { CStr::from_ptr(weir_version()) }.to_str().unwrap();
    assert_eq!(Some(version), engine, "weir_version() against `version` in engine/Cargo.toml");
}

/// A rejected call: status 1 and "null pointer". The error before it is another one, so each call sets its own.
fn refused(what: &str, call: impl FnOnce() -> i32) {
    set_last(Last::Static("an earlier error"));
    assert_eq!((call(), last_error().as_str()), (1, "null pointer"), "{what}");
}

/// `p`, or null when it is the pointer left out.
fn unless<T>(missing: bool, p: *const T) -> *const T {
    if missing { null() } else { p }
}

/// A program handle for a golden file.
fn golden(name: &str) -> *mut Program {
    let path = format!("{}/../tests/golden/{name}.weir-ir", env!("CARGO_MANIFEST_DIR"));
    let p = unsafe { weir_program_load(CString::new(path).unwrap().as_ptr()) };
    assert!(!p.is_null(), "{name}: {}", last_error());
    p
}

#[test]
fn null_programs_are_refused() {
    unsafe {
        let mut text = [1 as c_char; 32];
        for (what, p) in [("compile", weir_compile(null(), text.as_mut_ptr(), text.len())),
                          ("from_ir", weir_program_from_ir(null())), ("load", weir_program_load(null()))] {
            assert!(p.is_null(), "{what}");
            assert_eq!(last_error(), "null pointer", "{what}");
        }
        assert_eq!(CStr::from_ptr(text.as_ptr()).to_str(), Ok("null pointer"));
        let ir = CString::new("weir-ir 1\ninputs 1\nnodes 1\ninput 0 1 0.0\noutput 0\n").unwrap();
        assert!(weir_compile_with_time_inputs(ir.as_ptr(), null(), 1, null_mut(), 0).is_null());
        assert_eq!(last_error(), "null pointer");

        assert_eq!(weir_program_input_name(null(), 0, null_mut(), 0), usize::MAX);
        assert_eq!(weir_program_output_name(null(), 0, null_mut(), 0), usize::MAX);
        assert_eq!(weir_program_contract_name(null(), 0, null_mut(), 0), usize::MAX);
        assert_eq!(weir_program_input_is_time(null(), 0), -1);
        assert_eq!((weir_program_fingerprint(null()), weir_program_ir_version(null())), (0, 0));
        assert_eq!((weir_program_inputs(null()), weir_program_outputs(null())), (0, 0));
        assert_eq!((weir_program_event_inputs(null()), weir_program_contracts(null())), (0, 0));
        assert_eq!(weir_program_event_input_name(null(), 0, null_mut(), 0), 0);
        let mut info = WeirEventInfo::default();
        refused("event_info", || weir_program_event_info(null(), 0, &mut info));
        assert_eq!(weir_program_contract_dates(null(), 0, [0.0; 2].as_mut_ptr()), 1);
        assert!(weir_stream_new(null()).is_null() && weir_panel_stream_new(null()).is_null());
        weir_program_free(null_mut());
        weir_stream_free(null_mut());
        weir_panel_stream_free(null_mut());
    }
}

#[test]
fn null_streams_are_refused() {
    unsafe {
        let s: *mut CStream = null_mut();
        let (v, mut o, mut n, mut ran) = ([1.0; 8], [7.0; 32], 0usize, 7);
        refused("update_checked", || weir_stream_update_checked(s, v.as_ptr(), 1, o.as_mut_ptr()));
        refused("update_into", || weir_stream_update_into(s, v.as_ptr(), 1, o.as_mut_ptr(), 1));
        refused("feed", || weir_stream_feed(s, null(), 0, 0, null_mut()));
        refused("warmup", || weir_stream_warmup(s, null(), 0, 0));
        refused("reserve_time_windows", || weir_stream_reserve_time_windows(s, 1));
        refused("snapshot", || weir_stream_snapshot(s, null_mut(), 0, &mut n));
        refused("push_event", || weir_stream_push_event(s, 0, 1.0, v.as_ptr(), 1, NAN, null_mut(), null_mut()));
        refused("push_event_raw", || weir_stream_push_event_raw(s, 0, 1.0, v.as_ptr(), 1, 1, null_mut(), null_mut()));
        refused("reserve_events", || weir_stream_reserve_events(s, 0, 1));
        refused("reserve_actions", || weir_stream_reserve_actions(s, 1));
        refused("update_chain", || weir_stream_update_chain(s, 1.0, null(), null(), 0, null_mut(), 0, &mut ran));
        refused("open_interest", || weir_stream_open_interest(s, 0, 1.0, 1.0));
        refused("retract_open_interest", || weir_stream_retract_open_interest(s, 0));
        refused("reserve_chain", || weir_stream_reserve_chain(s, 4, 64));
        assert!(weir_stream_update(s, v.as_ptr(), 1).is_nan() && weir_stream_event_end(s).is_nan());
        assert_eq!((weir_stream_ticks(s), weir_stream_overflowed(s)), (0, 0));
        assert_eq!(weir_stream_last_error(s, null_mut(), null_mut(), 0), 0);
        assert_eq!(weir_stream_adjust_state(s, o.as_mut_ptr(), 8), 0);
        assert_eq!(weir_stream_set_adjust_memo(s, 1.0, 1.0), 0);
        assert_eq!(weir_stream_events_taken(s, 0, null_mut(), 0, null_mut(), 0), 0);
        assert_eq!((weir_stream_split_memo(s, null_mut(), 0), weir_stream_set_split_memo(s, null(), 0)), (0, -1));
        let o = o.as_mut_ptr();
        assert_eq!(weir_stream_chain_state(s, o, o.add(13), o.add(24), o), -1);
        assert_eq!((*o, n, ran), (7.0, 0, 7), "a refused call wrote something");
    }
}

#[test]
fn null_panel_streams_are_refused() {
    unsafe {
        let s: *mut CPanelStream = null_mut();
        let (v, mut o, mut n) = ([1.0; 8], [7.0; 8], 0usize);
        refused("update", || weir_stream_update_panel(s, null(), 0, null(), 0, null_mut(), 0));
        refused("update_listings", || {
            weir_panel_stream_update_listings(s, null(), 0, null(), 0, null(), null(), 0, null_mut(), 0)
        });
        refused("reserve_lanes", || weir_panel_stream_reserve_lanes(s, 1));
        refused("reserve_time_windows", || weir_panel_stream_reserve_time_windows(s, 1));
        refused("snapshot", || weir_panel_stream_snapshot(s, null_mut(), 0, &mut n));
        refused("push_event", || {
            weir_panel_stream_push_event(s, 0, 0, 1.0, v.as_ptr(), 1, NAN, null_mut(), null_mut())
        });
        refused("push_event_raw", || {
            weir_panel_stream_push_event_raw(s, 0, 0, 1.0, v.as_ptr(), 1, 1, null_mut(), null_mut())
        });
        refused("push_listing", || {
            weir_panel_stream_push_listing(s, 0, 0, 1.0, v.as_ptr(), 1, 0, 1, null_mut(), null_mut())
        });
        refused("drop_listing", || weir_panel_stream_drop_listing(s, 0));
        refused("reserve_events", || weir_panel_stream_reserve_events(s, 0, 1));
        refused("reserve_actions", || weir_panel_stream_reserve_actions(s, 1));
        assert!(weir_panel_stream_event_end(s).is_nan());
        assert_eq!((weir_panel_stream_lanes(s), weir_panel_stream_listings(s)), (0, 0));
        assert_eq!(weir_panel_stream_overflowed(s), 0);
        assert_eq!(weir_panel_stream_last_error(s, null_mut(), null_mut(), 0), 0);
        assert_eq!(weir_panel_stream_adjust_state(s, 0, o.as_mut_ptr(), 8), 0);
        assert_eq!(weir_panel_stream_set_adjust_memo(s, 0, 1.0, 1.0), 0);
        assert_eq!(weir_panel_stream_events_taken(s, 0, 0, null_mut(), 0, null_mut(), 0), 0);
        assert_eq!(weir_panel_stream_split_memo(s, null_mut(), 0), 0);
        assert_eq!(weir_panel_stream_set_split_memo(s, null(), 0), -1);
        assert_eq!((o[0], n), (7.0, 0), "a refused call wrote something");
    }
}

/// A live stream and null data: refused before anything is read or written, and nothing changes.
#[test]
fn null_data_for_a_live_stream_is_refused() {
    unsafe {
        let p = golden("v17_events");
        let (s, ps) = (weir_stream_new(p), weir_panel_stream_new(p));
        let (n_in, n_out) = (weir_program_inputs(p), weir_program_outputs(p));
        let v = vec![1.7e15; n_in];
        let mut o = vec![7.0; n_out];
        let before = ((*s).stream.snapshot(), (*ps).stream.snapshot());
        let no_cols: Vec<*const f64> = vec![null(); n_in];
        refused("update_checked: values", || weir_stream_update_checked(s, null(), n_in, o.as_mut_ptr()));
        refused("update_checked: out", || weir_stream_update_checked(s, v.as_ptr(), n_in, null_mut()));
        refused("update_into: values", || weir_stream_update_into(s, null(), n_in, o.as_mut_ptr(), n_out));
        refused("update_into: out", || weir_stream_update_into(s, v.as_ptr(), n_in, null_mut(), n_out));
        let cols: Vec<*const f64> = v.iter().map(|x| x as *const f64).collect();
        refused("feed: out", || weir_stream_feed(s, cols.as_ptr(), n_in, 1, null_mut()));
        refused("feed: cols", || weir_stream_feed(s, null(), n_in, 1, o.as_mut_ptr()));
        refused("feed: a column", || weir_stream_feed(s, no_cols.as_ptr(), n_in, 1, o.as_mut_ptr()));
        refused("warmup: cols", || weir_stream_warmup(s, null(), n_in, 1));
        refused("warmup: a column", || weir_stream_warmup(s, no_cols.as_ptr(), n_in, 1));
        refused("snapshot: len", || weir_stream_snapshot(s, null_mut(), 0, null_mut()));
        refused("push_event", || weir_stream_push_event(s, 0, 1.0, null(), 4, NAN, null_mut(), null_mut()));
        refused("push_event_raw", || weir_stream_push_event_raw(s, 0, 1.0, null(), 6, 1, null_mut(), null_mut()));
        assert_eq!(weir_stream_set_split_memo(s, null(), 1), -1);

        let on = [1u8];
        let lane = [0usize];
        refused("panel: values", || weir_stream_update_panel(ps, null(), n_in, on.as_ptr(), 1, o.as_mut_ptr(), n_out));
        refused("panel: presence", || weir_stream_update_panel(ps, v.as_ptr(), n_in, null(), 1, o.as_mut_ptr(), n_out));
        refused("panel: out", || weir_stream_update_panel(ps, v.as_ptr(), n_in, on.as_ptr(), 1, null_mut(), n_out));
        for missing in 0..5 {
            refused(&format!("update_listings: pointer {missing}"), || {
                weir_panel_stream_update_listings(
                    ps, unless(missing == 0, v.as_ptr()), n_in, unless(missing == 1, on.as_ptr()), 1,
                    unless(missing == 2, lane.as_ptr()), unless(missing == 3, lane.as_ptr()), 1,
                    if missing == 4 { null_mut() } else { o.as_mut_ptr() }, n_out)
            });
        }
        refused("panel snapshot: len", || weir_panel_stream_snapshot(ps, null_mut(), 0, null_mut()));
        refused("panel push", || {
            weir_panel_stream_push_event(ps, 0, 0, 1.0, null(), 4, NAN, null_mut(), null_mut())
        });
        refused("panel push raw", || {
            weir_panel_stream_push_event_raw(ps, 0, 0, 1.0, null(), 6, 1, null_mut(), null_mut())
        });
        refused("panel listing", || {
            weir_panel_stream_push_listing(ps, 0, 0, 1.0, null(), 4, 0, 1, null_mut(), null_mut())
        });
        assert_eq!(weir_panel_stream_set_split_memo(ps, null(), 1), -1);

        assert!(((*s).stream.snapshot(), (*ps).stream.snapshot()) == before, "a refused call changed a stream");
        assert!(o.iter().all(|&x| x == 7.0), "a refused call wrote an output");
        weir_stream_free(s);
        weir_panel_stream_free(ps);
        weir_program_free(p);
    }
}

/// The batch runs: a null program, output, column, index or event table is status 1, with the message in `err` too.
#[test]
fn null_batch_arguments_are_refused() {
    unsafe {
        let p = golden("v17_events");
        let n_in = weir_program_inputs(p);
        let mut o = vec![7.0; 256];
        let out = o.as_mut_ptr();
        let col = [1.7e15];
        let cols = vec![col.as_ptr(); n_in];
        let no_cols: Vec<*const f64> = vec![null(); n_in];
        let mut buf = [0 as c_char; 64];
        let err = buf.as_mut_ptr();
        let check = |what: &str, want: &str, status: i32| {
            assert_eq!((status, last_error().as_str()), (1, want), "{what}");
            assert_eq!(CStr::from_ptr(err).to_str(), Ok(want), "{what}");
            weir_program_from_ir(CString::new("another error").unwrap().as_ptr());
            err.write(0);
        };
        let (c, nc) = (cols.as_ptr(), no_cols.as_ptr());
        check("batch: program", "null pointer", weir_batch(null(), c, n_in, 1, out, err, 64));
        check("batch: out", "null pointer", weir_batch(p, c, n_in, 1, null_mut(), err, 64));
        assert_eq!(weir_batch(p, c, n_in, 1, null_mut(), null_mut(), 64), 1, "no `err` to write to");
        check("batch: a column", "null column", weir_batch(p, nc, n_in, 1, out, err, 64));
        let on = [1u8];
        let panel = |p, on, out| weir_panel_batch(p, c, n_in, on, 1, 1, out, err, 64, null_mut());
        check("panel: program", "null pointer", panel(null(), on.as_ptr(), out));
        check("panel: presence", "null pointer", panel(p, null(), out));
        check("panel: out", "null pointer", panel(p, on.as_ptr(), null_mut()));
        let at = [0usize];
        let long = |p, row, lane, out| weir_panel_batch_long(p, c, n_in, row, lane, 1, 1, 1, out, err, 64, null_mut());
        check("long: program", "null pointer", long(null(), at.as_ptr(), at.as_ptr(), out));
        check("long: row", "null pointer", long(p, null(), at.as_ptr(), out));
        check("long: lane", "null pointer", long(p, at.as_ptr(), null(), out));
        check("long: out", "null pointer", long(p, at.as_ptr(), at.as_ptr(), null_mut()));

        for (missing, what) in ["program", "row", "lane", "outputs", "out"].iter().enumerate() {
            let status = weir_panel_batch_long_outputs(
                unless(missing == 0, p), c, n_in, unless(missing == 1, at.as_ptr()), unless(missing == 2, at.as_ptr()), 1,
                1, 1, unless(missing == 3, at.as_ptr()), 1, if missing == 4 { null_mut() } else { out }, err, 64,
                null_mut());
            check(&format!("long outputs: {what}"), "null pointer", status);
        }

        let mut made = 7usize;
        for (missing, what) in ["program", "row", "lane", "out", "fills", "n_fills"].iter().enumerate() {
            let status = weir_panel_batch_long_absent_fills(
                unless(missing == 0, p), c, n_in, unless(missing == 1, at.as_ptr()), unless(missing == 2, at.as_ptr()), 1,
                1, 1, null(), 0, null(), 0, 8, if missing == 3 { null_mut() } else { out }, null_mut(),
                usize::from(missing == 4), if missing == 5 { null_mut() } else { &mut made }, err, 64, null_mut());
            check(&format!("absent fills: {what}"), "null pointer", status);
        }
        assert_eq!(made, 7); // a rejected call writes no count

        let events = |p, tables, out| weir_batch_events(p, c, n_in, 1, tables, 1, out, err, 64, null_mut());
        let table = |known_at, fields| WeirEventTable { known_at, len: 1, fields, n_fields: 2, period: null(),
                                                      revision: null(), lane: null() };
        let (good, no_times, no_fields) = (table(col.as_ptr(), c), table(null(), c), table(col.as_ptr(), null()));
        check("events: program", "null pointer", events(null(), &good, out));
        check("events: tables", "null pointer", events(p, null(), out));
        check("events: known_at", "null pointer", events(p, &no_times, out));
        check("events: fields", "null column", events(p, &no_fields, out));
        check("events: out", "null pointer", events(p, &good, null_mut()));
        let long_events = |p, row, lane, tables, out| {
            weir_panel_batch_long_events(p, c, n_in, row, lane, 1, 1, 1, tables, 1, null(), 0, out, err, 64,
                                         null_mut())
        };
        check("long events: program", "null pointer", long_events(null(), at.as_ptr(), at.as_ptr(), &good, out));
        check("long events: row", "null pointer", long_events(p, null(), at.as_ptr(), &good, out));
        check("long events: lane", "null pointer", long_events(p, at.as_ptr(), null(), &good, out));
        check("long events: tables", "null pointer", long_events(p, at.as_ptr(), at.as_ptr(), null(), out));
        check("long events: out", "null pointer", long_events(p, at.as_ptr(), at.as_ptr(), &good, null_mut()));

        refused("event_info: info", || weir_program_event_info(p, 0, null_mut()));
        assert!(o.iter().all(|&x| x == 7.0), "a refused call wrote an output");
        weir_program_free(p);
    }
}

/// A futures chain's functions, each pointer null in turn: none is read or written.
#[test]
fn null_chain_arguments_are_refused() {
    unsafe {
        let p = golden("v26_futures_legs");
        let (n_out, s) = (weir_program_outputs(p), weir_stream_new(p));
        let (at, v, bar) = ([0usize], [1.7e15], [1.0; 5]);
        let ohlcv = [v.as_ptr(); 5];
        let (mut o, mut rows, mut n_rolls, mut flag) = (vec![7.0; 256], 7usize, 7usize, 7);
        let mut detail = WeirTickError::default();
        for i in 0..13 {
            let m = |k: usize| i == k;
            let (out, z) = (o.as_mut_ptr(), null_mut());
            refused(&format!("chain_run: pointer {i}"), || {
                weir_chain_run(unless(m(0), p), unless(m(1), v.as_ptr()), unless(m(2), at.as_ptr()),
                               unless(m(3), ohlcv.as_ptr()), 1, unless(m(4), v.as_ptr()), unless(m(5), at.as_ptr()),
                               unless(m(6), v.as_ptr()), 1, if m(7) { z } else { out }, if m(8) { z } else { out },
                               if m(9) { z } else { out }, if m(10) { null_mut() } else { &mut rows },
                               if m(11) { null_mut() } else { &mut n_rolls }, if m(12) { null_mut() } else { &mut flag },
                               &mut detail)
            });
        }
        for i in 0..9 {
            let m = |k: usize| i == k;
            refused(&format!("chain_backtest: pointer {i}"), || {
                weir_chain_backtest(unless(m(0), p), unless(m(1), v.as_ptr()), unless(m(2), at.as_ptr()),
                                    unless(m(3), ohlcv.as_ptr()), 1, unless(m(4), v.as_ptr()), unless(m(5), at.as_ptr()),
                                    unless(m(6), v.as_ptr()), 1, if m(7) { null_mut() } else { o.as_mut_ptr() },
                                    if m(8) { null_mut() } else { &mut rows }, &mut detail)
            });
        }
        let before = (*s).stream.snapshot();
        for i in 0..4 {
            let m = |k: usize| i == k;
            refused(&format!("update_chain: pointer {i}"), || {
                weir_stream_update_chain(s, 1.7e15, unless(m(0), at.as_ptr()), unless(m(1), bar.as_ptr()), 1,
                                         if m(2) { null_mut() } else { o.as_mut_ptr() }, n_out,
                                         if m(3) { null_mut() } else { &mut flag })
            });
            let q = |k: usize| if m(k) { null_mut() } else { o.as_ptr().add(16 * k).cast_mut() };
            assert_eq!(weir_stream_chain_state(s, q(0), q(1), q(2), q(3)), -1, "chain_state: pointer {i}");
        }
        assert_eq!(weir_program_contract_dates(p, 0, null_mut()), 1);
        assert_eq!((rows, n_rolls, flag, detail.kind), (7, 7, 7, 0), "a refused call wrote something");
        assert!(o.iter().all(|&x| x == 7.0), "a refused call wrote an output");
        assert!((*s).stream.snapshot() == before, "a refused call changed the stream");

        // a chain the engine refuses, without a `detail` to write to
        let off = [9usize];
        let run = weir_chain_run(p, v.as_ptr(), off.as_ptr(), ohlcv.as_ptr(), 1, null(), null(), null(), 0, o.as_mut_ptr(),
                                 o.as_mut_ptr(), o.as_mut_ptr(), &mut rows, &mut n_rolls, &mut flag, null_mut());
        assert_eq!(run, 1);
        assert!(last_error().contains("contract 9 isn't in the contract table"), "{}", last_error());
        let backtest = weir_chain_backtest(p, v.as_ptr(), off.as_ptr(), ohlcv.as_ptr(), 1, null(), null(), null(), 0,
                                           o.as_mut_ptr(), &mut rows, null_mut());
        assert_eq!(backtest, 1);
        weir_stream_free(s);
        weir_program_free(p);
    }
}

#[test]
fn null_snapshots_are_refused() {
    unsafe {
        let p = golden("v17_events");
        let byte = [0u8];
        for (what, p, bytes) in [("program", null(), byte.as_ptr()), ("bytes", p as *const Program, null())] {
            for panel in [false, true] {
                set_last(Last::Static("an earlier error"));
                let mut e = WeirSnapshotError { kind: 9, ..Default::default() };
                let refused = if panel { weir_panel_stream_restore(p, bytes, 1, &mut e).is_null() }
                              else { weir_stream_restore(p, bytes, 1, &mut e).is_null() };
                assert!(refused && e.kind == 0, "{what}");
                assert_eq!(last_error(), "null pointer", "{what}");
            }
        }
        weir_program_free(p);
    }
}

/// A panic inside the engine is status 2, not an unwind into the caller, and the handle still works. The one panic a
/// caller can cause is the standard library's, for a reserve no address space could hold.
#[test]
fn a_panic_is_status_2() {
    unsafe {
        let p = golden("v17_events");
        let (s, ps) = (weir_stream_new(p), weir_panel_stream_new(p));
        let caught = |what: &str, call: &dyn Fn() -> i32| {
            set_last(Last::None);
            assert_eq!((call(), last_error().as_str()), (2, "panic in the engine"), "{what}");
        };
        caught("events", &|| weir_stream_reserve_events(s, 0, usize::MAX));
        caught("time windows", &|| weir_stream_reserve_time_windows(s, usize::MAX));
        caught("lanes", &|| weir_panel_stream_reserve_lanes(ps, usize::MAX));
        let values = [1.7e15, 1.0];
        let mut out = vec![7.0; weir_program_outputs(p)];
        assert_eq!(weir_stream_update_into(s, values.as_ptr(), 2, out.as_mut_ptr(), out.len()), 0, "{}", last_error());
        assert_eq!((weir_stream_ticks(s), weir_panel_stream_lanes(ps)), (1, 0));
        weir_stream_free(s);
        weir_panel_stream_free(ps);
        weir_program_free(p);
    }
}

/// LUC-160: a table of more than 64 contracts may reserve room for a bar of each, and the call takes such a row.
#[test]
fn a_chain_row_of_more_than_64_bars() {
    const N: usize = 100;
    let path = format!("{}/../tests/golden/v26_futures_legs.weir-ir", env!("CARGO_MANIFEST_DIR"));
    let mut wide = String::new();
    for line in std::fs::read_to_string(path).unwrap().lines() {
        match line.strip_prefix("chain ").and_then(|l| l.rsplit_once(' ')) {
            Some((head, _)) => wide.push_str(&format!("chain {head} {N}\n")),
            None => wide.push_str(&format!("{line}\n")),
        }
        if line.starts_with("contract 1 ") {
            for k in 2..N as u64 {
                let at = 1_805_463_000_000_000 + k * 3_600_000_000;
                wide.push_str(&format!("contract {k} X{k} {at} nan {} {}\n", at - 72_000_000_000, at - 720_000_000_000));
            }
        }
    }
    unsafe {
        let p = weir_program_from_ir(CString::new(wide).unwrap().as_ptr());
        assert!(!p.is_null(), "{}", last_error());
        let s = weir_stream_new(p);
        let ks: Vec<usize> = (0..N).collect();
        let bars: Vec<f64> = (0..N).flat_map(|_| [21_000.0, 21_001.0, 20_999.0, 21_000.0, 1.0]).collect();
        let mut out = vec![0.0; weir_program_outputs(p)];
        let mut ran = 7;
        let t = 1_796_000_000_000_000.0;
        let mut row = |t, n| {
            let status = weir_stream_update_chain(s, t, ks.as_ptr(), bars.as_ptr(), n, out.as_mut_ptr(), out.len(), &mut ran);
            (status, ran)
        };
        assert_eq!(row(t, N), (1, 7), "before the room is reserved");
        assert_eq!(weir_stream_reserve_chain(s, N + 1, 64), 1, "more bars than contracts");
        assert_eq!(weir_stream_reserve_chain(s, N, 64), 0);
        assert_eq!(row(t, N), (0, 1));
        assert_eq!(weir_stream_reserve_chain(s, 64, 64), 0);
        assert_eq!(row(t + 3_600_000_000.0, N), (1, 1), "after the room is given back");
        assert_eq!(row(t + 3_600_000_000.0, 64), (0, 1));
        weir_stream_free(s);
        weir_program_free(p);
    }
}
