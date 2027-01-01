//! The tick path doesn't allocate (design 0006, D6 and §6).
//!
//! This test binary installs a counting global allocator. Counting is armed,
//! and counted, per thread, only around the calls under test, so the harness's own
//! allocations (and other tests running on other threads) don't count.
//!
//! - Random programs of every kind (scans, time windows, fixed point, the
//!   broker, strategies, `cs_*` ops, panel strategies, portfolios) and every golden
//!   program: build the stream, reserve the time windows, warm up, then
//!   10,000 `update_into` / `update` calls on awkward data (NaN, ±inf, ±0,
//!   subnormals, `f64::MAX`, any bits) allocate nothing. Panels too, through
//!   `PanelStream::update` once every lane exists.
//! - Rejected calls (wrong input or output counts, a backwards or NaN
//!   timestamp, too few lanes) allocate nothing and leave the state
//!   unchanged: the next outputs equal an untouched clone's, bit for bit.
//! - The documented exceptions: an unreserved time window allocates only
//!   on a tick where it holds more points than it ever has before; a count
//!   window longer than 4,096 ticks allocates only during its first `n`
//!   steps (LUC-107), for every count-window kernel, and never after them,
//!   in a clone, or in a stream restored from a snapshot taken during or
//!   after them. Loading a program with windows of 999,999,999 ticks reserves
//!   kilobytes, not gigabytes. `valuewhen` (design 0040) fills its ring on
//!   the ticks its condition is true, which may come at any time, so its ring
//!   (at most 65,536 values) is reserved whole at load: it never allocates on
//!   a tick, however sparse its condition.
//! - Snapshots: `snapshot_len` and `snapshot_into` a big-enough buffer
//!   allocate nothing (`restore` may), for streams and panels.
//! - A live portfolio (design 0015, D13) that trades, on the golden panels
//!   `v9_portfolio`, `v9_portfolio_lots` and `v11_portfolio_ticks` (lots, a
//!   minimum notional, a tick grid): with its lanes reserved, only a cross-section where an
//!   instrument lists allocates (that lane's kernel state, the documented
//!   exception), and snapshots and a restored stream allocate nothing; a
//!   long/short book that busts and liquidates, `PanelStream::portfolio_orders`
//!   included, allocates nothing either.
//! - Event inputs (design 0023, D11), on the golden programs `v17_events`
//!   and `v17_events_panel`: with the queues and windows reserved, 10,000
//!   rows with events of every kind pushed between them (ties, bursts, late
//!   events, revisions, a global input and per-instrument ones), the events
//!   taken read back, and snapshots, allocate nothing; a push to a full queue
//!   is rejected without allocating or changing anything.
//! - Adjusted prices (design 0020, phase 2), on the golden programs
//!   `v18_adjusted` and `v18_adjusted_panel`: with the queues and the adjust
//!   kernels reserved, 10,000 rows with splits, rolls and dividends pushed
//!   between them (on time, late, due on their own row and hours later), and
//!   snapshots, allocate nothing; a row over the kernel's capacity is rejected
//!   without allocating or changing anything.

// Not in the published crate, so not bound by its `rust-version` (Cargo.toml).
#![allow(clippy::incompatible_msrv)]

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use common::{golden_files, long_windows, random_program, random_rows, Rng, KINDS};
use weir_signals::{PanelStream, Program, Stream, TickError};

struct Counting;

thread_local! {
    // both per thread, so tests running on other threads never count here
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
    // the bytes asked for (a reallocation counts its new size)
    static BYTES: Cell<u64> = const { Cell::new(0) };
}

fn count(size: usize) {
    // `try_with`: the allocator can run while thread-locals are torn down
    if ARMED.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
        let _ = BYTES.try_with(|n| n.set(n.get() + size as u64));
    }
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// How many allocations `f` makes on this thread.
fn allocations<R>(f: impl FnOnce() -> R) -> (R, u64) {
    let before = ALLOCATIONS.with(Cell::get);
    ARMED.with(|a| a.set(true));
    let r = f();
    ARMED.with(|a| a.set(false));
    (r, ALLOCATIONS.with(Cell::get) - before)
}

/// How many bytes `f` asks for on this thread (each allocation's size).
fn bytes<R>(f: impl FnOnce() -> R) -> (R, u64) {
    let before = BYTES.with(Cell::get);
    let (r, _) = allocations(f);
    (r, BYTES.with(Cell::get) - before)
}

const TICKS: usize = 10_000;
const WARMUP: usize = 300;

/// The programs under test: every golden file that loads, and random
/// programs of every kind.
fn programs() -> Vec<(String, Program)> {
    let mut v: Vec<(String, Program)> = golden_files()
        .into_iter()
        .filter_map(|(name, bytes)| Program::from_bytes(&bytes).ok().map(|p| (name, p)))
        .collect();
    let mut rng = Rng::new(37);
    for i in 0..7 * KINDS.len() {
        let kind = KINDS[i % KINDS.len()];
        let text = random_program(&mut rng, kind);
        let p = Program::from_ir(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        v.push((format!("random {kind:?} #{i}:\n{text}"), p));
    }
    v
}

/// The programs whose lanes can each have their own timestamps: not one with a global event input, whose lanes
/// share one state and so one clock (design 0023, D7; its own test is `events_do_not_allocate`).
fn panel_programs() -> Vec<(String, Program)> {
    programs().into_iter().filter(|(_, p)| !p.event_inputs().iter().any(|e| e.is_global())).collect()
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn ticks_do_not_allocate() {
    let mut rng = Rng::new(1);
    for (name, program) in programs() {
        let (n, k) = (program.inputs().len(), program.outputs().len());
        let rows = random_rows(&mut rng, &program, WARMUP + TICKS, 1.7e15);
        let mut stream = program.stream();
        // enough for every point a window could hold over the whole run
        stream.reserve_time_windows(WARMUP + TICKS);
        let (warm, live) = rows.split_at(WARMUP * n);
        let mut out = vec![0.0; k];
        for row in warm.chunks(n.max(1)) {
            stream.update_into(row, &mut out).unwrap();
        }
        let (res, allocs) = allocations(|| {
            for (i, row) in live.chunks(n.max(1)).enumerate() {
                if i % 2 == 0 {
                    stream.update_into(row, &mut out)?;
                } else {
                    out[0] = stream.update(row)?;
                }
            }
            Ok::<(), TickError>(())
        });
        res.unwrap();
        assert_eq!(allocs, 0, "{allocs} allocations in {TICKS} ticks of {name}");
    }
}

/// `lanes` lanes of rows for a panel stream: one flat row of `lanes * inputs`
/// values and a presence mask per row, each lane's timestamps rising.
fn panel_rows(rng: &mut Rng, program: &Program, lanes: usize, rows: usize) -> (Vec<f64>, Vec<bool>) {
    let n = program.inputs().len();
    let per_lane: Vec<Vec<f64>> = (0..lanes).map(|_| random_rows(rng, program, rows, 1.7e15)).collect();
    let mut values = Vec::with_capacity(rows * lanes * n);
    let mut presence = Vec::with_capacity(rows * lanes);
    for r in 0..rows {
        for lane in &per_lane {
            values.extend_from_slice(&lane[r * n..(r + 1) * n]);
            presence.push(r == 0 || rng.below(5) > 0); // every lane lists on the first row
        }
    }
    (values, presence)
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn panel_cross_sections_do_not_allocate() {
    let mut rng = Rng::new(2);
    for (name, program) in panel_programs() {
        let (n, k) = (program.inputs().len(), program.outputs().len());
        let lanes = 1 + rng.below(6);
        let rows = WARMUP + TICKS / 4;
        let (values, presence) = panel_rows(&mut rng, &program, lanes, rows);
        let mut panel = program.panel_stream();
        panel.reserve_time_windows(rows);
        let mut out = vec![0.0; lanes * k];
        let row = |r: usize| (&values[r * lanes * n..(r + 1) * lanes * n], &presence[r * lanes..(r + 1) * lanes]);
        for r in 0..WARMUP {
            let (v, p) = row(r);
            panel.update(v, p, &mut out).unwrap();
        }
        let (res, allocs) = allocations(|| {
            for r in WARMUP..rows {
                let (v, p) = row(r);
                panel.update(v, p, &mut out)?;
            }
            Ok::<(), TickError>(())
        });
        res.unwrap();
        assert_eq!(allocs, 0, "{allocs} allocations in {} cross-sections of {lanes} lanes of {name}", rows - WARMUP);
    }
}

/// Feed `rows` (flattened) to both streams and require the same output bits.
fn assert_same_future(a: &mut Stream, b: &mut Stream, rows: &[f64], what: &str) {
    let (n, k) = (a.program().inputs().len(), a.program().outputs().len());
    let (mut oa, mut ob) = (vec![0.0; k], vec![0.0; k]);
    for row in rows.chunks(n.max(1)) {
        a.update_into(row, &mut oa).unwrap();
        b.update_into(row, &mut ob).unwrap();
        assert_eq!(bits(&oa), bits(&ob), "{what}");
    }
    assert_eq!(a.ticks(), b.ticks(), "{what}");
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn rejected_ticks_do_not_allocate_or_change_state() {
    let mut rng = Rng::new(3);
    for (name, program) in programs() {
        let (n, k) = (program.inputs().len(), program.outputs().len());
        let time = program.inputs().iter().position(|s| s.is_time());
        let rows = random_rows(&mut rng, &program, 400, 1.7e15);
        let (warm, future) = rows.split_at(200 * n);
        let mut stream = program.stream();
        stream.reserve_time_windows(400);
        let mut out = vec![0.0; k];
        for row in warm.chunks(n.max(1)) {
            stream.update_into(row, &mut out).unwrap();
        }
        let mut untouched = stream.clone();
        let last = &warm[warm.len() - n..];
        let mut too_long = last.to_vec();
        too_long.push(1.0);
        let mut back = last.to_vec();
        let mut nan_time = last.to_vec();
        if let Some(t) = time {
            back[t] -= 1.0;
            nan_time[t] = f64::NAN;
        }
        let mut wrong_out = vec![0.0; k + 1];
        let mut errors: Vec<TickError> = Vec::with_capacity(8); // room made before counting
        let ((), allocs) = allocations(|| {
            let mut note = |r: Result<(), TickError>| {
                if let Err(e) = r {
                    errors.push(e);
                }
            };
            note(stream.update(&last[..n - 1]).map(drop));
            note(stream.update(&too_long).map(drop));
            note(stream.update_into(&too_long, &mut out));
            note(stream.update_into(last, &mut wrong_out));
            if time.is_some() {
                note(stream.update(&back).map(drop));
                note(stream.update_into(&back, &mut out));
                note(stream.update(&nan_time).map(drop));
                note(stream.update_into(&nan_time, &mut out));
            }
        });
        let expected = if time.is_some() { 8 } else { 4 };
        assert_eq!(errors.len(), expected, "{name}: {errors:?}");
        assert_eq!(allocs, 0, "{allocs} allocations while rejecting ticks of {name}");
        assert_same_future(&mut stream, &mut untouched, future, &name);
    }
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn rejected_cross_sections_do_not_allocate_or_change_state() {
    let mut rng = Rng::new(4);
    for (name, program) in panel_programs().into_iter().step_by(3) {
        let (n, k) = (program.inputs().len(), program.outputs().len());
        let time = program.inputs().iter().position(|s| s.is_time());
        let lanes = 2 + rng.below(4);
        let (values, presence) = panel_rows(&mut rng, &program, lanes, 300);
        let mut panel = program.panel_stream();
        panel.reserve_time_windows(300);
        let mut out = vec![0.0; lanes * k];
        let row = |r: usize| (&values[r * lanes * n..(r + 1) * lanes * n], &presence[r * lanes..(r + 1) * lanes]);
        for r in 0..150 {
            let (v, p) = row(r);
            panel.update(v, p, &mut out).unwrap();
        }
        let mut untouched: PanelStream = panel.clone();
        let (v, _) = row(149);
        let all = vec![true; lanes];
        let mut back = v.to_vec();
        let mut nan_time = v.to_vec();
        if let Some(t) = time {
            back[(lanes - 1) * n + t] = -1e300; // before anything that lane has seen
            nan_time[t] = f64::NAN;
        }
        let mut wrong_out = vec![0.0; lanes * k + 1];
        let (rejected, allocs) = allocations(|| {
            let mut rejected = 0;
            rejected += panel.update(&v[..v.len() - 1], &all, &mut out).is_err() as usize;
            rejected += panel.update(v, &all, &mut wrong_out).is_err() as usize;
            rejected += panel.update(&v[..(lanes - 1) * n], &all[..lanes - 1], &mut out[..(lanes - 1) * k]).is_err()
                as usize;
            if time.is_some() {
                rejected += panel.update(&back, &all, &mut out).is_err() as usize;
                rejected += panel.update(&nan_time, &all, &mut out).is_err() as usize;
            }
            rejected
        });
        assert_eq!(rejected, if time.is_some() { 5 } else { 3 }, "{name}");
        assert_eq!(allocs, 0, "{allocs} allocations while rejecting cross-sections of {name}");
        let (mut oa, mut ob) = (vec![0.0; lanes * k], vec![0.0; lanes * k]);
        for r in 150..300 {
            let (v, p) = row(r);
            panel.update(v, p, &mut oa).unwrap();
            untouched.update(v, p, &mut ob).unwrap();
            assert_eq!(bits(&oa), bits(&ob), "{name}");
        }
    }
}

/// Snapshots (design 0006, D7): `snapshot_len` and `snapshot_into` a buffer
/// big enough allocate nothing, between ticks that allocate nothing either,
/// and a restored stream with its windows reserved again ticks without
/// allocating. `restore` itself may allocate.
#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn snapshot_into_does_not_allocate() {
    let mut rng = Rng::new(8);
    for (name, program) in programs() {
        let (n, k) = (program.inputs().len(), program.outputs().len());
        let rows = random_rows(&mut rng, &program, 2 * WARMUP, 1.7e15);
        let (warm, live) = rows.split_at(WARMUP * n);
        let mut stream = program.stream();
        stream.reserve_time_windows(2 * WARMUP);
        let mut out = vec![0.0; k];
        for row in warm.chunks(n.max(1)) {
            stream.update_into(row, &mut out).unwrap();
        }
        // room for the largest snapshot this run can take: every window full
        let mut buf = vec![0u8; stream.snapshot_len() * 4 + 64 * 2 * WARMUP];
        let (res, allocs) = allocations(|| {
            let mut last = 0;
            for (i, row) in live.chunks(n.max(1)).enumerate() {
                stream.update_into(row, &mut out).map_err(|e| e.to_string())?;
                if i % 10 == 0 {
                    let len = stream.snapshot_len();
                    last = stream.snapshot_into(&mut buf).map_err(|e| e.to_string())?;
                    assert_eq!(len, last);
                }
            }
            Ok::<usize, String>(last)
        });
        let len = res.unwrap();
        assert_eq!(allocs, 0, "{allocs} allocations taking snapshots of {name}");
        // restore may allocate; once its windows are reserved again, ticks don't
        let mut restored = Stream::restore(&program, &buf[..len]).unwrap();
        restored.reserve_time_windows(2 * WARMUP);
        let rows = random_rows(&mut rng, &program, 100, 1.8e15);
        let (res, allocs) = allocations(|| {
            for row in rows.chunks(n.max(1)) {
                restored.update_into(row, &mut out)?;
            }
            Ok::<(), TickError>(())
        });
        res.unwrap();
        assert_eq!(allocs, 0, "{allocs} allocations ticking a restored stream of {name}");
    }
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn panel_snapshot_into_does_not_allocate() {
    let mut rng = Rng::new(9);
    for (name, program) in programs().into_iter().step_by(2) {
        let (n, k) = (program.inputs().len(), program.outputs().len());
        let lanes = 1 + rng.below(4);
        let (values, presence) = panel_rows(&mut rng, &program, lanes, 200);
        let mut panel = program.panel_stream();
        panel.reserve_time_windows(200);
        let mut out = vec![0.0; lanes * k];
        let row = |r: usize| (&values[r * lanes * n..(r + 1) * lanes * n], &presence[r * lanes..(r + 1) * lanes]);
        for r in 0..100 {
            let (v, p) = row(r);
            panel.update(v, p, &mut out).unwrap();
        }
        let mut buf = vec![0u8; panel.snapshot_len() * 4 + 64 * 200 * lanes];
        let (res, allocs) = allocations(|| {
            for r in 100..200 {
                let (v, p) = row(r);
                panel.update(v, p, &mut out).map_err(|e| e.to_string())?;
                panel.snapshot_into(&mut buf).map_err(|e| e.to_string())?;
            }
            Ok::<(), String>(())
        });
        res.unwrap();
        assert_eq!(allocs, 0, "{allocs} allocations taking panel snapshots of {name}");
    }
}

/// A rolling sum over 10 seconds, and the timestamp.
const WINDOW: &str = "weir-ir 7\nsignal window\ninput 0 x Ratio\ninput 1 t Time time\noutput 0 value Ratio\n\
                      inputs 2\nnodes 3\ninput 0 1 0.0\ninput 0 1 1.0\ntrsum 2 0 1 1 10000000.0\noutput 2\n";

const RESERVE: usize = 16;

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn an_unreserved_time_window_allocates_only_past_its_largest_size() {
    let program = Program::from_ir(WINDOW).unwrap();
    let mut rng = Rng::new(5);
    // bursts of ticks in the same second, then quiet spells: the window's
    // size goes up and down, setting a new record now and then
    let mut times = Vec::new();
    let mut t = 0.0;
    for _ in 0..4000 {
        t += [0.0, 0.0, 0.0, 1e5, 1e6, 4e6][rng.below(6)];
        times.push(t);
    }
    let mut stream = program.stream();
    let mut reserved = program.stream();
    reserved.reserve_time_windows(RESERVE);
    let (mut record, mut grew, mut allocated_at_record) = (0usize, 0, 0);
    let mut beyond_reserve = 0;
    for (i, &t) in times.iter().enumerate() {
        let x = 1.0 + (i % 7) as f64;
        // the points in the window (t - 10 s, t] after this tick
        let size = times[..=i].iter().filter(|&&s| s > t - 1e7).count();
        let (y, allocs) = allocations(|| stream.update(&[x, t]).unwrap());
        let (z, allocs_reserved) = allocations(|| reserved.update(&[x, t]).unwrap());
        assert_eq!(y.to_bits(), z.to_bits(), "reserving changes nothing but allocation");
        if size > record {
            record = size;
            grew += 1;
            allocated_at_record += usize::from(allocs > 0);
        } else {
            assert_eq!(allocs, 0, "tick {i}: allocated at size {size}, below the record {record}");
        }
        if size <= RESERVE {
            assert_eq!(allocs_reserved, 0, "tick {i}: allocated at size {size}, within the {RESERVE} reserved");
        } else {
            beyond_reserve += usize::from(allocs_reserved > 0);
        }
    }
    // the test means something: records were set, some of them allocated,
    // and the reserved stream did grow past its reserve (correctly)
    assert!(grew > 5 && allocated_at_record > 1, "{grew} records, {allocated_at_record} allocated");
    assert!(record > RESERVE && beyond_reserve > 0, "record {record}, {beyond_reserve} allocations past the reserve");
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn each_kind_is_covered() {
    // the generator reaches every op family the tick path has
    let mut rng = Rng::new(6);
    let mut seen = std::collections::BTreeSet::new();
    let (mut two_exits, mut fresh, mut capacity, mut margin, mut entry_orders, mut percent, mut management) =
        (0, 0, 0, 0, 0, 0, 0);
    let (mut series, mut timetables, mut account, mut flatby, mut sizing, mut trade, mut scaling, mut stressed) = (0, 0, 0, 0, 0, 0, 0, 0);
    for i in 0..44 * KINDS.len() {
        let text = random_program(&mut rng, KINDS[i % KINDS.len()]);
        two_exits += usize::from(text.starts_with("weir-ir 10\n")); // brokers with two exit slots (design 0016)
        fresh += usize::from(text.starts_with("weir-ir 13\n")); // `fresh` (design 0018, phase 4)
        capacity += usize::from(text.contains("\nbroker 14 ")); // capacity brokers (design 0021, IR 15)
        margin += usize::from(text.starts_with("weir-ir 16\n")); // margin and financing brokers (design 0022, IR 16)
        entry_orders += usize::from(text.starts_with("weir-ir 19\n")); // entry orders (design 0036, IR 19)
        percent += usize::from(text.starts_with("weir-ir 21\n")); // percent costs (design 0039, IR 21)
        series += usize::from(text.starts_with("weir-ir 23\n")); // cost series (design 0039, IR 23)
        timetables += usize::from(text.contains("\ntimetable 0 ")); // and their timetables
        management += usize::from(text.starts_with("weir-ir 22\n")); // trade management (design 0036, IR 22)
        sizing += usize::from(text.starts_with("weir-ir 29\n")); // sizing (design 0036, IR 29)
        trade += usize::from(text.starts_with("weir-ir 30\n")); // trade state (design 0036, IR 30)
        scaling += usize::from(text.starts_with("weir-ir 31\n")); // scaling (design 0036, IR 31)
        let late = text.starts_with("weir-ir 33\n"); // a delay or the worst fill (design 0026, IR 33)
        stressed += usize::from(late);
        // account rules (design 0037, IR 25), under design 0026's stresses now and then
        account += usize::from(text.starts_with("weir-ir 25\n") || (late && text.contains("\ncalendar ")));
        flatby += usize::from(text.contains("\nflatby 0 ")); // and their flat-by tables (`flat_by="HH:MM"`)
        for line in text.lines() {
            if let Some(op) = line.split_whitespace().next() {
                seen.insert(op.to_string());
            }
        }
    }
    assert!(scaling >= 20, "only {scaling} generated programs have a scaling broker");
    assert!(two_exits >= 10, "only {two_exits} generated programs have a broker with two exit slots");
    assert!(fresh >= 5, "only {fresh} generated programs read `fresh`");
    assert!(capacity >= 20, "only {capacity} generated programs have a capacity broker");
    assert!(margin >= 20, "only {margin} generated programs have a margin or financing broker");
    assert!(entry_orders >= 20, "only {entry_orders} generated programs have an entry-orders broker");
    assert!(percent >= 20, "only {percent} generated programs have a percent-costs broker");
    assert!(series >= 20, "only {series} generated programs have a cost-series broker");
    assert!(timetables >= 8, "only {timetables} generated programs have a cost timetable");
    assert!(management >= 20, "only {management} generated programs have a trade-management broker");
    assert!(account >= 20, "only {account} generated programs have a broker with account rules");
    assert!(sizing >= 20, "only {sizing} generated programs have a sizing broker");
    assert!(trade >= 20, "only {trade} generated programs have a `trade` node");
    assert!(stressed >= 40, "only {stressed} generated programs have a delay or the worst fill");
    assert!(flatby >= 5, "only {flatby} generated programs have a flat-by table");
    for op in ["scan", "trsum", "trstd", "trmax", "tema", "broker", "cs_rank", "cs_account", "portfolio", "irsum", "p2t", "lag",
               "rstd", "rmin", "cs_quantile", "cs_std", "cs_winsorize", "cs_bucket", "cs_reg"] {
        assert!(seen.contains(op), "no generated program uses `{op}`");
    }
}

/// One cross-section of a panel: the values lane-major, and the presence of each lane.
type Section = (Vec<f64>, Vec<bool>);

/// The cross-sections of a portfolio's `.panel-golden` (design 0015's golden
/// panels), as `(values lane-major, presence)`, a lane added when it first
/// appears, and the number of lanes.
fn golden_portfolio_sections(name: &str) -> (Program, Vec<Section>, usize) {
    let dir = common::golden_dir();
    let program = Program::load(dir.join(format!("{name}.weir-ir"))).unwrap();
    let text = std::fs::read_to_string(dir.join(format!("{name}.panel-golden"))).unwrap();
    let mut lines = text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty());
    let head: Vec<usize> = lines.next().unwrap().split_whitespace().skip(1).step_by(2)
        .map(|v| v.parse().unwrap()).collect();
    let (lanes, rows, n) = (head[0], head[1], program.inputs().len());
    let mut values = vec![f64::NAN; rows * lanes * n];
    let mut presence = vec![false; rows * lanes];
    for line in lines {
        let (at, rest) = line.split_once(':').unwrap();
        let at: Vec<usize> = at.split_whitespace().map(|v| v.parse().unwrap()).collect();
        let ins = rest.split_once("->").unwrap().0;
        for (c, v) in ins.split_whitespace().enumerate() {
            values[(at[0] * lanes + at[1]) * n + c] = f64::from_bits(u64::from_str_radix(v, 16).unwrap());
        }
        presence[at[0] * lanes + at[1]] = true;
    }
    let mut listed = 0;
    let sections = (0..rows)
        .map(|r| {
            if let Some(l) = (0..lanes).rev().find(|&l| presence[r * lanes + l]) {
                listed = listed.max(l + 1);
            }
            (values[r * lanes * n..(r * lanes + listed) * n].to_vec(), presence[r * lanes..r * lanes + listed].to_vec())
        })
        .collect();
    (program, sections, lanes)
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn a_live_portfolio_allocates_only_when_an_instrument_lists() {
    for name in ["v9_portfolio", "v9_portfolio_lots", "v11_portfolio_ticks"] {
        live_portfolio_allocates_only_when_an_instrument_lists(name);
    }
}

fn live_portfolio_allocates_only_when_an_instrument_lists(name: &str) {
    let (program, sections, lanes) = golden_portfolio_sections(name);
    let k = program.outputs().len();
    let order = program.output_index("order").unwrap();
    let mut panel = program.panel_stream();
    panel.reserve_lanes(lanes);
    let mut outs: Vec<Vec<f64>> = sections.iter().map(|(_, p)| vec![0.0; p.len() * k]).collect();
    let (mut listings, mut intents, mut steady) = (0, 0, 0);
    let mut buf = vec![0u8; 1 << 16];
    for (r, ((values, presence), out)) in sections.iter().zip(&mut outs).enumerate() {
        let lists = presence.len() > panel.lanes();
        let (res, allocs) = allocations(|| {
            panel.update(values, presence, out).map_err(|e| e.to_string())?;
            panel.snapshot_into(&mut buf).map(drop).map_err(|e| e.to_string())
        });
        res.unwrap();
        if lists {
            listings += 1; // the documented exception: the new lane's kernel state
        } else {
            assert_eq!(allocs, 0, "{name} row {r}: {allocs} allocations in a cross-section where no instrument lists");
            steady += 1;
        }
        intents += out.chunks(k).filter(|o| o[order] != 0.0 && !o[order].is_nan()).count();
    }
    assert!(listings >= 3 && steady > 30 && intents > 20, "{name}: {listings} listings, {steady} rows, {intents} intents");

    // restored mid-stream, with its lanes reserved again, it continues without allocating
    let half = sections.len() / 2;
    let mut b = program.panel_stream();
    for (values, presence) in &sections[..half] {
        b.update(values, presence, &mut vec![0.0; presence.len() * k]).unwrap();
    }
    let mut c = PanelStream::restore(&program, &b.snapshot()).unwrap();
    c.reserve_lanes(lanes);
    for (r, (values, presence)) in sections.iter().enumerate().skip(half) {
        let mut out = vec![0.0; presence.len() * k];
        let lists = presence.len() > c.lanes();
        let (res, allocs) = allocations(|| c.update(values, presence, &mut out));
        res.unwrap();
        assert!(lists || allocs == 0, "{name} row {r}: {allocs} allocations in a restored live portfolio");
    }
    assert_eq!(c.snapshot(), panel.snapshot(), "{name}: the restored portfolio ends in the same state");
}

#[test]
fn a_bust_portfolio_liquidates_without_allocating() {
    // tests/fixtures/portfolio_long_short.weir-ir: A long, B short; B triples, the account busts at day 2's close,
    // A closes at day 3's open, B (absent there) at day 4's
    let program = Program::load(common::golden_dir().join("..").join("fixtures").join("portfolio_long_short.weir-ir"))
        .unwrap();
    let k = program.outputs().len();
    let (t, n) = (true, f64::NAN);
    let rows: Vec<Section> = vec![
        (vec![10.0, 10.0, 1.0, 1.0, 0.0, 10.0, 10.0, -1.0, 1.0, 0.0], vec![t, t]),
        (vec![10.0, 10.0, 1.0, 0.0, 0.0, 10.0, 10.0, -1.0, 0.0, 0.0], vec![t, t]),
        (vec![10.0, 9.0, 1.0, 1.0, 0.0, 10.0, 22.0, -1.0, 1.0, 0.0], vec![t, t]),
        (vec![9.0, 9.0, 1.0, 1.0, 0.0, n, n, n, n, n], vec![t, false]),
        (vec![9.0, 9.0, 1.0, 1.0, 0.0, 22.0, 22.0, -1.0, 1.0, 0.0], vec![t, t]),
    ];
    let mut panel = program.panel_stream();
    panel.reserve_lanes(2);
    let mut out = vec![0.0; 2 * k];
    let mut orders = [0.0; 2];
    let mut buf = vec![0u8; 1 << 12];
    panel.update(&rows[0].0, &rows[0].1, &mut out).unwrap(); // both instruments list: allocates (the exception)
    let mut liquidations = 0;
    for (r, (values, presence)) in rows.iter().enumerate().skip(1) {
        let (res, allocs) = allocations(|| {
            panel.update(values, presence, &mut out).map_err(|e| e.to_string())?;
            panel.portfolio_orders(&mut orders).map_err(|e| e.to_string())?;
            panel.snapshot_into(&mut buf).map(drop).map_err(|e| e.to_string())
        });
        res.unwrap();
        assert_eq!(allocs, 0, "row {r}: {allocs} allocations");
        liquidations += orders.iter().filter(|&&q| q != 0.0).count() * usize::from(out[k - 1] == 1.0);
    }
    assert_eq!(liquidations, 3, "A and B at the bust, then B again"); // stopped is the last output
}

/// The windows of `long_windows` in the warm-up test: the boundary of the
/// 4,096 ticks reserved at load (4,096 is also where `rmin`/`rmax`'s deque
/// needs one point more than the window, 4,097), and a window well past it.
const LONG: [usize; 4] = [4095, 4096, 4097, 10_000];

/// `ticks` rows of `(x, y)` for `long_windows(n)`: awkward values (NaN now
/// and then), with a falling run of `n` values in `x` from tick `n` on, so
/// `rmax`'s deque fills to the whole window after its warm-up.
fn long_rows(rng: &mut Rng, n: usize, ticks: usize) -> Vec<f64> {
    let mut rows = Vec::with_capacity(2 * ticks);
    for i in 0..ticks {
        let x = if (n..2 * n).contains(&i) { 1e6 - i as f64 } else { rng.value() };
        rows.push(x);
        rows.push(rng.value());
    }
    rows
}

/// Feed `rows` to `stream`; the allocations.
fn feed(stream: &mut Stream, rows: &[f64]) -> u64 {
    let mut out = vec![0.0; stream.program().outputs().len()];
    let (res, allocs) = allocations(|| {
        for row in rows.chunks(2) {
            stream.update_into(row, &mut out)?;
        }
        Ok::<(), TickError>(())
    });
    res.unwrap();
    allocs
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn a_long_count_window_allocates_only_while_it_warms_up() {
    for n in LONG {
        long_count_window_allocates_only_while_it_warms_up(n);
    }
}

fn long_count_window_allocates_only_while_it_warms_up(n: usize) {
    let program = Program::from_ir(&long_windows(n)).unwrap();
    let k = program.outputs().len();
    let mut rng = Rng::new(8);
    let rows = long_rows(&mut rng, n, 2 * n + TICKS);
    let (warm, live) = rows.split_at(4 * n); // the warm-up, then the falling run
    let mid = 2 * (n / 2); // halfway through the warm-up: past the first growth, before the last
    let mut stream = program.stream();
    let warmup_allocs = feed(&mut stream, &warm[..mid]);
    let early_snapshot = stream.snapshot();
    let warmup_allocs = warmup_allocs + feed(&mut stream, &warm[mid..2 * n]);
    if n <= 4096 {
        assert_eq!(warmup_allocs, 0, "window {n}: reserved whole at load, it allocated {warmup_allocs} times warming up");
    } else {
        // the windows grow, by doubling: a few times per kernel, not once a tick
        assert!(warmup_allocs > 0 && warmup_allocs < 200, "window {n}: {warmup_allocs} allocations warming up");
    }
    let full_snapshot = stream.snapshot();
    let allocs = feed(&mut stream, &warm[2 * n..]);
    assert_eq!(allocs, 0, "window {n}: {allocs} allocations in the {n} ticks after the warm-up (rmax's deque filling)");
    let mut clone = stream.clone();
    let mut restored = Stream::restore(&program, &full_snapshot).unwrap();
    let allocs = feed(&mut restored, &warm[2 * n..]);
    assert_eq!(allocs, 0, "window {n}: {allocs} allocations in a stream restored from a full window");
    // restored halfway through the warm-up: it may grow until its windows are full, never after
    let mut early = Stream::restore(&program, &early_snapshot).unwrap();
    let allocs = feed(&mut early, &warm[mid..2 * n]);
    if n <= 4096 {
        assert_eq!(allocs, 0, "window {n}: {allocs} allocations finishing the warm-up after a restore");
    }
    let allocs = feed(&mut early, &warm[2 * n..]);
    assert_eq!(allocs, 0, "window {n}: {allocs} allocations after the warm-up, restored halfway through it");
    let mut outs = [vec![0.0; k], vec![0.0; k], vec![0.0; k], vec![0.0; k]];
    let mut out = vec![0.0; k];
    for row in live.chunks(2) {
        let (res, allocs) = allocations(|| {
            stream.update_into(row, &mut outs[0])?;
            out[0] = stream.update(row)?; // `update` too
            clone.update_into(row, &mut outs[1])?;
            restored.update_into(row, &mut outs[2])?;
            early.update_into(row, &mut outs[3])?;
            Ok::<(), TickError>(())
        });
        res.unwrap();
        assert_eq!(allocs, 0, "window {n}: {allocs} allocations on a tick after the warm-up");
        for o in &outs[1..] {
            assert_eq!(bits(o), bits(&outs[0]), "window {n}: a clone or a restored stream continues bit for bit");
        }
        // keep them in step with `stream`'s extra `update`
        clone.update(row).unwrap();
        restored.update(row).unwrap();
        early.update(row).unwrap();
    }
    let now = stream.snapshot();
    for s in [clone.snapshot(), restored.snapshot(), early.snapshot()] {
        assert!(s == now, "window {n}: the same state gives the same snapshot bytes");
    }
}

/// `valuewhen` with an occurrence past `EAGER_POINTS` and a condition true on
/// one tick in a hundred: its ring fills only after 500,100 ticks, and no tick
/// allocates, before or after (the ring is reserved at load).
#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn a_sparse_valuewhen_never_allocates() {
    let text = "weir-ir 20\nwriter weir-tests 0\nsignal sparse\ninput 0 x Ratio\ninput 1 c Ratio\n\
                output 0 y0 Ratio\ninputs 2\nnodes 3\ninput 0 1 0.0\ninput 0 1 1.0\nvaluewhen 2 1 0 1 5000.0\n\
                outputs 1 2\n";
    let program = Program::from_ir(text).unwrap();
    let mut stream = program.stream();
    let rows: Vec<f64> = (0..520_000).flat_map(|i| [i as f64, if i % 100 == 0 { 1.0 } else { 0.0 }]).collect();
    assert_eq!(feed(&mut stream, &rows), 0, "a sparse valuewhen allocated on a tick");
    let mut out = [0.0];
    stream.update_into(&[1.0, 0.0], &mut out).unwrap();
    assert_eq!(out[0], 19_900.0); // the capture 5,000 back of 5,200: tick 100 * (5,200 - 1 - 5,000)
}

fn golden_program(name: &str) -> Program {
    Program::load(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/golden").join(name)).unwrap()
}

/// A clone taken before the first tick, and a stream restored from a snapshot of it, reserve what the stream they
/// came from did: no kernel's room is lost on the way (`#[derive(Clone)]` on a `Vec` keeps only its length).
#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn clones_and_restored_streams_do_not_allocate() {
    const ROWS: usize = 600;
    let mut rng = Rng::new(159);
    for (name, program) in programs() {
        let (n, k) = (program.inputs().len(), program.outputs().len());
        let rows = random_rows(&mut rng, &program, ROWS, 1.7e15);
        let mut stream = program.stream();
        stream.reserve_time_windows(ROWS);
        let mut restored = Stream::restore(&program, &stream.snapshot()).unwrap();
        restored.reserve_time_windows(ROWS); // a restored stream keeps no reservation (docs/rust.md)
        let mut out = vec![0.0; k];
        for (what, mut s) in [("clone", stream.clone()), ("restored stream", restored)] {
            let (res, allocs) = allocations(|| rows.chunks(n.max(1)).try_for_each(|row| s.update_into(row, &mut out)));
            res.unwrap();
            assert_eq!(allocs, 0, "{allocs} allocations in {ROWS} ticks of a {what} of {name}");
        }
    }
    for (name, program) in panel_programs() {
        let (n, k, lanes) = (program.inputs().len(), program.outputs().len(), 3);
        let (values, presence) = panel_rows(&mut rng, &program, lanes, ROWS);
        let mut panel = program.panel_stream();
        panel.reserve_time_windows(ROWS);
        for _ in 0..lanes {
            panel.add_lane();
        }
        let mut restored = PanelStream::restore(&program, &panel.snapshot()).unwrap();
        restored.reserve_time_windows(ROWS);
        let mut out = vec![0.0; lanes * k];
        for (what, mut p) in [("clone", panel.clone()), ("restored panel", restored)] {
            let (res, allocs) = allocations(|| {
                values.chunks(lanes * n).zip(presence.chunks(lanes)).try_for_each(|(v, on)| p.update(v, on, &mut out))
            });
            res.unwrap();
            assert_eq!(allocs, 0, "{allocs} allocations in {ROWS} cross-sections of a {what} of {name}");
        }
    }
}

/// `first`, `latest` and `period_ago` reserve their ring of periods when the program loads, and every stream, lane
/// and restored stream starts with that room (LUC-159): the first periods to arrive allocate nothing.
#[test]
fn the_first_periods_do_not_allocate() {
    const H: f64 = 3_600_000_000.0;
    let program = golden_program("v17_events.weir-ir");
    let k = program.outputs().len();
    let mut stream = program.stream();
    stream.update_into(&[1.7e15, 1.0], &mut vec![0.0; k]).unwrap();
    let mut panel = program.panel_stream();
    panel.add_lane();
    panel.add_lane();
    panel.update(&[1.7e15, 1.0, 1.7e15, 1.0], &[true, true], &mut vec![0.0; 2 * k]).unwrap();
    let streams = [("restored", Stream::restore(&program, &stream.snapshot()).unwrap()), ("cloned", stream.clone()),
                   ("fresh", stream)];
    let panels = [("restored", PanelStream::restore(&program, &panel.snapshot()).unwrap()), ("cloned", panel.clone()),
                  ("fresh", panel)];
    for (what, mut s) in streams {
        s.reserve_time_windows(64);
        let mut out = vec![0.0; k];
        for i in 1..6 {
            let t = 1.7e15 + H * f64::from(i);
            // value, estimate, period, revision
            let (r, allocs) = allocations(|| {
                s.push_event(0, t + 1e8, &[1.0, 2.0, f64::from(i), 0.0])?;
                s.update_into(&[t, 1.0], &mut out)
            });
            r.unwrap();
            assert_eq!(allocs, 0, "period {i} of a {what} stream");
        }
        assert_eq!(out[13], 1.0); // `first`: the periods were seen
    }
    for (what, mut p) in panels {
        p.reserve_time_windows(64);
        let mut out = vec![0.0; 2 * k];
        for i in 1..6 {
            let t = 1.7e15 + H * f64::from(i);
            let (r, allocs) = allocations(|| {
                for lane in 0..2 {
                    p.push_event(0, Some(lane), t + 1e8, &[1.0, 2.0, f64::from(i), 0.0])?;
                }
                p.update(&[t, 1.0, t, 1.0], &[true, true], &mut out)
            });
            r.unwrap();
            assert_eq!(allocs, 0, "period {i} of a {what} panel");
        }
        assert_eq!((out[13], out[k + 13]), (1.0, 1.0));
    }
}

/// A clone keeps the room its stream reserved, as the kernels' windows do: for queued events, the revisions and
/// count windows of an event input, pending actions, and a chain's open interest.
#[test]
fn a_clone_keeps_the_room_reserved() {
    const H: f64 = 3_600_000_000.0;
    const N: usize = 200;
    let t = 1.7e15;

    let program = golden_program("v17_events.weir-ir");
    let mut stream = program.stream();
    stream.reserve_events(0, N).unwrap();
    stream.reserve_time_windows(N);
    let mut panel = program.panel_stream();
    panel.reserve_events(0, N).unwrap();
    panel.reserve_time_windows(N);
    panel.add_lane();
    let (mut stream, mut panel) = (stream.clone(), panel.clone());
    let mut out = vec![0.0; program.outputs().len()];
    let (r, allocs) = allocations(|| {
        for i in 0..N {
            let v = [1.0, 2.0, i as f64, 0.0];
            stream.push_event(0, t + i as f64, &v)?;
            panel.push_event(0, Some(0), t + i as f64, &v)?;
        }
        stream.update_into(&[t, 1.0], &mut out)?;
        panel.update(&[t, 1.0], &[true], &mut out)
    });
    r.unwrap();
    assert_eq!(allocs, 0, "events of a clone");
    assert_eq!(stream.taken_events(0).count(), N);

    let program = golden_program("v18_adjusted.weir-ir");
    let mut stream = program.stream();
    stream.reserve_events(0, N).unwrap();
    stream.reserve_actions(N).unwrap();
    let mut stream = stream.clone();
    let mut out = vec![0.0; program.outputs().len()];
    let (r, allocs) = allocations(|| {
        for i in 0..N {
            stream.push_event(0, t, &[t + H * (i + 1) as f64, 1.0, 0.0, 1.0])?;
        }
        stream.update_into(&[t, 1.0, 1.0, 1.0, 1.0], &mut out)
    });
    r.unwrap();
    assert_eq!(allocs, 0, "actions of a clone");
    assert_eq!(stream.adjust_state().unwrap()[7], N as f64);

    let mut stream = golden_program("v26_futures_legs.weir-ir").stream();
    stream.reserve_chain(4, N).unwrap();
    let mut stream = stream.clone();
    let (r, allocs) = allocations(|| (0..N).try_for_each(|i| stream.open_interest(0, t + i as f64, 1.0)));
    r.unwrap();
    assert_eq!(allocs, 0, "open interest of a clone");
}

#[test]
fn loading_a_huge_window_reserves_no_gigabytes() {
    // the largest window a file may declare, for every count-window kernel
    let text = long_windows(999_999_999);
    let (res, loaded) = bytes(|| {
        let program = Program::from_ir(&text)?;
        let mut stream = program.stream();
        let mut panel = program.panel_stream();
        for i in 0..1000 {
            let x = f64::from(i % 17) - 8.0;
            stream.update(&[x, 0.5 * x])?;
            panel.update(&[x, 0.5 * x, -x, 1.0], &[true, true], &mut [0.0; 40])?;
        }
        let mut out = vec![0.0; 20 * 100];
        let cols = [vec![1.0; 100], vec![2.0; 100]];
        program.backtest(&[&cols[0], &cols[1]], &mut out)?;
        Ok::<(), Box<dyn std::error::Error>>(())
    });
    res.unwrap();
    // 20 nodes, 19 kernels at 4,096 points a ring (two for `rco`, and `rord`'s sorted
    // window), in a program, a stream, two lanes and a backtest: a few MB, not
    // the 8 to 16 GB a window each reserved before (LUC-107)
    assert!(loaded < 64 << 20, "{loaded} bytes to load and run a program with 999,999,999-tick windows");
}

/// One event's values for input `e` of `program` into `v` (its fields, then period and revision when declared):
/// awkward numbers, a period that moves on every few events and a revision that rises within it. Returns how many.
fn event_values(rng: &mut Rng, program: &Program, e: usize, i: usize, t: f64, v: &mut [f64]) -> usize {
    let input = &program.event_inputs()[e];
    let nf = input.fields().len();
    for x in v.iter_mut().take(nf) {
        *x = rng.value();
    }
    let mut n = nf;
    if input.has_period() {
        v[n] = t - 1e9 * (i / 3) as f64;
        n += 1;
    }
    if input.has_revision() {
        v[n] = (i % 3) as f64;
        n += 1;
    }
    n
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn events_do_not_allocate() {
    const H: f64 = 3_600_000_000.0;
    let mut rng = Rng::new(23);
    let golden: Vec<(String, Program)> = golden_files().into_iter()
        .filter_map(|(name, bytes)| Program::from_bytes(&bytes).ok().map(|p| (name, p)))
        .filter(|(_, p)| !p.event_inputs().is_empty() && p.event_input("actions").is_none())
        .collect();
    assert_eq!(golden.len(), 2);
    for (name, program) in &golden {
        let (n, k, n_ev) = (program.inputs().len(), program.outputs().len(), program.event_inputs().len());
        let t_in = program.event_inputs()[0].time_input();
        let rows = WARMUP + TICKS;
        let lanes = 3;
        let mut panel = program.panel_stream();
        let mut stream = program.stream();
        for e in 0..n_ev {
            stream.reserve_events(e, 4 * rows).unwrap();
            panel.reserve_events(e, 4 * rows).unwrap();
        }
        stream.reserve_time_windows(4 * rows);
        panel.reserve_time_windows(4 * rows);
        panel.reserve_lanes(lanes);
        for _ in 0..lanes {
            panel.add_lane();
        }
        let mut out = vec![0.0; k];
        let mut panel_out = vec![0.0; lanes * k];
        let mut values = vec![0.0; n];
        let mut panel_values = vec![0.0; lanes * n];
        let presence = vec![true; lanes];
        let mut known = vec![0.0f64; n_ev];
        let mut pushed = 0usize;
        let mut ev_buf = vec![0.0f64; 16];
        // one row: up to three events per input (ties, exactly on the row's end, late ones), pushed to the stream,
        // to each lane of the panel and to its global inputs, then the update and the events it took
        let mut row = |r: usize, rng: &mut Rng, stream: &mut Stream, panel: &mut PanelStream,
                       out: &mut [f64], panel_out: &mut [f64]| -> Result<(), TickError> {
            let t = 1.7e15 + H * r as f64;
            for (e, last) in known.iter_mut().enumerate() {
                for _ in 0..rng.below(4) {
                    // a quarter of the events late (known before the last row's end), the rest within this row
                    let at = if rng.below(4) == 0 { t - H * 0.5 } else { t + H * (rng.below(5) as f64) / 4.0 };
                    *last = last.max(at.floor());
                    let m = event_values(rng, program, e, pushed, t, &mut ev_buf);
                    let v = &ev_buf[..m];
                    stream.push_event(e, *last, v)?;
                    if program.event_inputs()[e].is_global() {
                        panel.push_event(e, None, *last, v)?;
                    } else {
                        for lane in 0..lanes {
                            panel.push_event(e, Some(lane), *last, v)?;
                        }
                    }
                    pushed += 1;
                }
            }
            for (i, x) in values.iter_mut().enumerate() {
                *x = if i == t_in { t } else { rng.value() };
            }
            for lane in 0..lanes {
                panel_values[lane * n..(lane + 1) * n].copy_from_slice(&values);
            }
            stream.update_into(&values, out)?;
            panel.update(&panel_values, &presence, panel_out)?;
            for e in 0..n_ev {
                for ev in stream.taken_events(e) {
                    assert!(ev.e.is_finite() && !ev.values.is_empty());
                }
                let _ = panel.taken_events(e, if program.event_inputs()[e].is_global() { None } else { Some(0) }).count();
            }
            Ok(())
        };
        for r in 0..WARMUP {
            row(r, &mut rng, &mut stream, &mut panel, &mut out, &mut panel_out).unwrap();
        }
        let mut buf = vec![0u8; 4 * stream.snapshot_len() + 4 * panel.snapshot_len() + (1 << 20)];
        let (res, allocs) = allocations(|| {
            for r in WARMUP..rows {
                row(r, &mut rng, &mut stream, &mut panel, &mut out, &mut panel_out)?;
            }
            stream.snapshot_len();
            stream.snapshot_into(&mut buf).map_err(|_| TickError::OutputCount { expected: 0, got: 0 })?;
            panel.snapshot_into(&mut buf).map_err(|_| TickError::OutputCount { expected: 0, got: 0 })?;
            Ok::<(), TickError>(())
        });
        res.unwrap();
        assert_eq!(allocs, 0, "{allocs} allocations in {TICKS} rows with events of {name}");

        // a full queue: rejected without allocating or changing anything
        let mut small = program.stream();
        small.reserve_events(0, 2).unwrap();
        let mut v = vec![0.0f64; 16];
        let m = event_values(&mut rng, program, 0, 0, 0.0, &mut v);
        v.truncate(m);
        small.push_event(0, 1.0, &v).unwrap();
        small.push_event(0, 2.0, &v).unwrap();
        let before = small.snapshot();
        let (rejected, allocs) = allocations(|| small.push_event(0, 3.0, &v));
        assert_eq!(rejected, Err(TickError::EventQueueFull { input: 0, capacity: 2 }), "{name}");
        assert_eq!(allocs, 0, "{name}: a rejected push allocated");
        assert_eq!(small.snapshot(), before, "{name}: a rejected push changed the state");
    }
}

/// `reserve_events(n)` reserves for `at_open` too: `n` events taken by one row and not yet visible at its open, and
/// `n` more taken by the next before the first `n` leave. Two such full rows allocate nothing.
#[test]
fn reserved_events_waiting_for_the_open_do_not_allocate() {
    const H: f64 = 3_600_000_000.0;
    const N: usize = 600; // well past the 64 a new stream has room for
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/golden");
    let program = Program::load(dir.join("v17_events.weir-ir")).unwrap(); // `eps` is read at the open
    let mut stream = program.stream();
    stream.reserve_events(0, N).unwrap();
    stream.reserve_time_windows(4 * N);
    let open_new = program.outputs().iter().position(|o| o.name() == "open_new").unwrap();
    let mut out = vec![0.0; program.outputs().len()];
    let mut row = |r: usize, events: usize| -> Result<f64, TickError> {
        let t = 1.7e15 + H * r as f64;
        for i in 0..events {
            stream.push_event(0, t + 1e6 * (i + 1) as f64, &[1.0, 2.0, 0.0, 0.0])?; // all of one period
        }
        stream.update_into(&[t, 1.0], &mut out)?;
        Ok(out[open_new])
    };
    // the period's first event, taken and then seen at the open, before counting
    assert_eq!((row(0, 1), row(1, 0)), (Ok(0.0), Ok(1.0)));
    let mut seen = [0.0; 3];
    let (res, allocs) = allocations(|| {
        for ((r, events), seen) in [(2, N), (3, N), (4, 0)].into_iter().zip(&mut seen) {
            *seen = row(r, events)?;
        }
        Ok::<(), TickError>(())
    });
    res.unwrap();
    assert_eq!(seen, [0.0, N as f64, N as f64], "each row's events reach the open one row later");
    assert_eq!(allocs, 0, "{allocs} allocations with {N} events reserved");
}

#[test]
#[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
fn adjusted_prices_do_not_allocate() {
    const H: f64 = 3_600_000_000.0;
    let mut rng = Rng::new(20);
    let golden: Vec<(String, Program)> = golden_files().into_iter()
        .filter_map(|(name, bytes)| Program::from_bytes(&bytes).ok().map(|p| (name, p)))
        .filter(|(_, p)| p.event_input("actions").is_some() && p.contracts().is_none())
        .collect();
    assert_eq!(golden.len(), 4); // `v18_adjusted*` and `v28_back_adjusted*`; a futures chain's actions are its stage's: `chain_rows_do_not_allocate`
    for (name, program) in &golden {
        let (n, k) = (program.inputs().len(), program.outputs().len());
        let actions = program.event_input("actions").unwrap();
        let t_in = program.event_inputs()[actions].time_input();
        let fields = program.event_inputs()[actions].fields().len(); // 5 with difference rolls (phase 5): the gap
        let rows = WARMUP + TICKS;
        let lanes = 3;
        let mut panel = program.panel_stream();
        let mut stream = program.stream();
        stream.reserve_events(actions, 4 * rows).unwrap();
        panel.reserve_events(actions, 4 * rows).unwrap();
        stream.reserve_actions(64).unwrap();
        panel.reserve_actions(64).unwrap();
        stream.reserve_time_windows(4 * rows);
        panel.reserve_time_windows(4 * rows);
        panel.reserve_lanes(lanes);
        for _ in 0..lanes {
            panel.add_lane();
        }
        let mut out = vec![0.0; k];
        let mut panel_out = vec![0.0; lanes * k];
        let mut values = vec![0.0; n];
        let mut panel_values = vec![0.0; lanes * n];
        let presence = vec![true; lanes];
        let mut known = f64::NEG_INFINITY;
        // one row: up to two actions (late ones, ones due on their own row, ones due up to a day later), pushed
        // to the stream and to each lane of the panel, then the update
        let mut row = |r: usize, rng: &mut Rng, stream: &mut Stream, panel: &mut PanelStream,
                       out: &mut [f64], panel_out: &mut [f64]| -> Result<(), TickError> {
            let t = 1.7e15 + H * r as f64;
            for _ in 0..rng.below(3) {
                let at = if rng.below(4) == 0 { t - H * 0.5 } else { t + H * (rng.below(5) as f64) / 4.0 };
                known = known.max(at.floor());
                let effective = known + H * rng.below(24) as f64;
                let split = [0.5, 1.0, 2.0][rng.below(3)];
                let cash = [0.0, 0.01][rng.below(2)];
                let roll = [0.99, 1.0, 1.01][rng.below(3)];
                let gap = [-1.5, 0.0, 2.25][rng.below(3)];
                let v = &[effective, split, cash, roll, gap][..fields];
                stream.push_event(actions, known, v)?;
                for lane in 0..lanes {
                    panel.push_event(actions, Some(lane), known, v)?;
                }
            }
            for (i, x) in values.iter_mut().enumerate() {
                *x = if i == t_in { t } else { rng.value() };
            }
            for lane in 0..lanes {
                panel_values[lane * n..(lane + 1) * n].copy_from_slice(&values);
            }
            stream.update_into(&values, out)?;
            panel.update(&panel_values, &presence, panel_out)?;
            assert!(stream.adjust_state().is_some_and(|a| a[7] <= 64.0));
            Ok(())
        };
        for r in 0..WARMUP {
            row(r, &mut rng, &mut stream, &mut panel, &mut out, &mut panel_out).unwrap();
        }
        let mut buf = vec![0u8; 4 * stream.snapshot_len() + 4 * panel.snapshot_len() + (1 << 20)];
        let (res, allocs) = allocations(|| {
            for r in WARMUP..rows {
                row(r, &mut rng, &mut stream, &mut panel, &mut out, &mut panel_out)?;
            }
            stream.snapshot_into(&mut buf).map_err(|_| TickError::OutputCount { expected: 0, got: 0 })?;
            panel.snapshot_into(&mut buf).map_err(|_| TickError::OutputCount { expected: 0, got: 0 })?;
            Ok::<(), TickError>(())
        });
        res.unwrap();
        assert_eq!(allocs, 0, "{allocs} allocations in {TICKS} rows with actions of {name}");

        // a row over the capacity: rejected without allocating or changing anything
        let mut small = program.stream();
        small.reserve_actions(2).unwrap();
        for i in 0..3 {
            small.push_event(actions, 1.6e15, &[1.6e15 + 1e12 * (i + 1) as f64, 2.0, 0.0, 1.0, 0.5][..fields]).unwrap();
        }
        for (i, x) in values.iter_mut().enumerate() {
            *x = if i == t_in { 1.6e15 } else { 1.0 };
        }
        let before = small.snapshot();
        let (rejected, allocs) = allocations(|| small.update_into(&values, &mut out));
        assert_eq!(rejected, Err(TickError::ActionsFull { event: actions, lane: None, row: None, capacity: 2 }));
        assert_eq!(allocs, 0, "{name}: a rejected update allocated");
        assert_eq!(small.snapshot(), before, "{name}: a rejected update changed the state");
    }
}

/// Design 0038, phase 3: `Stream::update_chain` allocates nothing, on the golden chain's rows (a roll decided,
/// carried a bar and filled, its action pushed into the adjust kernel), nor when it refuses a row, which changes
/// nothing.
#[test]
fn chain_rows_do_not_allocate() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/golden");
    let program = Program::load(dir.join("v26_futures_legs.weir-ir")).unwrap();
    let text = std::fs::read_to_string(dir.join("v26_futures_legs.chain-golden")).unwrap();
    let hex = |s: &str| f64::from_bits(u64::from_str_radix(s, 16).unwrap());
    let mut bars: Vec<(f64, usize, [f64; 5])> = Vec::new();
    for line in text.lines().filter_map(|l| l.strip_prefix("bar ")) {
        let tok: Vec<&str> = line.split_whitespace().collect();
        bars.push((hex(tok[0]), tok[1].parse().unwrap(),
                   [hex(tok[2]), hex(tok[3]), hex(tok[4]), hex(tok[5]), hex(tok[6])]));
    }
    type Row = (f64, Vec<(usize, [f64; 5])>);
    let mut rows: Vec<Row> = Vec::new();
    for (t, k, b) in bars {
        match rows.last_mut() {
            Some((lt, r)) if *lt == t => r.push((k, b)),
            _ => rows.push((t, vec![(k, b)])),
        }
    }
    let mut stream = program.stream();
    stream.reserve_time_windows(rows.len());
    let mut out = vec![0.0; program.outputs().len()];
    let (warm, live) = rows.split_at(rows.len() / 4);
    for (t, r) in warm {
        stream.update_chain(*t, r, &mut out).unwrap();
    }
    let (res, allocs) = allocations(|| {
        for (t, r) in live {
            let ran = stream.update_chain(*t, r, &mut out)?;
            // refused before anything changes: a row that doesn't come after this one, a contract not in the table
            assert!(!ran || stream.update_chain(*t, r, &mut out).is_err());
            assert!(stream.update_chain(*t + 1.0, &[(9, [1.0; 5])], &mut out).is_err());
        }
        Ok::<(), TickError>(())
    });
    res.unwrap();
    assert_eq!(allocs, 0, "{allocs} allocations in {} chain rows", live.len());
    assert!(stream.last_roll().is_some(), "the golden chain's roll filled in the rows checked");
}

/// LUC-160: a table of more than 64 contracts may reserve a row of all of them, and no more; such rows allocate
/// nothing.
#[test]
fn a_chain_row_of_every_contract() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/golden");
    let text = std::fs::read_to_string(dir.join("v26_futures_legs.weir-ir")).unwrap();
    let short = Program::from_ir(&text).unwrap();
    assert!(short.stream().reserve_chain(64, 64).is_ok());
    assert_eq!(short.stream().reserve_chain(65, 64).unwrap_err().to_string(), "more than 64 contract bars in one row");
    const N: usize = 100;
    let (first, last_trade, step) = (1_796_000_000_000_000.0, 1_805_463_000_000_000u64, 3_600_000_000u64);
    let mut wide = String::new();
    for line in text.lines() {
        if line.starts_with("chain ") {
            let head = line.rsplit_once(' ').unwrap().0;
            wide.push_str(&format!("{head} {N}\n"));
        } else {
            wide.push_str(&format!("{line}\n"));
        }
        if line.starts_with("contract 1 ") {
            for k in 2..N {
                let at = last_trade + k as u64 * step;
                wide.push_str(&format!("contract {k} X{k} {at} nan {} {}\n", at - 20 * step, at - 200 * step));
            }
        }
    }
    let program = Program::from_ir(&wide).unwrap();
    let mut stream = program.stream();
    let mut out = vec![0.0; program.outputs().len()];
    let row: Vec<(usize, [f64; 5])> = (0..N).map(|k| (k, [21_000.0, 21_001.0, 20_999.0, 21_000.0, 1.0])).collect();
    assert!(stream.update_chain(first, &row[..5], &mut out).is_err(), "4 bars until reserved");
    assert_eq!(stream.reserve_chain(N + 1, 64).unwrap_err().to_string(), "more than 100 contract bars in one row");
    stream.reserve_chain(N, 64).unwrap();
    stream.reserve_time_windows(10);
    let (res, allocs) = allocations(|| {
        for i in 0..5 {
            assert!(stream.update_chain(first + (i * step) as f64, &row, &mut out)?);
        }
        Ok::<(), TickError>(())
    });
    res.unwrap();
    assert_eq!(allocs, 0, "{allocs} allocations in rows of {N} bars");
}
