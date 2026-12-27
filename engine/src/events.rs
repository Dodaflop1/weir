//! Event inputs (design 0023, phase 3): tables of events, each with the time it
//! became known, joined to the rows causally by construction. Mirrors the
//! event code of `python/weir/engine_py.py` (`PeriodState`, `EventReads`,
//! `EventCursor`, `EventSource`) operation for operation, so the two engines
//! agree bit for bit and read each other's snapshots.
//!
//! An event has an effective time `e` (`known_at + delay`, or the end of the
//! row that takes it if it was pushed late). Row `t`, ending at `end(t)` (`t +
//! bar`, or the close of the session containing `t`), sees exactly the events
//! with `e <= end(t)`, in order of (`e`, sequence) (§3.3); `at_open` reads see
//! those with `e <= t`. Each event steps the input's *event program* (the
//! event-clock nodes) once; the main program reads it through `ev` reads,
//! which the parser turns into extra input columns (`EvRead`).
//!
//! **The tick path.** `Source::push` and `Source::advance` never panic and
//! don't allocate while the queue holds no more events than it was reserved
//! for (`Stream::reserve_events`, 64 by default; a full queue is rejected
//! before anything changes). The documented exceptions, as for time windows:
//! a count window (`eps.count("90D")`) growing past the most times it has
//! held, and the revisions seen (one number per period of an input declared
//! with `revision=True`).
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable)]

use std::cmp::Ordering;
use std::collections::VecDeque;

use crate::calendar::Table;
use crate::cs::{planted, Bug};
use crate::ir::{load_ops, reserve_time_windows, save_ops, Op};
use crate::kernels::{clone_deque, clone_vec, Loaded, Neumaier, Overflow, NAN};
use crate::snapshot::{Reader, SnapshotError, Writer};
use crate::stream::run_row;

/// The snapshot tag of an event input's live state, written after the nodes (design 0023, D11).
pub(crate) const TAG_EVENTS: u8 = 45;
/// The snapshot tag of `evper`, the per-period ring of `first`, `latest` and `period_ago` (§3.5).
pub(crate) const TAG_PERIODS: u8 = 46;
/// The queue's capacity before any `reserve_events` (D11).
pub const DEFAULT_EVENT_CAPACITY: usize = 64;
/// The most periods `period_ago` may look back (Python's `period_ago` takes 0 to 10,000).
pub(crate) const MAX_PERIODS_AGO: usize = 10_000;
/// Every time is a whole number of microseconds below this in magnitude (§3.2).
pub(crate) const LIMIT: f64 = 9_007_199_254_740_992.0;

/// `ev` read kinds (§5.2): the value after the last visible event, `end(t) - e` of the last one, the visible
/// events (all, or those within a window), whether one arrived on the row, how many, and a sum over them.
pub(crate) const HELD: u8 = 0;
pub(crate) const AGE: u8 = 1;
pub(crate) const COUNT: u8 = 2;
pub(crate) const ARRIVED: u8 = 3;
pub(crate) const NEW_COUNT: u8 = 4;
pub(crate) const NEW_SUM: u8 = 5;
/// The `adjust` read (design 0020, IR 18): a channel of the adjust kernel of the `actions` input, in the order of
/// `ADJUST_CHANNELS` (Python's `events.ADJUST`).
pub(crate) const ADJUST: u8 = 6;
/// The adjust kernel's channels: the product of the splits `q`, of the rolls, the cash due on the row, and the row's
/// step (`q / roll` of the splits and rolls due on it).
pub(crate) const ADJUST_CHANNELS: usize = 4;
/// The channel after them (phase 5): the sum `g` of the difference rolls' gaps, of an input with a `gap` field.
pub(crate) const GAP: u8 = 4;
/// The snapshot tag of the adjust kernel's state, after its cursor's (design 0020, §6.4).
pub(crate) const TAG_ADJUST: u8 = 47;
/// The format byte after `TAG_ADJUST` (Python's `ADJUST_STATE_VERSION`).
pub(crate) const ADJUST_STATE_VERSION: u8 = 2;
/// The pending actions a lane may hold before any `reserve_actions` (design 0020, §6.1).
pub const DEFAULT_ACTION_CAPACITY: usize = 8;

// ------------------------------------------------------------ the period ring

/// `first` / `latest` / `period_ago` on a point-in-time table (§3.5): a ring of the last `n + 1` periods seen,
/// oldest first, each `[period, first print, latest revision]`. An event for a period in the ring revises its
/// latest value; a new newest period is appended (the oldest dropped when the ring is full); a first print for a
/// period between two in the ring is inserted in order; one older than a full ring is ignored. The output is
/// the period `n` before the newest: its first print (`which` 0) or its latest revision (1); NaN while the ring
/// has fewer periods. `PeriodState` in Python.
#[derive(Debug)]
pub struct Periods {
    n: usize,
    which: usize,
    /// Reserved for `n + 2` entries: an insertion into a full ring comes before its oldest entry is dropped.
    ring: Vec<[f64; 3]>,
}

/// Keeps the ring's room: every stream and lane starts as a clone of the parsed program (LUC-159).
impl Clone for Periods {
    fn clone(&self) -> Self {
        Periods { ring: clone_vec(&self.ring), ..*self }
    }
}

impl Periods {
    pub(crate) fn new(n: usize, which: usize) -> Self {
        Periods { n, which, ring: Vec::with_capacity(n + 2) }
    }

    #[inline]
    pub fn step(&mut self, x: f64, p: f64) -> f64 {
        let cap = self.n + 1;
        let ring = &mut self.ring;
        let mut j = 0;
        while j < ring.len() && ring[j][0] < p {
            j += 1;
        }
        if j < ring.len() && ring[j][0] == p {
            ring[j][2] = x;
        } else if j > 0 || ring.len() < cap {
            ring.insert(j, [p, x, x]);
            if ring.len() > cap {
                ring.remove(0);
            }
        }
        match ring.len().checked_sub(1 + self.n) {
            Some(i) => ring[i][1 + self.which],
            None => NAN,
        }
    }

    /// The ring: its length, then each period with its first and latest print.
    pub(crate) fn save(&self, w: &mut Writer) {
        w.usize(self.ring.len());
        for entry in &self.ring {
            for &v in entry {
                w.f64(v);
            }
        }
    }

    pub(crate) fn load(&mut self, r: &mut Reader) -> Loaded {
        let n = r.len(24)?;
        r.check(n <= self.n + 1, "a period ring longer than its capacity")?;
        self.ring.clear();
        for _ in 0..n {
            self.ring.push([r.f64()?, r.f64()?, r.f64()?]);
        }
        r.check(self.ring.windows(2).all(|a| a[0][0] < a[1][0]), "a period ring out of order")
    }
}

// ------------------------------------------------------------ declarations

/// How long a row is: a fixed `bar` in µs, or the session of a calendar table containing the row (§3.2).
#[derive(Clone, Debug)]
pub(crate) enum Bar {
    Fixed(f64),
    Session(Table),
}

/// One `field <id> <j> <name> <unit> [time] [tick=p/q]` line.
#[derive(Clone, Debug)]
pub(crate) struct FieldDecl {
    pub name: String,
    pub unit: String,
    pub time: bool,
    pub tick: Option<(u64, u64)>,
}

/// What a visibility (plain or `at_open`) of an input keeps, for the reads the program makes: the event-program
/// nodes it sums over (`new_sum`, in node order), its count windows (in µs, ascending), and whether the adjust
/// kernel reads it (design 0020: the plain visibility of the `actions` input).
#[derive(Clone, Debug, Default)]
pub(crate) struct Need {
    pub sums: Vec<usize>,
    pub windows: Vec<f64>,
    pub adjust: bool,
    /// Whether the input it reads has a `gap` field (difference rolls, design 0020, phase 5).
    pub gaps: bool,
}

// ------------------------------------------------------------ the adjust kernel (design 0020)

/// The adjust kernel of one lane (design 0020, §4.2 and §6.1; `AdjustState` in Python, operation for operation):
/// the actions visible but not yet effective, and the factors so far. An action (`effective`, split `q`, cash `D`,
/// `roll`) is taken when it becomes visible and is due on the first row starting at or after its `effective` time:
/// on that row `q` and `roll` multiply into their products and into the row's step (`q / roll`), and the cash
/// amounts are summed into the row's `D`, each first divided by the `q` of the splits due on the row that take effect
/// after it (`D` is per share trading on the row). Due actions are folded in order of `effective`, then in the order taken,
/// with `*`, `/` and `+` only. Every factor starts at 1 on the lane's first row (its start `first`): an action
/// effective at or before it is absorbed, whenever it becomes visible.
///
/// With `gaps` (phase 5, IR 33) an action has a fifth field, a roll's `gap` in price (new - old, 0 when none), added
/// into `g`, the offset of the back-adjusted prices; without it `g` stays 0 and a snapshot doesn't hold it.
///
/// `prev` and `exposed` are the memory of the live checks Weir's Python package makes (W0217, W0218): the last raw
/// close seen and the exposure held into the next row. The engine only keeps them, in snapshots.
///
/// The pending list holds at most `capacity` actions after a row (`Stream::reserve_actions`): a row that would
/// leave more is refused before anything changes (`TickError::ActionsFull`), and a backtest refuses its table at the
/// same row. It is reserved for `capacity` plus the actions one row can take, so it never allocates.
#[derive(Debug)]
pub(crate) struct Adjust {
    pub first: f64,
    pub q: f64,
    pub r: f64,
    pub d: f64,
    pub s: f64,
    pub g: f64,
    pub gaps: bool,
    /// Each with its sequence number in the order taken (not state: a restore numbers them in order).
    pending: Vec<([f64; 5], u64)>,
    seq: u64,
    pub prev: f64,
    pub exposed: f64,
    pub capacity: usize,
}

/// Keeps the pending list's room.
impl Clone for Adjust {
    fn clone(&self) -> Self {
        Adjust { pending: clone_vec(&self.pending), ..*self }
    }
}

impl Adjust {
    pub(crate) fn new(capacity: usize, takes: usize, gaps: bool) -> Self {
        Adjust { first: NAN, q: 1.0, r: 1.0, d: 0.0, s: 1.0, g: 0.0, gaps,
                 pending: Vec::with_capacity(capacity + takes), seq: 0, prev: NAN, exposed: 0.0, capacity }
    }

    /// Room for `capacity` pending actions, and `takes` more taken by one row before it settles. Allocates.
    pub(crate) fn reserve(&mut self, capacity: usize, takes: usize) {
        self.capacity = capacity;
        let want = capacity.max(self.pending.len()) + takes;
        self.pending.reserve(want.saturating_sub(self.pending.len()));
    }

    /// An action visible from this row: the event's fields `effective`, `split`, `cash`, `roll` and, with `gaps`, `gap`.
    #[inline]
    pub(crate) fn take(&mut self, fields: &[f64]) {
        if let [e, q, d, roll, ..] = *fields {
            let gap = if self.gaps { fields.get(4).copied().unwrap_or(NAN) } else { 0.0 };
            if planted(Bug::GapAddedWhenTaken) {
                self.g += gap;
            }
            self.pending.push(([e, q, d, roll, gap], self.seq));
            self.seq += 1;
        }
    }

    /// The row starting at `t`: apply what is due.
    #[inline]
    pub(crate) fn settle(&mut self, t: f64) {
        if self.first.is_nan() {
            self.first = t;
        }
        self.d = 0.0;
        self.s = 1.0;
        // a planted bug: every visible action due at once, whatever its effective time
        let t = if planted(Bug::ActionAppliedWhenVisible) { f64::INFINITY } else { t };
        // the due actions first, by `effective`, then in the order taken (Python's stable sort); the others keep
        // their order. An in-place sort by unique keys: O(n log n), no allocation, and only on a row with one due
        let due = self.pending.iter().filter(|(a, _)| a[0] <= t).count();
        if due == 0 {
            return;
        }
        self.pending.sort_unstable_by(|(a, i), (b, j)| {
            let (da, db) = (a[0] <= t, b[0] <= t);
            db.cmp(&da).then_with(|| if da { a[0].partial_cmp(&b[0]).unwrap_or(Ordering::Equal) } else {
                Ordering::Equal
            }).then(i.cmp(j))
        });
        // each cash amount in the row's shares: divided by the splits due on the row that take effect after it
        let (mut later, mut at) = (1.0, 1.0); // the splits after the action, and those at its own time and after
        let mut next = f64::NAN;
        for (a, _) in self.pending.iter_mut().take(due).rev() {
            if a[0] != next {
                later = at;
            }
            next = a[0];
            at *= a[1];
            if a[2] != 0.0 {
                a[2] /= later;
            }
        }
        let first = self.first;
        for (a, _) in self.pending.drain(..due) {
            if a[0] <= first {
                continue; // effective before the data starts: its first row already trades after it
            }
            self.q *= a[1];
            self.d += a[2];
            self.r *= a[3];
            self.s = self.s * a[1] / a[3];
            if !planted(Bug::GapAddedWhenTaken) {
                self.g += a[4];
            }
        }
    }

    /// The fields of an action a snapshot holds.
    fn width(&self) -> usize {
        if self.gaps { 5 } else { 4 }
    }

    /// The pending actions.
    pub(crate) fn pending(&self) -> usize {
        self.pending.len()
    }

    #[inline]
    pub(crate) fn read(&self, channel: f64) -> f64 {
        match channel as usize {
            0 => self.q,
            1 => self.r,
            2 => self.d,
            3 => self.s,
            4 => self.g,
            _ => NAN,
        }
    }

    pub(crate) fn save(&self, w: &mut Writer) {
        w.u8(TAG_ADJUST);
        w.u8(ADJUST_STATE_VERSION);
        for v in [self.first, self.q, self.r, self.d, self.s] {
            w.f64(v);
        }
        if planted(Bug::PendingActionsNotSaved) {
            w.usize(0); // a planted bug: the pending actions are lost on a restart
        } else {
            w.usize(self.pending.len());
            for (a, _) in &self.pending {
                for &v in &a[..self.width()] {
                    w.f64(v);
                }
            }
        }
        if self.gaps {
            w.f64(if planted(Bug::GapsNotSaved) { 0.0 } else { self.g });
        }
        w.f64(self.prev);
        w.f64(self.exposed);
    }

    pub(crate) fn load(&mut self, r: &mut Reader) -> Loaded {
        let tag = r.u8()?;
        r.check(tag == TAG_ADJUST, "the adjust kernel's state differs from the program's")?;
        let format = r.u8()?;
        r.check(format == ADJUST_STATE_VERSION, "the adjust kernel's state is of another format")?;
        self.first = r.f64()?;
        self.q = r.f64()?;
        self.r = r.f64()?;
        self.d = r.f64()?;
        self.s = r.f64()?;
        let width = self.width();
        let n = r.len(8 * width)?;
        self.pending.clear();
        for i in 0..n {
            let mut a = [0.0; 5];
            for v in &mut a[..width] {
                *v = r.f64()?;
            }
            self.pending.push((a, i as u64));
        }
        if self.gaps {
            self.g = r.f64()?;
        }
        self.seq = n as u64;
        r.check(self.pending.iter().all(|(a, _)| !a[0].is_nan()), "a pending action without an effective time")?;
        self.prev = r.f64()?;
        self.exposed = r.f64()?;
        Ok(())
    }
}

/// One event input: its `event` line, its `field` lines and its event program (`evprog`).
#[derive(Clone, Debug)]
pub(crate) struct EventDecl {
    pub name: String,
    pub global: bool,
    pub bar: Bar,
    pub delay: f64,
    pub period: bool,
    pub revision: bool,
    pub fields: Vec<FieldDecl>,
    /// The timestamp input whose rows it joins to: the program's one `time` input, or the `t <i>` of its line.
    pub t_input: usize,
    /// Whether the line names it (`t <i>`).
    pub t_named: bool,
    /// The event program: inputs are the fields, then `e`, then `period`.
    pub ops: Vec<Op>,
    /// What each visibility keeps; `None` for one the program never reads.
    pub needs: [Option<Need>; 2],
}

impl EventDecl {
    /// Values per event: the fields, then `period`, `revision`, the time the vendor gave and the live clock when
    /// it was pushed (NaN for history).
    pub fn width(&self) -> usize {
        self.fields.len() + 4
    }

    /// Whether the program reads `at_open` values of this input.
    pub fn reads_open(&self) -> bool {
        self.needs[1].is_some()
    }
}

/// One `ev` read of the main program (§5.2), which the parser turns into an input column after the program's
/// own: input, kind, event-program node (for `held` and `new_sum`), window in µs (for `count`, 0 for all), and
/// visibility (0 plain, 1 `at_open`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct EvRead {
    pub input: usize,
    pub kind: u8,
    pub node: usize,
    pub n: f64,
    pub mode: usize,
}

/// Why a row can't be joined to an event input (checked before anything changes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum RowError {
    /// Closer to the previous row than `bar`.
    TooClose { bar: f64 },
    /// Outside the session table's range.
    Range { lo: f64, hi: f64 },
    /// Outside every session.
    Outside,
    /// In the same session as the previous row.
    SameSession,
}

/// The close of the session containing `t`, or why there is none.
fn session_end(table: &Table, t: f64) -> Result<f64, RowError> {
    if !table.contains(t) {
        return Err(RowError::Range { lo: table.lo, hi: table.hi });
    }
    let mut c = table.locate(t);
    if !table.seek(&mut c, t) {
        return Err(RowError::Outside);
    }
    let at = table.at(&c);
    if at.start <= t {
        Ok(at.end)
    } else {
        Err(RowError::Outside)
    }
}

/// `end(t)` of a row at `t` that follows a row at `last` (`-inf` for none), after the checks a backtest makes
/// (§3.1): rows inside sessions, one per session, or no closer than `bar`.
pub(crate) fn row_end(bar: &Bar, t: f64, last: f64) -> Result<f64, RowError> {
    match bar {
        Bar::Fixed(b) => {
            if t - last < *b {
                return Err(RowError::TooClose { bar: *b });
            }
            Ok(t + b)
        }
        Bar::Session(table) => {
            let end = session_end(table, t)?;
            if last > f64::NEG_INFINITY && session_end(table, last) == Ok(end) {
                return Err(RowError::SameSession);
            }
            Ok(end)
        }
    }
}

// ------------------------------------------------------------ the column schedule

/// The column schedule's reads of one event input on one lane (`EventReads` in Python): `e` the events'
/// effective times (sorted), `cols` the event program's columns the reads need (`held` and `new_sum` nodes,
/// one value per event, `node_col` maps a node to its column). Row `r` sees the events `[0, vis)` with
/// `e <= h` (plain) or `e <= t` (`at_open`).
pub(crate) struct Reads<'a> {
    pub e: &'a [f64],
    pub cols: &'a [Vec<f64>],
    pub node_col: &'a [usize],
}

/// Per visibility, a forward cursor over the rows of one lane: where the visible events end, where the last
/// row's ended, and per count window where its events start.
#[derive(Clone, Debug, Default)]
pub(crate) struct ReadCursor {
    vis: usize,
    prev: usize,
    lo: Vec<usize>,
}

impl ReadCursor {
    pub fn new(windows: usize) -> Self {
        ReadCursor { vis: 0, prev: 0, lo: vec![0; windows] }
    }

    /// The events this row made visible: `[prev, vis)` in the table's order.
    pub fn new_events(&self) -> std::ops::Range<usize> {
        self.prev..self.vis
    }

    /// Move to the row whose bound (`end(t)`, or `t` for `at_open`) is `bound`: bounds never decrease.
    pub fn advance(&mut self, e: &[f64], bound: f64, windows: &[f64]) {
        self.prev = self.vis;
        while self.vis < e.len() && e[self.vis] <= bound {
            self.vis += 1;
        }
        for (lo, &w) in self.lo.iter_mut().zip(windows) {
            while *lo < self.vis && e[*lo] <= bound - w {
                *lo += 1;
            }
        }
    }
}

impl Reads<'_> {
    /// One read at the row `cur` is on, whose bound is `bound`; `windows` are the visibility's count windows.
    pub fn read(&self, cur: &ReadCursor, rd: &EvRead, bound: f64, windows: &[f64]) -> f64 {
        let (v, p) = (cur.vis, cur.prev);
        match rd.kind {
            HELD => {
                if v == 0 {
                    NAN
                } else {
                    self.cols[self.node_col[rd.node]][v - 1]
                }
            }
            AGE => {
                if v == 0 {
                    NAN
                } else {
                    bound - self.e[v - 1]
                }
            }
            COUNT => {
                if rd.n == 0.0 {
                    v as f64
                } else {
                    let j = windows.iter().position(|&w| w == rd.n).unwrap_or(0);
                    (v - cur.lo.get(j).copied().unwrap_or(0).min(v)) as f64
                }
            }
            ARRIVED => {
                if v > p {
                    1.0
                } else {
                    0.0
                }
            }
            NEW_COUNT => (v - p) as f64,
            _ => {
                let col = &self.cols[self.node_col[rd.node]];
                let (mut acc, mut any) = (Neumaier::default(), false);
                for &x in &col[p..v] {
                    if !x.is_nan() {
                        acc.add(x);
                        any = true;
                    }
                }
                if any {
                    acc.value()
                } else {
                    NAN
                }
            }
        }
    }
}

// ------------------------------------------------------------ the row schedule

/// What one lane needs to say what arrived since its own last row (D7): the cursor's count at that row, and each
/// `new_sum` node's compensated sum over the events taken since, in event order. `_Arrivals` in Python.
#[derive(Clone, Debug)]
struct Arrivals {
    prev: u64,
    sums: Vec<Neumaier>,
    seen: Vec<bool>,
}

impl Arrivals {
    fn new(n: usize) -> Self {
        Arrivals { prev: 0, sums: vec![Neumaier::default(); n], seen: vec![false; n] }
    }

    #[inline]
    fn add(&mut self, vals: &[f64], nodes: &[usize]) {
        for (j, &node) in nodes.iter().enumerate() {
            let v = vals[node];
            if !v.is_nan() {
                self.sums[j].add(v);
                self.seen[j] = true;
            }
        }
    }

    #[inline]
    fn reset(&mut self, count: u64) {
        self.prev = count;
        self.sums.fill(Neumaier::default());
        self.seen.fill(false);
    }

    fn save(&self, w: &mut Writer) {
        w.u64(self.prev);
        for (s, &seen) in self.sums.iter().zip(&self.seen) {
            s.save(w);
            w.bool(seen);
        }
    }

    fn load(&mut self, r: &mut Reader, count: u64) -> Loaded {
        self.prev = r.u64()?;
        r.check(self.prev <= count, "a lane's arrival count beyond the cursor's")?;
        for (s, seen) in self.sums.iter_mut().zip(&mut self.seen) {
            s.load(r)?;
            *seen = r.bool()?;
        }
        Ok(())
    }
}

/// One visibility (plain or `at_open`) of one event input (§3.3): the event program stepped once per event, in
/// (`e`, sequence) order, the count windows, and per lane reading it what arrived since that lane's last row. A
/// per-instrument input has a cursor per lane, read by that lane; a global input on a panel one cursor read by
/// every lane (`shared`), which keeps the arrivals since the first event for lanes that list later (D7).
/// `EventCursor` in Python; its reads agree with `Reads` bit for bit.
#[derive(Debug)]
struct Cursor {
    ops: Vec<Op>,
    vals: Vec<f64>,
    last_e: f64,
    count: u64,
    h: f64,
    sum_nodes: Vec<usize>,
    windows: Vec<(f64, VecDeque<f64>)>,
    start: Option<Arrivals>,
    lanes: Vec<Arrivals>,
    /// The adjust kernel reading this cursor's events (design 0020).
    adjust: Option<Adjust>,
}

/// Keeps the count windows' room.
impl Clone for Cursor {
    fn clone(&self) -> Self {
        Cursor {
            ops: self.ops.clone(),
            vals: self.vals.clone(),
            sum_nodes: self.sum_nodes.clone(),
            windows: self.windows.iter().map(|(w, dq)| (*w, clone_deque(dq, dq.capacity()))).collect(),
            start: self.start.clone(),
            lanes: self.lanes.clone(),
            adjust: self.adjust.clone(),
            ..*self
        }
    }
}

impl Cursor {
    fn new(ops: &[Op], need: &Need, shared: bool, takes: usize) -> Self {
        let n = need.sums.len();
        Cursor {
            ops: ops.to_vec(),
            vals: vec![NAN; ops.len()],
            last_e: NAN,
            count: 0,
            h: NAN,
            sum_nodes: need.sums.clone(),
            windows: need.windows.iter().map(|&w| (w, VecDeque::new())).collect(),
            start: shared.then(|| Arrivals::new(n)),
            lanes: if shared { Vec::new() } else { vec![Arrivals::new(n)] },
            adjust: need.adjust.then(|| Adjust::new(DEFAULT_ACTION_CAPACITY, takes, need.gaps)),
        }
    }

    /// A lane listing: what arrived before its first row is every event so far.
    fn add_lane(&mut self) {
        if let Some(start) = &self.start {
            self.lanes.push(start.clone());
        }
    }

    /// Step 2 of §3.3 for one event: its program's inputs are its fields, then `e`, then `period`.
    #[inline]
    fn take(&mut self, e: f64, inputs: &[f64], overflow: &mut Overflow) {
        run_row(&mut self.ops, &mut self.vals, inputs, overflow, 0);
        if let Some(adj) = &mut self.adjust {
            adj.take(inputs);
        }
        for a in &mut self.lanes {
            a.add(&self.vals, &self.sum_nodes);
        }
        if let Some(a) = &mut self.start {
            a.add(&self.vals, &self.sum_nodes);
        }
        for (_, dq) in &mut self.windows {
            dq.push_back(e);
        }
        self.last_e = e;
        self.count += 1;
    }

    /// Step 3: the row's horizon, and the count windows' times `<= h - window` dropped.
    #[inline]
    fn expire(&mut self, h: f64) {
        self.h = h;
        for (w, dq) in &mut self.windows {
            while dq.front().map_or(false, |&x| x <= h - *w) {
                dq.pop_front();
            }
        }
    }

    #[inline]
    fn read(&self, lane: usize, kind: u8, node: usize, n: f64) -> f64 {
        match kind {
            ADJUST => self.adjust.as_ref().map_or(NAN, |a| a.read(n)),
            HELD => {
                if self.count > 0 {
                    self.vals.get(node).copied().unwrap_or(NAN)
                } else {
                    NAN
                }
            }
            AGE => {
                if self.count > 0 {
                    self.h - self.last_e
                } else {
                    NAN
                }
            }
            COUNT => {
                if n == 0.0 {
                    self.count as f64
                } else {
                    self.windows.iter().find(|(w, _)| *w == n).map_or(0.0, |(_, dq)| dq.len() as f64)
                }
            }
            _ => {
                let a = match self.lanes.get(lane) {
                    Some(a) => a,
                    None => return NAN,
                };
                match kind {
                    ARRIVED => {
                        if self.count > a.prev {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    NEW_COUNT => (self.count - a.prev) as f64,
                    _ => match self.sum_nodes.iter().position(|&s| s == node) {
                        Some(j) if a.seen[j] => a.sums[j].value(),
                        _ => NAN,
                    },
                }
            }
        }
    }

    /// After the lane's row has read: the next row's arrivals start here.
    #[inline]
    fn done(&mut self, lane: usize) {
        let count = self.count;
        if let Some(a) = self.lanes.get_mut(lane) {
            a.reset(count);
        }
    }

    fn reserve(&mut self, n: usize) {
        for (_, dq) in &mut self.windows {
            dq.reserve(n.saturating_sub(dq.len()));
        }
        reserve_time_windows(&mut self.ops, n);
    }

    fn save(&self, w: &mut Writer) {
        save_ops(&self.ops, w);
        w.f64s(&self.vals);
        w.f64(self.last_e);
        w.u64(self.count);
        w.f64(self.h);
        for (_, dq) in &self.windows {
            w.usize(dq.len());
            for &x in dq {
                w.f64(x);
            }
        }
        for a in self.start.iter().chain(&self.lanes) {
            a.save(w);
        }
        if let Some(adj) = &self.adjust {
            adj.save(w);
        }
    }

    /// Load what `save` wrote into a fresh cursor with as many lanes.
    fn load(&mut self, r: &mut Reader) -> Loaded {
        load_ops(&mut self.ops, r)?;
        r.f64s_into(&mut self.vals)?;
        self.last_e = r.f64()?;
        self.count = r.u64()?;
        r.check((self.count == 0) == self.last_e.is_nan(), "an event cursor's last time and count disagree")?;
        self.h = r.f64()?;
        let count = self.count;
        for (_, dq) in &mut self.windows {
            let n = r.len(8)?;
            dq.clear();
            for _ in 0..n {
                dq.push_back(r.f64()?);
            }
            let sorted = dq.iter().zip(dq.iter().skip(1)).all(|(a, b)| a <= b);
            r.check(n as u64 <= count && sorted, "an event count window out of order")?;
        }
        for a in self.start.iter_mut().chain(&mut self.lanes) {
            a.load(r, count)?;
        }
        if let Some(adj) = &mut self.adjust {
            adj.load(r)?;
        }
        Ok(())
    }
}

/// Why a push was rejected (nothing changed).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum PushError {
    FieldCount { expected: usize, got: usize },
    Period,
    Time { known_at: f64 },
    WentBack { last: f64, got: f64 },
    Revision { period: f64, last: f64, got: f64 },
    Full { capacity: usize },
}

/// A queued event's times: `e` (NaN while it is late and not yet taken), its sequence number and the
/// `known_at` pushed.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Meta {
    pub e: f64,
    pub seq: u64,
    pub known_at: f64,
}

/// An event a row took, in the order taken: its times, whether the row made it late for `at_open` (pushed after
/// the row's open, though known before it), and where its values are in `Source::taken_vals`.
#[derive(Clone, Copy, Debug)]
pub struct Taken {
    /// The effective time it was used at.
    pub e: f64,
    /// Its sequence number.
    pub seq: u64,
    /// The `known_at` pushed.
    pub known_at: f64,
    /// Whether this row made it late (W0917): pushed after the row's open, though known before it.
    pub flagged: bool,
    at: usize,
}

/// Live state of one event input on one lane, or of a global input shared by a panel's lanes (D10, D11): the
/// queue of pushed events not yet visible, the events visible to the plain cursor but not yet to `at_open`'s, a
/// cursor per visibility the program reads, and the highest revision pushed per period. `EventSource` in Python.
///
/// An event is late, and its `e` is the end of the row that takes it, when it was pushed after a row whose end
/// had already reached it (`e` is NaN until then), or, for a program that reads `at_open`, when it was pushed
/// after the row's open although known before it. A row takes its events in order of (`e`, sequence).
#[derive(Debug)]
pub(crate) struct Source {
    delay: f64,
    period: bool,
    nf: usize,
    width: usize,
    capacity: usize,
    queue: VecDeque<Meta>,
    qvals: VecDeque<f64>,
    opened: VecDeque<Meta>,
    ovals: VecDeque<f64>,
    cursors: [Option<Cursor>; 2],
    /// The end of the last row taken.
    pub h: f64,
    /// The last `known_at` pushed (an event log's `reported_known_at`).
    last_known: f64,
    /// Period -> the highest revision pushed, in period order.
    revisions: Vec<(f64, f64)>,
    taken: Vec<Taken>,
    taken_vals: Vec<f64>,
    inputs: Vec<f64>,
}

/// Keeps the room reserved for `capacity` events and for the revisions: a clone takes the pushes its source would,
/// without allocating.
impl Clone for Source {
    fn clone(&self) -> Self {
        Source {
            queue: clone_deque(&self.queue, self.queue.capacity()),
            qvals: clone_deque(&self.qvals, self.qvals.capacity()),
            opened: clone_deque(&self.opened, self.opened.capacity()),
            ovals: clone_deque(&self.ovals, self.ovals.capacity()),
            cursors: self.cursors.clone(),
            revisions: clone_vec(&self.revisions),
            taken: clone_vec(&self.taken),
            taken_vals: clone_vec(&self.taken_vals),
            inputs: self.inputs.clone(),
            ..*self
        }
    }
}

/// The `known_at` an event was pushed with: the time the vendor gave (`reported`), unless none is kept.
fn pushed_at(known_at: f64, reported: Option<&f64>) -> f64 {
    reported.copied().filter(|r| !r.is_nan()).unwrap_or(known_at)
}

impl Source {
    pub fn new(decl: &EventDecl, shared: bool, capacity: usize) -> Self {
        let (nf, width) = (decl.fields.len(), decl.width());
        let cursor = |m: usize| decl.needs[m].as_ref().map(|need| Cursor::new(&decl.ops, need, shared, capacity));
        Source {
            delay: decl.delay,
            period: decl.period,
            nf,
            width,
            capacity,
            queue: VecDeque::with_capacity(capacity),
            qvals: VecDeque::with_capacity(capacity * width),
            opened: VecDeque::with_capacity(2 * capacity),
            ovals: VecDeque::with_capacity(2 * capacity * width),
            cursors: [cursor(0), cursor(1)],
            h: f64::NEG_INFINITY,
            last_known: f64::NEG_INFINITY,
            revisions: Vec::with_capacity(if decl.revision { capacity } else { 0 }),
            taken: Vec::with_capacity(capacity),
            taken_vals: Vec::with_capacity(capacity * width),
            inputs: vec![NAN; nf + 2],
        }
    }

    /// Room for `n` queued events (and as many taken by one row, and waiting for `at_open`), and for the revisions
    /// of `n` periods. Allocates.
    pub fn reserve(&mut self, n: usize) {
        let n = n.max(self.queue.len());
        self.capacity = n;
        let w = self.width;
        self.queue.reserve(n.saturating_sub(self.queue.len()));
        self.qvals.reserve((n * w).saturating_sub(self.qvals.len()));
        self.opened.reserve((2 * n).saturating_sub(self.opened.len()));
        self.ovals.reserve((2 * n * w).saturating_sub(self.ovals.len()));
        self.taken.reserve(n.saturating_sub(self.taken.len()));
        self.taken_vals.reserve((n * w).saturating_sub(self.taken_vals.len()));
        self.revisions.reserve(n.saturating_sub(self.revisions.len()));
        if let Some(Some(c)) = self.cursors.first_mut() {
            if let Some(adj) = &mut c.adjust {
                let cap = adj.capacity;
                adj.reserve(cap, n);
            }
        }
    }

    /// The adjust kernel this source's events feed (design 0020), if any.
    pub fn adjust(&self) -> Option<&Adjust> {
        self.cursors[0].as_ref().and_then(|c| c.adjust.as_ref())
    }

    /// The adjust kernel, to write the live checks' memory into.
    pub fn adjust_mut(&mut self) -> Option<&mut Adjust> {
        self.cursors[0].as_mut().and_then(|c| c.adjust.as_mut())
    }

    /// Room for `n` pending actions in the adjust kernel (design 0020). Allocates.
    pub fn reserve_actions(&mut self, n: usize) {
        let takes = self.capacity;
        if let Some(adj) = self.adjust_mut() {
            adj.reserve(n, takes);
        }
    }

    /// The adjust kernel's pending actions after a row starting at `t` and ending at `h`, if it took its events
    /// (nothing changes): `Some((pending, capacity))` for a source the adjust kernel reads.
    pub fn actions_after(&self, t: f64, h: f64) -> Option<(usize, usize)> {
        let adj = self.adjust()?;
        let w = self.width;
        // the queue holds its late events, then on-time ones in order of `e`: the row takes a prefix
        let taken = self.queue.iter().take_while(|m| m.e.is_nan() || m.e <= h).count();
        // not yet effective: `!(e <= t)`, NaN included as in Python
        let later = |e: f64| e > t || e.is_nan();
        let queued = (0..taken).filter(|i| later(self.qvals.get(i * w).copied().unwrap_or(NAN))).count();
        Some((adj.pending.iter().filter(|(a, _)| later(a[0])).count() + queued, adj.capacity))
    }

    /// Room for `n` times in every count window (and points in the event program's time windows). Allocates.
    pub fn reserve_windows(&mut self, n: usize) {
        for c in self.cursors.iter_mut().flatten() {
            c.reserve(n);
        }
    }

    /// Reject a push before anything changes (§5.3's order): the field count (and a NaN period when the input
    /// declares one, D8), then `known_at` (whole µs below 2^53 with the delay, and not before the last one
    /// pushed), then, if `revisions`, a revision lower than one already pushed for the same period (D6), then the
    /// queue's room.
    pub fn check(&self, known_at: f64, values: &[f64], revisions: bool) -> Result<(), PushError> {
        if values.len() != self.width {
            return Err(PushError::FieldCount { expected: self.width, got: values.len() });
        }
        if self.period && values[self.nf].is_nan() {
            return Err(PushError::Period);
        }
        if !known_at.is_finite() || (known_at + self.delay).abs() >= LIMIT || known_at != known_at.floor() {
            return Err(PushError::Time { known_at });
        }
        if known_at < self.last_known {
            return Err(PushError::WentBack { last: self.last_known, got: known_at });
        }
        let (period, rev) = (values[self.nf], values[self.nf + 1]);
        if revisions && !rev.is_nan() {
            if let Some(&(_, last)) = self.revisions.iter().find(|(p, _)| *p == period) {
                if rev < last {
                    return Err(PushError::Revision { period, last, got: rev });
                }
            }
        }
        if self.queue.len() >= self.capacity {
            return Err(PushError::Full { capacity: self.capacity });
        }
        Ok(())
    }

    /// Design 0038: queue a checked event on time, whatever the last row's end (the chain stage's roll, known at
    /// its decision's end and due on its fill row); returns the last `known_at` before it.
    pub fn push_on_time(&mut self, seq: u64, known_at: f64, values: &[f64]) -> f64 {
        let prev = self.last_known;
        self.queue.push_back(Meta { e: known_at + self.delay, seq, known_at });
        self.qvals.extend(values.iter().copied());
        self.last_known = known_at;
        prev
    }

    /// Undo `push_on_time`.
    pub fn unpush(&mut self, prev: f64) {
        if self.queue.pop_back().is_some() {
            for _ in 0..self.width {
                self.qvals.pop_back();
            }
        }
        self.last_known = prev;
    }

    /// Queue a checked event; returns whether it is late.
    pub fn push(&mut self, seq: u64, known_at: f64, values: &[f64]) -> bool {
        let e = known_at + self.delay;
        let late = e <= self.h;
        // an action of an event log that no row had taken is on time here, with a time after the last row's end: a late
        // one pushed after it goes before it, with the other late events, and an on-time one in order of `e`
        let after = self.queue.iter().rev().take_while(|m| !m.e.is_nan() && (late || m.e > e)).count();
        self.queue.push_back(Meta { e: if late { NAN } else { e }, seq, known_at });
        self.qvals.extend(values.iter().copied());
        if after > 0 {
            let (n, w) = (self.queue.len(), self.width);
            self.queue.make_contiguous()[n - 1 - after..].rotate_right(1);
            self.qvals.make_contiguous()[(n - 1 - after) * w..].rotate_right(w);
        }
        // an event log's `known_at` of a late event is the time it was used at: the last push is the time pushed
        self.last_known = self.last_known.max(pushed_at(known_at, values.get(self.nf + 2)));
        let (p, rev) = (values[self.nf], values[self.nf + 1]);
        if !rev.is_nan() && !p.is_nan() {
            // `-0.0` and `0.0` are one period, as in Python's dict (which keeps the first key)
            match self.revisions.binary_search_by(|(q, _)| q.partial_cmp(&p).unwrap_or(std::cmp::Ordering::Less)) {
                Ok(i) => self.revisions[i].1 = self.revisions[i].1.max(rev),
                Err(i) => self.revisions.insert(i, (p, rev)),
            }
        }
        late
    }

    /// A lane listing (a shared source only): its arrivals start from every event so far.
    pub fn add_lane(&mut self) {
        for c in self.cursors.iter_mut().flatten() {
            c.add_lane();
        }
    }

    fn take(cursor: &mut Cursor, inputs: &mut [f64], nf: usize, e: f64, vals: &[f64], overflow: &mut Overflow) {
        inputs[..nf].copy_from_slice(&vals[..nf]);
        inputs[nf] = e;
        inputs[nf + 1] = vals[nf];
        cursor.take(e, inputs, overflow);
    }

    /// Steps 1 to 3 of §3.3 for a row starting at `t` and ending at `h`: late events take `e = h`, every queued
    /// event with `e <= h` is taken in order of (`e`, sequence), then `at_open`'s cursor takes those with
    /// `e <= t`. The events taken are in `taken` until the next row.
    pub fn advance(&mut self, t: f64, h: f64, overflow: &mut Overflow) {
        let (nf, w) = (self.nf, self.width);
        let opening = self.cursors[1].is_some();
        self.taken.clear();
        self.taken_vals.clear();
        // the queue holds its late events, then on-time ones in order of `e`: walk only those taken
        while let Some(&m) = self.queue.front() {
            if !(m.e.is_nan() || m.e <= h) {
                break;
            }
            let at = self.taken_vals.len();
            for _ in 0..w {
                self.taken_vals.push(self.qvals.pop_front().unwrap_or(NAN));
            }
            self.queue.pop_front();
            let mut ev = Taken { e: m.e, seq: m.seq, known_at: m.known_at, flagged: false, at };
            if ev.e.is_nan() {
                ev.e = h;
            } else if opening && ev.e <= t && self.taken_vals[at + nf + 3] > t {
                ev.e = h;
                ev.flagged = true;
            }
            self.taken.push(ev);
        }
        self.taken.sort_unstable_by(|a, b| a.e.total_cmp(&b.e).then(a.seq.cmp(&b.seq)));
        let [plain, open] = &mut self.cursors;
        for ev in &self.taken {
            let vals = &self.taken_vals[ev.at..ev.at + w];
            if let Some(c) = plain {
                Self::take(c, &mut self.inputs, nf, ev.e, vals, overflow);
            }
            if open.is_some() {
                self.opened.push_back(Meta { e: ev.e, seq: ev.seq, known_at: ev.known_at });
                self.ovals.extend(vals.iter().copied());
            }
        }
        if let Some(c) = plain {
            c.expire(h);
            if let Some(adj) = &mut c.adjust {
                adj.settle(t);
            }
        }
        if let Some(c) = open {
            while let Some(&m) = self.opened.front() {
                if m.e > t {
                    break;
                }
                self.opened.pop_front();
                for v in self.inputs.iter_mut().take(nf) {
                    *v = self.ovals.pop_front().unwrap_or(NAN);
                }
                let period = self.ovals.pop_front().unwrap_or(NAN);
                for _ in nf + 1..w {
                    self.ovals.pop_front();
                }
                self.inputs[nf] = m.e;
                self.inputs[nf + 1] = period;
                c.take(m.e, &self.inputs, overflow);
            }
            c.expire(t);
        }
        self.h = h;
    }

    /// A planted bug's step (§6): the plain cursor takes the last row's events once more.
    pub fn retake(&mut self, overflow: &mut Overflow) {
        let (nf, w) = (self.nf, self.width);
        if let Some(c) = &mut self.cursors[0] {
            for ev in &self.taken {
                Self::take(c, &mut self.inputs, nf, ev.e, &self.taken_vals[ev.at..ev.at + w], overflow);
            }
        }
    }

    #[inline]
    pub fn read(&self, mode: usize, lane: usize, kind: u8, node: usize, n: f64) -> f64 {
        match self.cursors.get(mode) {
            Some(Some(c)) => c.read(lane, kind, node, n),
            _ => NAN,
        }
    }

    #[inline]
    pub fn done(&mut self, lane: usize) {
        for c in self.cursors.iter_mut().flatten() {
            c.done(lane);
        }
    }

    /// The events the last row took, in the order taken.
    pub fn taken(&self) -> &[Taken] {
        &self.taken
    }

    /// The values of an event `taken` lists: its fields, then `period`, `revision`, the time pushed and the clock.
    pub fn taken_values(&self, ev: &Taken) -> &[f64] {
        self.taken_vals.get(ev.at..ev.at + self.width).unwrap_or(&[])
    }

    /// Forget the events the last row took (a panel's lane that isn't in the next cross-section).
    pub fn clear_taken(&mut self) {
        self.taken.clear();
        self.taken_vals.clear();
    }

    /// The events queued, not yet taken by a row.
    pub fn queued(&self) -> usize {
        self.queue.len()
    }

    fn save_events(&self, w: &mut Writer, metas: &VecDeque<Meta>, vals: &VecDeque<f64>) {
        w.usize(metas.len());
        let width = self.width;
        for (i, m) in metas.iter().enumerate() {
            w.f64(m.e);
            w.u64(m.seq);
            w.f64(m.known_at);
            for v in vals.range(i * width..(i + 1) * width) {
                w.f64(*v);
            }
        }
    }

    /// Events written by `save_events`: the queue holds late events (`e` NaN) and then on-time ones in order of
    /// `e` and `known_at`; the events waiting for `at_open` all have their `e`, in order.
    fn load_events(&self, r: &mut Reader, queue: bool, metas: &mut VecDeque<Meta>, vals: &mut VecDeque<f64>) -> Loaded {
        let n = r.len(8 * (3 + self.width))?;
        metas.clear();
        vals.clear();
        for _ in 0..n {
            let (e, seq, known_at) = (r.f64()?, r.u64()?, r.f64()?);
            for _ in 0..self.width {
                vals.push_back(r.f64()?);
            }
            let prev = metas.back().copied();
            r.check(!known_at.is_nan(), "a queued event without a known_at")?;
            if e.is_nan() {
                r.check(queue && prev.map_or(true, |p| p.e.is_nan()), "a late event out of place")?;
            } else {
                r.check(prev.map_or(true, |p| p.e.is_nan() || p.e <= e), "queued events out of order")?;
            }
            if let (true, Some(p)) = (queue, prev) {
                // late events of an event log keep its times, those pushed after it theirs
                let back = |i: usize| vals.len().checked_sub(i).and_then(|j| vals.get(j));
                let (last, this) = (back(2 * self.width - self.nf - 2), back(self.width - self.nf - 2));
                let pushed = pushed_at(p.known_at, last) <= pushed_at(known_at, this);
                r.check(p.known_at <= known_at || (e.is_nan() && pushed), "queued events out of order")?;
            }
            metas.push_back(Meta { e, seq, known_at });
        }
        Ok(())
    }

    /// The queue, the events waiting for `at_open`, the last row's end, the last `known_at` pushed, the revisions
    /// by period, then each cursor (D11).
    pub fn save(&self, w: &mut Writer) {
        w.u8(TAG_EVENTS);
        w.f64(self.h);
        w.f64(self.last_known);
        if planted(Bug::EventQueueNotSaved) {
            // a planted bug (§6): the pending events are lost on a restart
            self.save_events(w, &VecDeque::new(), &VecDeque::new());
        } else {
            self.save_events(w, &self.queue, &self.qvals);
        }
        self.save_events(w, &self.opened, &self.ovals);
        w.usize(self.revisions.len());
        for &(p, rev) in &self.revisions {
            w.f64(p);
            w.f64(rev);
        }
        for c in self.cursors.iter().flatten() {
            c.save(w);
        }
    }

    /// Load what `save` wrote into a fresh source of the same input (as many lanes, for a shared one).
    pub fn load(&mut self, r: &mut Reader) -> Result<(), SnapshotError> {
        let tag = r.u8()?;
        r.check(tag == TAG_EVENTS, "an event input's state differs from the program's")?;
        self.h = r.f64()?;
        self.last_known = r.f64()?;
        let (mut q, mut qv, mut o, mut ov) = (VecDeque::new(), VecDeque::new(), VecDeque::new(), VecDeque::new());
        self.load_events(r, true, &mut q, &mut qv)?;
        self.load_events(r, false, &mut o, &mut ov)?;
        let last = self.last_known;
        let reported = |i: usize| qv.get(i * self.width + self.nf + 2);
        r.check(q.iter().enumerate().all(|(i, m)| pushed_at(m.known_at, reported(i)) <= last), "a queued event after the last push")?;
        let n = r.len(16)?;
        let mut revisions = Vec::with_capacity(n);
        for _ in 0..n {
            revisions.push((r.f64()?, r.f64()?));
        }
        r.check(revisions.windows(2).all(|a| a[0].0 < a[1].0), "revisions out of order")?;
        (self.queue, self.qvals, self.opened, self.ovals, self.revisions) = (q, qv, o, ov, revisions);
        let capacity = self.capacity.max(self.queue.len()).max(self.opened.len());
        self.reserve(capacity);
        for c in self.cursors.iter_mut().flatten() {
            c.load(r)?;
        }
        Ok(())
    }
}
