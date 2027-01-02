//! Event inputs in the public API (design 0023, phase 3): what a [`Program`]
//! declares, pushing events to a [`Stream`] or a [`PanelStream`], and the
//! backtests that take event tables. The kernels are in `events.rs`.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable)]

use crate::events::{row_end, Adjust, Bar, EvRead, EventDecl, PushError, ReadCursor, Reads, RowError, Source, Taken,
                    ADJUST, DEFAULT_ACTION_CAPACITY, DEFAULT_EVENT_CAPACITY, HELD, LIMIT, NEW_SUM};
use crate::ir::Ir;
use crate::kernels::{Overflow, NAN};
use crate::snapshot::{Reader, SnapshotError, Writer};
use crate::stream::run_row;
use crate::cs::{planted, Bug};
use crate::panel::AbsentFill;
use crate::{batch, panel, Overflows, PanelOverflows, PanelStream, Program, Stream, TickError};

// ------------------------------------------------------------ declarations

/// One field of an [`EventInput`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EventField {
    pub(crate) name: String,
    pub(crate) unit: String,
    pub(crate) is_time: bool,
    pub(crate) tick: Option<(u64, u64)>,
}

impl EventField {
    /// The field's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Its unit, e.g. `"Price"`.
    pub fn unit(&self) -> &str {
        &self.unit
    }

    /// Whether it is a time (µs since the epoch).
    pub fn is_time(&self) -> bool {
        self.is_time
    }

    /// A ticked price's tick `(p, q)`: its values are whole tick counts, as an input's.
    pub fn tick(&self) -> Option<(u64, u64)> {
        self.tick
    }
}

/// One event input of a [`Program`] (design 0023): a table of events, each
/// with the time it became known (`known_at`), its fields, and, if declared,
/// the end of the `period` it describes and its `revision`.
///
/// An event pushed at `known_at` has the effective time `e = known_at +
/// delay`, and becomes visible on the first row whose end reaches it: `t +
/// bar >= e`, or the close of the session containing `t` for a session bar.
#[derive(Clone, Debug, PartialEq)]
pub struct EventInput {
    pub(crate) name: String,
    pub(crate) fields: Vec<EventField>,
    pub(crate) global: bool,
    pub(crate) period: bool,
    pub(crate) revision: bool,
    pub(crate) bar: Option<f64>,
    pub(crate) delay: f64,
    pub(crate) time_input: usize,
}

impl EventInput {
    pub(crate) fn of(d: &EventDecl) -> Self {
        EventInput {
            name: d.name.clone(),
            fields: d.fields.iter()
                .map(|f| EventField { name: f.name.clone(), unit: f.unit.clone(), is_time: f.time, tick: f.tick })
                .collect(),
            global: d.global,
            period: d.period,
            revision: d.revision,
            bar: match d.bar {
                Bar::Fixed(b) => Some(b),
                Bar::Session(_) => None,
            },
            delay: d.delay,
            time_input: d.t_input,
        }
    }

    /// Its name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Its fields, in the order `push_event` takes them.
    pub fn fields(&self) -> &[EventField] {
        &self.fields
    }

    /// Whether it is one table for every instrument of a panel (`scope="global"`), rather than one per instrument.
    pub fn is_global(&self) -> bool {
        self.global
    }

    /// Whether its events carry the end of the period they describe (pushed after the fields).
    pub fn has_period(&self) -> bool {
        self.period
    }

    /// Whether its events carry a revision number (pushed after the period).
    pub fn has_revision(&self) -> bool {
        self.revision
    }

    /// The rows' length in µs; `None` for `bar="session"`, whose rows end at their session's close.
    pub fn bar(&self) -> Option<f64> {
        self.bar
    }

    /// The delay added to every `known_at`, in µs.
    pub fn delay(&self) -> f64 {
        self.delay
    }

    /// The timestamp input whose rows its events join.
    pub fn time_input(&self) -> usize {
        self.time_input
    }

    /// How many values [`Stream::push_event`] takes: the fields, then the period and the revision if declared.
    pub fn values(&self) -> usize {
        self.fields.len() + usize::from(self.period) + usize::from(self.revision)
    }
}

/// What a push did: the event's sequence number (its place among events with the same time) and whether it is
/// late (pushed after a row whose end had already reached it: it will be applied, at the end of the next row,
/// which becomes its time; W0917).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct EventPush {
    /// The input's sequence number given to the event.
    pub seq: u64,
    /// Whether it is late.
    pub late: bool,
}

/// An event the last row took (or cross-section, for one lane), in the order it was applied: what a live process
/// logs so that a backtest of its log reproduces it.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct TakenEvent<'a> {
    /// The effective time it was applied at: `known_at + delay`, or the end of this row for a late event.
    pub e: f64,
    /// Its sequence number.
    pub seq: u64,
    /// The `known_at` pushed.
    pub known_at: f64,
    /// Whether this row made it late (W0917): pushed after the row's open (by the clock given to
    /// [`Stream::push_event_at`]), though known before it, in a program that reads `at_open` values.
    pub late_for_open: bool,
    /// Its fields, then its period, its revision (NaN when not declared), the time the vendor gave and the clock
    /// when it was pushed (NaN for none).
    pub values: &'a [f64],
}

fn taken_view<'a>(src: &'a Source, ev: &Taken) -> TakenEvent<'a> {
    TakenEvent { e: ev.e, seq: ev.seq, known_at: ev.known_at, late_for_open: ev.flagged, values: src.taken_values(ev) }
}

/// Why a row couldn't be joined to an event input ([`TickError::EventRow`]).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum EventRowReason {
    /// The row comes closer to the previous one than the input's `bar` (in µs): a longer `bar` than the rows
    /// would make events visible early.
    TooClose {
        /// The bar.
        bar: f64,
    },
    /// The row is outside the range of the input's session calendar (`lo <= t < hi`).
    CalendarRange {
        /// The start of the range.
        lo: f64,
        /// Its end (excluded).
        hi: f64,
    },
    /// The row is outside every session of the input's calendar: with `bar="session"`, rows start inside their
    /// session.
    OutsideSession,
    /// The row is in the same session as the previous one: `bar="session"` declares one row per session.
    SameSession,
}

/// Why a cross-section was rejected for a global event input, which is one state for every lane ([`TickError::GlobalEventRows`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GlobalEventReason {
    /// The lanes of a cross-section must end their rows at the same time.
    EndsDiffer,
    /// A program that reads the input's `at_open` values needs the lanes to start their rows at the same time.
    StartsDiffer,
    /// Each cross-section must end its rows after the previous one's.
    NotAfter,
}

/// One event input's table for [`Program::backtest_events`]: one entry per event, in any order of time (they are
/// sorted by `known_at + delay`; the table's order breaks ties).
#[derive(Clone, Copy, Debug)]
pub struct EventColumns<'a> {
    /// When each event became known, in µs (whole, below 2^53 with the delay).
    pub known_at: &'a [f64],
    /// One column per declared field, in order.
    pub fields: &'a [&'a [f64]],
    /// The period each describes, when declared (never NaN).
    pub period: Option<&'a [f64]>,
    /// The revision numbers, when declared: they must not go down within a period, in `known_at` order. `None`
    /// skips the check (outputs don't depend on it).
    pub revision: Option<&'a [f64]>,
    /// On a panel, a per-instrument input's lane for each event; `None` otherwise.
    pub lane: Option<&'a [usize]>,
}

fn row_error(ev: usize, input: usize, lane: Option<usize>, row: Option<usize>, last: f64, got: f64, e: RowError)
             -> TickError {
    let reason = match e {
        RowError::TooClose { bar } => EventRowReason::TooClose { bar },
        RowError::Range { lo, hi } => EventRowReason::CalendarRange { lo, hi },
        RowError::Outside => EventRowReason::OutsideSession,
        RowError::SameSession => EventRowReason::SameSession,
    };
    TickError::EventRow { event: ev, input, lane, row, last, got, reason }
}

fn push_error(input: usize, e: PushError) -> TickError {
    match e {
        PushError::FieldCount { expected, got } => TickError::EventValues { input, expected, got },
        PushError::Period => TickError::EventPeriod { event: input, row: None },
        PushError::Time { known_at } => TickError::EventTime { input, row: None, known_at },
        PushError::WentBack { last, got } => TickError::EventTimeWentBack { input, last, got },
        PushError::Revision { period, last, got } => TickError::EventRevision { input, row: None, period, last, got },
        PushError::Full { capacity } => TickError::EventQueueFull { input, capacity },
    }
}

/// An action's fields are valid (design 0020, `weir.actions.validate` and Python's time fields): `effective` whole
/// microseconds of at most 2^53 in magnitude, `split` and `roll` finite and positive, `cash` finite and at
/// least 0, and `gap` (phase 5, an input that has it) finite.
///
/// A program that trades a futures chain (design 0038) takes its actions from the chain stage only, whose roll may
/// have no factor (NaN, §3.4): `chain` allows that one value.
fn check_action(input: usize, row: Option<usize>, fields: &mut dyn Iterator<Item = f64>, chain: bool)
                -> Result<(), TickError> {
    for (field, v) in fields.enumerate() {
        if chain && field == 3 && v.is_nan() {
            continue;
        }
        let ok = v.is_finite() && match field {
            0 => v == v.floor() && v.abs() <= LIMIT,
            2 => v >= 0.0,
            4 => true, // a difference roll's gap (phase 5): any finite price, 0 for none
            _ => v > 0.0,
        };
        if !ok {
            return Err(TickError::ActionValue { input, row, field, value: v });
        }
    }
    Ok(())
}

/// The full values of a push: the fields, then the period and revision (NaN when not declared), the time the
/// vendor gave (`known_at`) and the clock when pushed.
fn full_values(d: &EventDecl, input: usize, known_at: f64, values: &[f64], clock: f64, out: &mut [f64])
               -> Result<(), TickError> {
    let nf = d.fields.len();
    let expected = nf + usize::from(d.period) + usize::from(d.revision);
    if values.len() != expected {
        return Err(TickError::EventValues { input, expected, got: values.len() });
    }
    out[..nf].copy_from_slice(&values[..nf]);
    out[nf] = if d.period { values[nf] } else { NAN };
    out[nf + 1] = if d.revision { values[nf + usize::from(d.period)] } else { NAN };
    out[nf + 2] = known_at;
    out[nf + 3] = clock;
    Ok(())
}

/// Read every `ev` of a row into `ext[n_inputs..]`: `source(k)` gives input k's source and the lane's index in it.
#[inline]
fn fill_reads<'s>(reads: &[EvRead], ext: &mut [f64], source: impl Fn(usize) -> Option<(&'s Source, usize)>) {
    for (x, rd) in ext.iter_mut().zip(reads) {
        *x = match source(rd.input) {
            Some((src, lane)) => src.read(rd.mode, lane, rd.kind, rd.node, rd.n),
            None => NAN,
        };
    }
}

// ------------------------------------------------------------ one instrument, live

/// A [`Stream`]'s event inputs: a source per input, the next sequence number of each, the row widened with its
/// `ev` reads, and the ends of the row being accepted.
#[derive(Clone, Debug)]
pub(crate) struct StreamEvents {
    sources: Vec<Source>,
    next_seq: Vec<u64>,
    ext: Vec<f64>,
    ends: Vec<(f64, f64)>,
    end: f64,
    scratch: Vec<f64>,
}

impl StreamEvents {
    pub(crate) fn new(ir: &Ir) -> Option<Box<Self>> {
        if ir.events.is_empty() {
            return None;
        }
        Some(Box::new(StreamEvents {
            sources: ir.events.iter().map(|d| Source::new(d, false, DEFAULT_EVENT_CAPACITY)).collect(),
            next_seq: vec![0; ir.events.len()],
            ext: vec![NAN; ir.width()],
            ends: vec![(NAN, NAN); ir.events.len()],
            end: NAN,
            scratch: vec![NAN; ir.events.iter().map(EventDecl::width).max().unwrap_or(0)],
        }))
    }
}

/// Each event input's `(t, end(t))` for the row `values`, against the last accepted timestamps (`last`, one
/// per time input): nothing changes. `ends` gets one pair per input.
fn row_ends(ir: &Ir, time_inputs: &[usize], values: &[f64], last: &[f64], lane: Option<usize>, row: Option<usize>,
            ends: &mut [(f64, f64)]) -> Result<(), TickError> {
    for ((k, d), out) in ir.events.iter().enumerate().zip(ends.iter_mut()) {
        let t = values[d.t_input];
        let prev = time_inputs.iter().position(|&i| i == d.t_input).and_then(|p| last.get(p).copied())
            .unwrap_or(f64::NEG_INFINITY);
        let h = row_end(&d.bar, t, prev).map_err(|e| row_error(k, d.t_input, lane, row, prev, t, e))?;
        *out = (t, h);
    }
    Ok(())
}

impl StreamEvents {
    /// The event part of `Stream::accept`: the row's ends, checked, before anything changes.
    pub(crate) fn accept(&mut self, ir: &Ir, time_inputs: &[usize], inputs: &[f64], last: &[f64])
                         -> Result<(), TickError> {
        row_ends(ir, time_inputs, inputs, last, None, None, &mut self.ends)?;
        for (k, (src, &(t, h))) in self.sources.iter().zip(&self.ends).enumerate() {
            actions_fit(src, k, None, t, h)?;
        }
        Ok(())
    }

    /// The checks of row `row` of a history, whose previous timestamps are `last`.
    pub(crate) fn check_row(&self, ir: &Ir, time_inputs: &[usize], values: &[f64], last: &[f64], row: usize)
                            -> Result<(), TickError> {
        let mut ends = self.ends.clone(); // history only (`warmup`): may allocate
        row_ends(ir, time_inputs, values, last, None, Some(row), &mut ends)
    }

    /// Design 0020, §6.1: a history's rows (`t` of them, from the stream's last timestamps `last`) leave no lane's
    /// adjust kernel with more pending actions than it holds, as `update` would refuse them; the sources are
    /// stepped on a copy (history only: allocates), so nothing changes.
    pub(crate) fn check_actions(&self, ir: &Ir, time_inputs: &[usize], columns: &[&[f64]], last: &[f64], t: usize)
                                -> Result<(), TickError> {
        if !self.sources.iter().any(|s| s.adjust().is_some()) {
            return Ok(());
        }
        let mut sim = self.clone();
        let mut last = last.to_vec();
        let mut row = vec![0.0f64; columns.len()];
        let mut overflow = Overflow::default();
        for i in 0..t {
            for (r, c) in row.iter_mut().zip(columns) {
                *r = c[i];
            }
            sim.accept(ir, time_inputs, &row, &last).map_err(|e| match e {
                TickError::ActionsFull { event, lane, capacity, .. } => {
                    TickError::ActionsFull { event, lane, row: Some(i), capacity }
                }
                e => e,
            })?;
            for (src, &(t, h)) in sim.sources.iter_mut().zip(&sim.ends) {
                src.advance(t, h, &mut overflow);
            }
            for (l, &input) in last.iter_mut().zip(time_inputs) {
                *l = row[input];
            }
        }
        Ok(())
    }

    /// One accepted row: each source takes its visible events, the row's nodes run on the inputs widened with
    /// the `ev` reads, and the next row's arrivals start here.
    pub(crate) fn tick(&mut self, ir: &Ir, rows: &mut crate::stream::Rows, inputs: &[f64]) {
        let mut end = f64::NEG_INFINITY;
        for (src, &(t, h)) in self.sources.iter_mut().zip(&self.ends) {
            src.advance(t, h, &mut rows.overflow);
            end = end.max(h);
        }
        self.end = end;
        let n = inputs.len();
        self.ext[..n].copy_from_slice(inputs);
        let sources = &self.sources;
        fill_reads(&ir.reads, &mut self.ext[n..], |k| sources.get(k).map(|s| (s, 0)));
        rows.tick(&self.ext);
        for src in &mut self.sources {
            src.done(0);
        }
    }

    fn save(&self, w: &mut Writer) {
        for &n in &self.next_seq {
            w.u64(n);
        }
        for src in &self.sources {
            src.save(w);
        }
    }

    fn load(&mut self, r: &mut Reader) -> Result<(), SnapshotError> {
        for n in &mut self.next_seq {
            *n = r.u64()?;
        }
        for src in &mut self.sources {
            src.load(r)?;
        }
        Ok(())
    }
}

/// Design 0020, §6.1: an adjust kernel holds at least one pending action (`reserve_actions`).
fn action_capacity(n: usize) -> Result<(), TickError> {
    if n == 0 {
        return Err(TickError::ActionCapacity { capacity: n });
    }
    Ok(())
}

/// Design 0020, §6.1: the row starting at `t` and ending at `h` leaves no more pending actions than the source's
/// adjust kernel holds (nothing changes).
fn actions_fit(src: &Source, event: usize, lane: Option<usize>, t: f64, h: f64) -> Result<(), TickError> {
    match src.actions_after(t, h) {
        Some((n, capacity)) if n > capacity => Err(TickError::ActionsFull { event, lane, row: None, capacity }),
        _ => Ok(()),
    }
}

fn input_of(program: &Program, input: usize) -> Result<&EventDecl, TickError> {
    let events = &program.inner.ir.events;
    events.get(input).ok_or(TickError::NoEventInput { input, inputs: events.len() })
}

/// Push a checked event: the input's next sequence number, and whether it is late.
fn push_to(src: &mut Source, next_seq: &mut u64, input: usize, known_at: f64, values: &[f64], revisions: bool)
           -> Result<EventPush, TickError> {
    if let Some(adj) = src.adjust() {
        let n = if adj.gaps { 5 } else { 4 }; // design 0020: an action's fields
        if let Some(fields) = values.get(..n) {
            check_action(input, None, &mut fields.iter().copied(), false)?;
        }
    }
    src.check(known_at, values, revisions).map_err(|e| push_error(input, e))?;
    let seq = *next_seq;
    let late = src.push(seq, known_at, values);
    *next_seq += 1;
    Ok(EventPush { seq, late })
}

#[deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable)]
impl Stream {
    pub(crate) fn snapshot_events(&self, w: &mut Writer) {
        if let Some(ev) = &self.events {
            ev.save(w);
        }
    }

    pub(crate) fn restore_events(&mut self, r: &mut Reader) -> Result<(), SnapshotError> {
        match &mut self.events {
            Some(ev) => ev.load(r),
            None => Ok(()),
        }
    }

    /// Push an event of event input `input` (design 0023, D10): `values` are its fields in declared order, then
    /// its period and its revision if the input declares them ([`EventInput::values`]). It becomes visible on
    /// the first row whose end reaches `known_at + delay`; it produces no output.
    ///
    /// Checked, in order, before anything changes: the input, the number of values, `known_at` (whole µs below
    /// 2^53 with the delay, and not before the last `known_at` pushed to the input), a revision lower than one
    /// pushed for the same period, and the queue's room ([`TickError::EventQueueFull`]: see
    /// [`Stream::reserve_events`]). Never allocates while the queue has room, except to remember a new period's
    /// revision.
    ///
    /// ```
    /// use weir_signals::Program;
    ///
    /// // the last funding rate, held: `funding.rate` on hourly rows
    /// let ir = "weir-ir 17\nsignal last_rate\ninput 0 t Time time\noutput 0 value Ratio\ninputs 1\n\
    ///           event 0 funding scope instrument bar 3600000000.0 delay 0.0 period 0 revision 0 fields 1\n\
    ///           field 0 0 rate Ratio\nevprog 0 1\n  input 0 1 0.0\nnodes 1\nev 0 5 0.0 0.0 0.0 0.0 0.0\noutput 0\n";
    /// let program = Program::from_ir(ir)?;
    /// let funding = program.event_input("funding").unwrap();
    /// let mut live = program.stream();
    /// let hour = 3_600_000_000.0;
    /// live.push_event(funding, 8.0 * hour, &[0.0001])?;   // settled at 08:00
    /// assert!(live.update(&[6.0 * hour])?.is_nan());      // the 06:00 row ends at 07:00: not yet
    /// assert_eq!(live.update(&[7.0 * hour])?, 0.0001);    // the 07:00 row ends at 08:00: visible
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn push_event(&mut self, input: usize, known_at: f64, values: &[f64]) -> Result<EventPush, TickError> {
        self.push_event_at(input, known_at, values, NAN)
    }

    /// [`Stream::push_event`] with the live clock when the event arrived, in µs: in a program that reads
    /// `at_open` values, an event pushed after a row's open, though known before it, is late for that row
    /// ([`TakenEvent::late_for_open`]), so `at_open` (and a market-on-close exit) never sees at the open what
    /// arrived during the bar. NaN for none.
    pub fn push_event_at(&mut self, input: usize, known_at: f64, values: &[f64], clock: f64)
                         -> Result<EventPush, TickError> {
        let d = input_of(&self.program, input)?;
        let ev = match &mut self.events {
            Some(ev) => ev,
            None => return Err(TickError::NoEventInput { input, inputs: 0 }),
        };
        let width = d.width();
        full_values(d, input, known_at, values, clock, &mut ev.scratch[..width])?;
        let StreamEvents { sources, next_seq, scratch, .. } = &mut **ev;
        push_to(&mut sources[input], &mut next_seq[input], input, known_at, &scratch[..width], true)
    }

    /// The push Weir's Python package makes: `values` holds every value an event keeps (the fields, the period,
    /// the revision, the time the vendor gave and the clock, NaN where there is none); `revisions` false skips
    /// the revision check (a table already checked in its own order).
    #[doc(hidden)]
    pub fn push_event_raw(&mut self, input: usize, known_at: f64, values: &[f64], revisions: bool)
                          -> Result<EventPush, TickError> {
        input_of(&self.program, input)?;
        match &mut self.events {
            Some(ev) => push_to(&mut ev.sources[input], &mut ev.next_seq[input], input, known_at, values, revisions),
            None => Err(TickError::NoEventInput { input, inputs: 0 }),
        }
    }

    /// Room for `n` queued events of input `input` (64 until then): pushes beyond it are
    /// [`TickError::EventQueueFull`]. It also reserves room for the revisions of `n` periods (an input declared
    /// with revisions keeps the highest revision pushed for each period). Call it at start-up; it allocates.
    pub fn reserve_events(&mut self, input: usize, n: usize) -> Result<(), TickError> {
        input_of(&self.program, input)?;
        if let Some(ev) = &mut self.events {
            ev.sources[input].reserve(n);
        }
        Ok(())
    }

    /// The events the last update took for input `input`, in the order applied (empty for an unknown input).
    pub fn taken_events(&self, input: usize) -> impl Iterator<Item = TakenEvent<'_>> + '_ {
        self.events.iter().flat_map(move |ev| {
            ev.sources.get(input).into_iter().flat_map(|src| src.taken().iter().map(move |t| taken_view(src, t)))
        })
    }

    /// Events of input `input` pushed and not yet taken by a row.
    pub fn queued_events(&self, input: usize) -> usize {
        self.events.as_ref().and_then(|ev| ev.sources.get(input)).map_or(0, Source::queued)
    }

    /// The latest row end of the last update (NaN before one): a live process compares its clock with it, since
    /// `update(t)` must be called once the row has ended (design 0023, D3).
    pub fn event_end(&self) -> f64 {
        self.events.as_ref().map_or(NAN, |ev| ev.end)
    }

    pub(crate) fn reserve_event_windows(&mut self, n: usize) {
        if let Some(ev) = &mut self.events {
            for src in &mut ev.sources {
                src.reserve_windows(n);
            }
        }
    }

    /// Design 0038, phase 3: the chain stage's roll as a design 0020 action, queued on time at its decision's end
    /// (due on its fill row), not as a late event. Returns the input's last `known_at` before it, for `unpush_roll`.
    pub(crate) fn push_roll(&mut self, input: usize, known_at: f64, values: &[f64]) -> Result<f64, TickError> {
        let ev = match &mut self.events {
            Some(ev) => ev,
            None => return Err(TickError::NoEventInput { input, inputs: 0 }),
        };
        let StreamEvents { sources, next_seq, .. } = &mut **ev;
        let (Some(src), Some(seq)) = (sources.get_mut(input), next_seq.get_mut(input)) else {
            return Err(TickError::NoEventInput { input, inputs: 0 });
        };
        check_action(input, None, &mut values.iter().copied().take(4), true)?;
        src.check(known_at, values, false).map_err(|e| push_error(input, e))?;
        let prev = src.push_on_time(*seq, known_at, values);
        *seq += 1;
        Ok(prev)
    }

    /// Undo `push_roll` (a row refused after it): the queue's last event, and the input's last `known_at`.
    pub(crate) fn unpush_roll(&mut self, input: usize, prev: f64) {
        if let Some(ev) = &mut self.events {
            let StreamEvents { sources, next_seq, .. } = &mut **ev;
            if let (Some(src), Some(seq)) = (sources.get_mut(input), next_seq.get_mut(input)) {
                src.unpush(prev);
                *seq = seq.saturating_sub(1);
            }
        }
    }

    /// Room for `n` pending actions in a program with adjusted prices (design 0020, §6.1): actions announced
    /// (visible) but not yet effective, 8 until then. An update that would leave more is refused before anything
    /// changes ([`TickError::ActionsFull`]), and a backtest with the same capacity
    /// ([`Program::backtest_events_with_actions`]) refuses the same row. Call it at start-up; it allocates.
    /// Nothing for a program that doesn't adjust.
    pub fn reserve_actions(&mut self, n: usize) -> Result<(), TickError> {
        action_capacity(n)?;
        if let Some(ev) = &mut self.events {
            for src in &mut ev.sources {
                src.reserve_actions(n);
            }
        }
        Ok(())
    }

    /// The adjust kernel after the last update (design 0020): `[first row's start, product of the splits, product
    /// of the rolls, the row's cash, the row's step, the live checks' last close, their exposure, pending actions]`;
    /// `None` for a program that doesn't adjust. What Weir's Python package reads for its live checks.
    #[doc(hidden)]
    pub fn adjust_state(&self) -> Option<[f64; 9]> {
        self.events.as_ref()?.sources.iter().find_map(Source::adjust).map(adjust_view)
    }

    /// Write the live checks' memory into the adjust kernel (design 0020): the last raw close seen and the exposure
    /// held into the next row, which snapshots keep. Returns whether the program adjusts.
    #[doc(hidden)]
    pub fn set_adjust_memo(&mut self, prev: f64, exposed: f64) -> bool {
        let adj = self.events.as_mut().and_then(|ev| ev.sources.iter_mut().find_map(Source::adjust_mut));
        set_memo(adj, prev, exposed)
    }
}

fn adjust_view(a: &Adjust) -> [f64; 9] {
    [a.first, a.q, a.r, a.d, a.s, a.prev, a.exposed, a.pending() as f64, a.g]
}

fn set_memo(adj: Option<&mut Adjust>, prev: f64, exposed: f64) -> bool {
    match adj {
        Some(a) => {
            a.prev = prev;
            a.exposed = exposed;
            true
        }
        None => false,
    }
}

// ------------------------------------------------------------ panels, live

/// A [`PanelStream`]'s event inputs: per lane its per-instrument sources (None for a global input), the listings
/// (instruments with events and no lane yet), one shared source per global input, the next sequence numbers,
/// and scratch space sized with the lanes.
#[derive(Clone, Debug)]
pub(crate) struct PanelEvents {
    lanes: Vec<Vec<Option<Source>>>,
    listings: Vec<Vec<Option<Source>>>,
    shared: Vec<Option<Source>>,
    next_seq: Vec<u64>,
    capacity: Vec<usize>,
    windows: usize,
    /// The pending actions each lane's adjust kernel may hold (design 0020).
    actions: usize,
    ext: Vec<f64>,
    ends: Vec<(f64, f64)>,
    end: f64,
    scratch: Vec<f64>,
}

impl PanelEvents {
    pub(crate) fn new(ir: &Ir) -> Option<Box<Self>> {
        if ir.events.is_empty() {
            return None;
        }
        Some(Box::new(PanelEvents {
            lanes: Vec::new(),
            listings: Vec::new(),
            shared: ir.events.iter().map(|d| d.global.then(|| Source::new(d, true, DEFAULT_EVENT_CAPACITY))).collect(),
            next_seq: vec![0; ir.events.len()],
            capacity: vec![DEFAULT_EVENT_CAPACITY; ir.events.len()],
            windows: 0,
            actions: DEFAULT_ACTION_CAPACITY,
            ext: Vec::new(),
            ends: Vec::new(),
            end: NAN,
            scratch: vec![NAN; ir.events.iter().map(EventDecl::width).max().unwrap_or(0)],
        }))
    }

    /// A per-instrument source per input (None for a global one), fresh: a lane's or a listing's.
    fn fresh(&self, ir: &Ir) -> Vec<Option<Source>> {
        ir.events.iter().enumerate().map(|(k, d)| {
            (!d.global).then(|| {
                let mut s = Source::new(d, false, self.capacity[k]);
                if self.windows > 0 {
                    s.reserve_windows(self.windows);
                }
                if self.actions != DEFAULT_ACTION_CAPACITY {
                    s.reserve_actions(self.actions);
                }
                s
            })
        }).collect()
    }

    /// Grow the scratch space to `lanes` lanes. Allocates.
    fn resize(&mut self, ir: &Ir, lanes: usize) {
        // only grows: a cross-section that adds lanes has written its ends for all of them already
        if self.ext.len() < lanes * ir.width() {
            self.ext.resize(lanes * ir.width(), NAN);
        }
        if self.ends.len() < lanes * ir.events.len() {
            self.ends.resize(lanes * ir.events.len(), (NAN, NAN));
        }
    }

    /// Every lane's row as the nodes read it: its inputs widened with its reads (`advance_events` wrote the
    /// present lanes').
    pub(crate) fn row_values(&self) -> &[f64] {
        &self.ext
    }

    fn save_sources(sources: &[Option<Source>], w: &mut Writer) {
        for src in sources.iter().flatten() {
            src.save(w);
        }
    }

    fn load_sources(sources: &mut [Option<Source>], r: &mut Reader) -> Result<(), SnapshotError> {
        for src in sources.iter_mut().flatten() {
            src.load(r)?;
        }
        Ok(())
    }
}

#[deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable)]
impl PanelStream {
    /// Lane `lane`'s per-instrument sources, after its nodes (snapshots).
    pub(crate) fn snapshot_lane_events(&self, lane: usize, w: &mut Writer) {
        if let Some(sources) = self.events.as_ref().and_then(|ev| ev.lanes.get(lane)) {
            PanelEvents::save_sources(sources, w);
        }
    }

    /// After the lanes: the listings, each input's next sequence number, the global inputs.
    pub(crate) fn snapshot_events(&self, w: &mut Writer) {
        if let Some(ev) = &self.events {
            w.usize(ev.listings.len());
            for sources in &ev.listings {
                PanelEvents::save_sources(sources, w);
            }
            for &n in &ev.next_seq {
                w.u64(n);
            }
            PanelEvents::save_sources(&ev.shared, w);
        }
    }

    pub(crate) fn restore_lane_events(&mut self, lane: usize, r: &mut Reader) -> Result<(), SnapshotError> {
        match self.events.as_mut().and_then(|ev| ev.lanes.get_mut(lane)) {
            Some(sources) => PanelEvents::load_sources(sources, r),
            None => Ok(()),
        }
    }

    pub(crate) fn restore_events(&mut self, r: &mut Reader) -> Result<(), SnapshotError> {
        let ir = &self.program.inner.ir;
        let ev = match &mut self.events {
            Some(ev) => ev,
            None => return Ok(()),
        };
        // each listing takes at least a tag per per-instrument input
        let n = r.len(1)?;
        for _ in 0..n {
            let mut sources = ev.fresh(ir);
            PanelEvents::load_sources(&mut sources, r)?;
            ev.listings.push(sources);
        }
        for s in &mut ev.next_seq {
            *s = r.u64()?;
        }
        PanelEvents::load_sources(&mut ev.shared, r)
    }

    /// Add the event sources of a new lane: `sources`, a listing's, or fresh ones.
    pub(crate) fn add_lane_events(&mut self, sources: Option<Vec<Option<Source>>>) {
        let ir = &self.program.inner.ir;
        if let Some(ev) = &mut self.events {
            let sources = sources.unwrap_or_else(|| ev.fresh(ir));
            ev.lanes.push(sources);
            for src in ev.shared.iter_mut().flatten() {
                src.add_lane();
            }
            let lanes = ev.lanes.len();
            ev.resize(ir, lanes);
        }
    }

    /// Push an event of a per-instrument input `input` for lane `lane`, or of a global input (`lane` `None`):
    /// see [`Stream::push_event`]. An instrument with no lane yet takes [`PanelStream::push_listing`].
    pub fn push_event(&mut self, input: usize, lane: Option<usize>, known_at: f64, values: &[f64])
                      -> Result<EventPush, TickError> {
        self.push_event_at(input, lane, known_at, values, NAN)
    }

    /// [`PanelStream::push_event`] with the live clock when it arrived ([`Stream::push_event_at`]).
    pub fn push_event_at(&mut self, input: usize, lane: Option<usize>, known_at: f64, values: &[f64], clock: f64)
                         -> Result<EventPush, TickError> {
        let d = input_of(&self.program, input)?;
        let width = d.width();
        let ev = match &mut self.events {
            Some(ev) => ev,
            None => return Err(TickError::NoEventInput { input, inputs: 0 }),
        };
        full_values(d, input, known_at, values, clock, &mut ev.scratch[..width])?;
        let scratch = std::mem::take(&mut ev.scratch);
        let out = self.push_event_raw(input, lane, known_at, &scratch[..width], true);
        if let Some(ev) = &mut self.events {
            ev.scratch = scratch;
        }
        out
    }

    /// The push Weir's Python package makes ([`Stream::push_event_raw`]).
    #[doc(hidden)]
    pub fn push_event_raw(&mut self, input: usize, lane: Option<usize>, known_at: f64, values: &[f64],
                          revisions: bool) -> Result<EventPush, TickError> {
        let d = input_of(&self.program, input)?;
        let ev = match &mut self.events {
            Some(ev) => ev,
            None => return Err(TickError::NoEventInput { input, inputs: 0 }),
        };
        let lanes = ev.lanes.len();
        let src = match (d.global, lane) {
            (true, None) => ev.shared[input].as_mut(),
            (false, Some(l)) if l < lanes => ev.lanes[l][input].as_mut(),
            _ => None,
        };
        match src {
            Some(src) => push_to(src, &mut ev.next_seq[input], input, known_at, values, revisions),
            None => Err(TickError::EventLane { input, lane, lanes }),
        }
    }

    /// Push an event of the per-instrument input `input` for an instrument with no lane yet: listing `listing`
    /// (numbered in order of their first push; `listing == listings()` starts a new one, which allocates). Its
    /// events are state, in snapshots; [`PanelStream::update_listings`] makes them a new lane's, all visible on
    /// its first row (D7).
    pub fn push_listing(&mut self, listing: usize, input: usize, known_at: f64, values: &[f64])
                        -> Result<EventPush, TickError> {
        let d = input_of(&self.program, input)?;
        let width = d.width();
        let ev = match &mut self.events {
            Some(ev) => ev,
            None => return Err(TickError::NoEventInput { input, inputs: 0 }),
        };
        full_values(d, input, known_at, values, NAN, &mut ev.scratch[..width])?;
        let scratch = std::mem::take(&mut ev.scratch);
        let out = self.push_listing_raw(listing, input, known_at, &scratch[..width], true);
        if let Some(ev) = &mut self.events {
            ev.scratch = scratch;
        }
        out
    }

    /// The listing push Weir's Python package makes ([`Stream::push_event_raw`]).
    #[doc(hidden)]
    pub fn push_listing_raw(&mut self, listing: usize, input: usize, known_at: f64, values: &[f64], revisions: bool)
                            -> Result<EventPush, TickError> {
        let d = input_of(&self.program, input)?;
        let ir = &self.program.inner.ir;
        let ev = match &mut self.events {
            Some(ev) => ev,
            None => return Err(TickError::NoEventInput { input, inputs: 0 }),
        };
        if d.global {
            return Err(TickError::EventLane { input, lane: None, lanes: ev.lanes.len() });
        }
        let n = ev.listings.len();
        if listing > n {
            return Err(TickError::NoListing { listing, listings: n });
        }
        if listing == n {
            let mut sources = ev.fresh(ir);
            let out = match sources[input].as_mut() {
                Some(src) => push_to(src, &mut ev.next_seq[input], input, known_at, values, revisions)?,
                None => return Err(TickError::EventLane { input, lane: None, lanes: ev.lanes.len() }),
            };
            ev.listings.push(sources);
            return Ok(out);
        }
        match ev.listings[listing][input].as_mut() {
            Some(src) => push_to(src, &mut ev.next_seq[input], input, known_at, values, revisions),
            None => Err(TickError::EventLane { input, lane: None, lanes: ev.lanes.len() }),
        }
    }

    /// Forget listing `listing`'s events (its instrument left the universe before it listed); the listings after
    /// it move down by one.
    pub fn drop_listing(&mut self, listing: usize) -> Result<(), TickError> {
        match &mut self.events {
            Some(ev) if listing < ev.listings.len() => {
                ev.listings.remove(listing);
                Ok(())
            }
            Some(ev) => Err(TickError::NoListing { listing, listings: ev.listings.len() }),
            None => Err(TickError::NoListing { listing, listings: 0 }),
        }
    }

    /// How many listings hold events.
    pub fn listings(&self) -> usize {
        self.events.as_ref().map_or(0, |ev| ev.listings.len())
    }

    /// Room for `n` queued events of input `input` in every lane, listing and global source, and those added
    /// later ([`Stream::reserve_events`]). Allocates.
    pub fn reserve_events(&mut self, input: usize, n: usize) -> Result<(), TickError> {
        input_of(&self.program, input)?;
        if let Some(ev) = &mut self.events {
            ev.capacity[input] = n;
            for sources in ev.lanes.iter_mut().chain(&mut ev.listings) {
                if let Some(src) = sources[input].as_mut() {
                    src.reserve(n);
                }
            }
            if let Some(src) = ev.shared[input].as_mut() {
                src.reserve(n);
            }
        }
        Ok(())
    }

    pub(crate) fn reserve_event_windows(&mut self, n: usize) {
        if let Some(ev) = &mut self.events {
            ev.windows = ev.windows.max(n);
            for sources in ev.lanes.iter_mut().chain(&mut ev.listings) {
                for src in sources.iter_mut().flatten() {
                    src.reserve_windows(n);
                }
            }
            for src in ev.shared.iter_mut().flatten() {
                src.reserve_windows(n);
            }
        }
    }

    /// Room for `n` pending actions in every lane's adjust kernel, and in those of lanes and listings added later
    /// ([`Stream::reserve_actions`]). Allocates.
    pub fn reserve_actions(&mut self, n: usize) -> Result<(), TickError> {
        action_capacity(n)?;
        if let Some(ev) = &mut self.events {
            ev.actions = n;
            for sources in ev.lanes.iter_mut().chain(&mut ev.listings) {
                for src in sources.iter_mut().flatten() {
                    src.reserve_actions(n);
                }
            }
        }
        Ok(())
    }

    /// Lane `lane`'s adjust kernel after the last cross-section ([`Stream::adjust_state`]).
    #[doc(hidden)]
    pub fn adjust_state(&self, lane: usize) -> Option<[f64; 9]> {
        self.events.as_ref()?.lanes.get(lane)?.iter().flatten().find_map(Source::adjust).map(adjust_view)
    }

    /// Write the live checks' memory into lane `lane`'s adjust kernel ([`Stream::set_adjust_memo`]).
    #[doc(hidden)]
    pub fn set_adjust_memo(&mut self, lane: usize, prev: f64, exposed: f64) -> bool {
        let adj = self.events.as_mut().and_then(|ev| ev.lanes.get_mut(lane))
            .and_then(|s| s.iter_mut().flatten().find_map(Source::adjust_mut));
        set_memo(adj, prev, exposed)
    }

    /// The events the last cross-section took for input `input`: lane `lane`'s for a per-instrument input, the
    /// shared ones for a global input (`lane` `None`).
    pub fn taken_events(&self, input: usize, lane: Option<usize>) -> impl Iterator<Item = TakenEvent<'_>> + '_ {
        let src = self.events.as_ref().and_then(|ev| match lane {
            None => ev.shared.get(input).and_then(Option::as_ref),
            Some(l) => ev.lanes.get(l).and_then(|s| s.get(input)).and_then(Option::as_ref),
        });
        src.into_iter().flat_map(|src| src.taken().iter().map(move |t| taken_view(src, t)))
    }

    /// The latest row end among the lanes of the last cross-section ([`Stream::event_end`]).
    pub fn event_end(&self) -> f64 {
        self.events.as_ref().map_or(NAN, |ev| ev.end)
    }

    /// The event checks of a cross-section, before anything changes: each present lane's row ends, the rules of
    /// the global inputs, and the listings given to new lanes. `ends[lane * events + k]` gets the pairs.
    pub(crate) fn accept_events(&mut self, values: &[f64], presence: &[bool], listings: &[(usize, usize)])
                                -> Result<(), TickError> {
        let inner = &self.program.inner;
        let ir = &inner.ir;
        let ev = match &mut self.events {
            Some(ev) => ev,
            None => {
                return match listings.first() {
                    Some(&(lane, listing)) => Err(TickError::BadListing { lane, listing }),
                    None => Ok(()),
                }
            }
        };
        let (n_in, n_ev) = (inner.inputs.len(), ir.events.len());
        if ev.ends.len() < presence.len() * n_ev {
            ev.ends.resize(presence.len() * n_ev, (NAN, NAN));
        }
        for (lane, _) in presence.iter().enumerate().filter(|(_, &p)| p) {
            let last = self.last_time.get(lane).map_or(&[][..], |v| &v[..]);
            row_ends(ir, &inner.time_inputs, &values[lane * n_in..(lane + 1) * n_in], last, Some(lane), None,
                     &mut ev.ends[lane * n_ev..(lane + 1) * n_ev])?;
        }
        for (k, d) in ir.events.iter().enumerate() {
            let src = match &ev.shared[k] {
                Some(src) => src,
                None => continue,
            };
            let mut present = presence.iter().enumerate().filter(|(_, &p)| p).map(|(l, _)| ev.ends[l * n_ev + k]);
            let (t0, h0) = match present.next() {
                Some(first) => first,
                None => continue,
            };
            let (mut ends_differ, mut starts_differ) = (false, false);
            for (t, h) in present {
                ends_differ |= h != h0;
                starts_differ |= t != t0;
            }
            if ends_differ {
                return Err(TickError::GlobalEventRows { event: k, reason: GlobalEventReason::EndsDiffer });
            }
            if d.reads_open() && starts_differ {
                return Err(TickError::GlobalEventRows { event: k, reason: GlobalEventReason::StartsDiffer });
            }
            if h0 <= src.h {
                return Err(TickError::GlobalEventRows { event: k, reason: GlobalEventReason::NotAfter });
            }
        }
        let lanes = ev.lanes.len();
        for (i, &(lane, listing)) in listings.iter().enumerate() {
            let twice = listings[..i].iter().any(|&(l, j)| l == lane || j == listing);
            if twice || lane < lanes || lane >= presence.len() || listing >= ev.listings.len() {
                return Err(TickError::BadListing { lane, listing });
            }
        }
        // design 0020, §6.1: each present lane's adjust kernel (a new lane's is its listing's, or fresh and empty)
        for (lane, _) in presence.iter().enumerate().filter(|(_, &p)| p) {
            let sources = if lane < lanes {
                Some(&ev.lanes[lane])
            } else {
                listings.iter().find(|&&(l, _)| l == lane).and_then(|&(_, j)| ev.listings.get(j))
            };
            for (k, src) in sources.into_iter().flatten().enumerate() {
                if let Some(src) = src {
                    let (t, h) = ev.ends[lane * n_ev + k];
                    actions_fit(src, k, Some(lane), t, h)?;
                }
            }
        }
        Ok(())
    }

    /// Before a cross-section's nodes run: new lanes take their listings, every present lane's sources (a global
    /// input once) take their visible events, and `ext` gets each present lane's inputs and reads.
    pub(crate) fn advance_events(&mut self, values: &[f64], presence: &[bool]) {
        let inner = &self.program.inner;
        let ir = &inner.ir;
        let ev = match &mut self.events {
            Some(ev) => ev,
            None => return,
        };
        let (n_in, n_ev, width) = (inner.inputs.len(), ir.events.len(), ir.width());
        for sources in &mut ev.lanes {
            for src in sources.iter_mut().flatten() {
                src.clear_taken();
            }
        }
        let first = presence.iter().position(|&p| p);
        let mut end = f64::NEG_INFINITY;
        for (k, src) in ev.shared.iter_mut().enumerate() {
            match (src, first) {
                (Some(src), Some(l)) => {
                    let (t, h) = ev.ends[l * n_ev + k];
                    src.advance(t, h, &mut self.rows.overflow);
                    if planted(Bug::GlobalSteppedPerLane) {
                        // a planted bug (§6): the shared events stepped again for every other present lane
                        for _ in presence.iter().filter(|&&p| p).skip(1) {
                            src.retake(&mut self.rows.overflow);
                        }
                    }
                }
                (Some(src), None) => src.clear_taken(),
                _ => {}
            }
        }
        for (lane, _) in presence.iter().enumerate().filter(|(_, &p)| p) {
            for (k, src) in ev.lanes[lane].iter_mut().enumerate() {
                let (t, h) = ev.ends[lane * n_ev + k];
                end = end.max(h);
                if let Some(src) = src {
                    src.advance(t, h, &mut self.rows.overflow);
                }
            }
            let ext = &mut ev.ext[lane * width..(lane + 1) * width];
            ext[..n_in].copy_from_slice(&values[lane * n_in..(lane + 1) * n_in]);
            let (shared, mine) = (&ev.shared, &ev.lanes[lane]);
            fill_reads(&ir.reads, &mut ext[n_in..], |k| match (&shared[k], &mine[k]) {
                (Some(src), _) => Some((src, lane)),
                (None, Some(src)) => Some((src, 0)),
                (None, None) => None,
            });
        }
        if first.is_some() {
            ev.end = end;
        }
    }

    /// After the cross-section's nodes: each present lane's next arrivals start here.
    pub(crate) fn done_events(&mut self, presence: &[bool]) {
        if let Some(ev) = &mut self.events {
            for (lane, _) in presence.iter().enumerate().filter(|(_, &p)| p) {
                for (k, src) in ev.lanes[lane].iter_mut().enumerate() {
                    match src {
                        Some(src) => src.done(0),
                        None => {
                            if let Some(s) = ev.shared[k].as_mut() {
                                s.done(lane);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Take listing `listing`'s sources out for a new lane; the listings are removed after (`retire_listings`).
    pub(crate) fn listing_sources(&mut self, listing: usize) -> Option<Vec<Option<Source>>> {
        let ev = self.events.as_mut()?;
        ev.listings.get_mut(listing).map(std::mem::take)
    }

    /// Remove the listings given to new lanes (their sources were taken), from the highest number down.
    pub(crate) fn retire_listings(&mut self, listings: &[(usize, usize)]) {
        if let Some(ev) = &mut self.events {
            let mut used: Vec<usize> = listings.iter().map(|&(_, j)| j).collect();
            used.sort_unstable_by(|a, b| b.cmp(a));
            for j in used {
                if j < ev.listings.len() {
                    ev.listings.remove(j);
                }
            }
        }
    }
}

// ------------------------------------------------------------ backtests

/// One event input's table, checked and sorted for the column schedule: per lane (one for a single instrument
/// or a global input), its events' effective times in order and the columns of the event-program nodes the
/// reads need.
struct LaneTable {
    e: Vec<f64>,
    cols: Vec<Vec<f64>>,
    /// For the `actions` input (design 0020), each event's fields `effective`, `split`, `cash`, `roll`.
    acts: Vec<[f64; 5]>,
}

/// The nodes of input `k`'s event program that its reads need columns of (`held`, `new_sum`), and each node's
/// column (`usize::MAX` for none).
fn needed_nodes(ir: &Ir, k: usize) -> (Vec<usize>, Vec<usize>) {
    let len = ir.events[k].ops.len();
    let mut node_col = vec![usize::MAX; len];
    let mut nodes = Vec::new();
    for rd in ir.reads.iter().filter(|rd| rd.input == k && (rd.kind == HELD || rd.kind == NEW_SUM)) {
        if rd.node < len && node_col[rd.node] == usize::MAX {
            node_col[rd.node] = nodes.len();
            nodes.push(rd.node);
        }
    }
    (nodes, node_col)
}

/// Check one event input's table and split it into lanes (`lanes` of them; a single instrument and a global input
/// have one): each lane's events in order of effective time (stable: the table's order breaks ties), the event
/// program run over them.
fn lane_tables(ir: &Ir, k: usize, cols: &EventColumns, lanes: usize, panel: bool, nodes: &[usize])
               -> Result<Vec<LaneTable>, TickError> {
    let d = &ir.events[k];
    let n = cols.known_at.len();
    let column = |what: usize, len: usize| -> Result<(), TickError> {
        if len != n {
            return Err(TickError::EventColumnLength { event: k, column: what, expected: n, got: len });
        }
        Ok(())
    };
    if cols.fields.len() != d.fields.len() {
        return Err(TickError::EventValues { input: k, expected: d.fields.len(), got: cols.fields.len() });
    }
    for (j, f) in cols.fields.iter().enumerate() {
        column(j, f.len())?;
    }
    let nf = d.fields.len();
    match (d.period, cols.period) {
        (true, Some(p)) => column(nf, p.len())?,
        (false, None) => {}
        _ => return Err(TickError::EventValues { input: k, expected: nf + usize::from(d.period), got: nf + usize::from(cols.period.is_some()) }),
    }
    if let Some(rev) = cols.revision {
        if !d.revision {
            return Err(TickError::EventValues { input: k, expected: nf + usize::from(d.period), got: nf + 2 });
        }
        column(nf + 1, rev.len())?;
    }
    let per_lane = panel && !d.global;
    let lane_of: Vec<usize> = match (per_lane, cols.lane) {
        (true, Some(l)) => {
            column(nf + 2, l.len())?;
            if let Some((row, &lane)) = l.iter().enumerate().find(|(_, &x)| x >= lanes) {
                return Err(TickError::EventTableLane { event: k, row, lane, lanes });
            }
            l.to_vec()
        }
        (false, None) => vec![0; n],
        (true, None) => return Err(TickError::EventTableLane { event: k, row: 0, lane: usize::MAX, lanes }),
        (false, Some(_)) => return Err(TickError::EventTableLane { event: k, row: 0, lane: usize::MAX, lanes: 1 }),
    };
    for (row, &known_at) in cols.known_at.iter().enumerate() {
        if !known_at.is_finite() || known_at != known_at.floor() || (known_at + d.delay).abs() >= LIMIT {
            return Err(TickError::EventTime { input: k, row: Some(row), known_at });
        }
        if let Some(p) = cols.period {
            if p[row].is_nan() {
                return Err(TickError::EventPeriod { event: k, row: Some(row) });
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    if let Some(rev) = cols.revision {
        // revisions don't go down within a period, in order of `known_at` (the table's order breaks ties), per lane
        order.sort_by(|&a, &b| cols.known_at[a].total_cmp(&cols.known_at[b]));
        let period = cols.period.unwrap_or(&[]);
        let mut seen: Vec<(usize, f64, f64)> = Vec::new();
        for &i in &order {
            let (l, p, r) = (lane_of[i], period.get(i).copied().unwrap_or(NAN), rev[i]);
            if r.is_nan() {
                continue;
            }
            match seen.iter_mut().find(|(sl, sp, _)| *sl == l && *sp == p) {
                Some((_, _, last)) if r < *last => {
                    return Err(TickError::EventRevision { input: k, row: Some(i), period: p, last: *last, got: r })
                }
                Some((_, _, last)) => *last = r,
                None => seen.push((l, p, r)),
            }
        }
    }
    let adjusts = d.needs[0].as_ref().map_or(false, |n| n.adjust);
    if adjusts {
        for row in 0..n {
            check_action(k, Some(row), &mut cols.fields.iter().map(|f| f[row]), ir.chain.is_some())?;
        }
    }
    let e: Vec<f64> = cols.known_at.iter().map(|&x| x + d.delay).collect();
    order = (0..n).collect();
    order.sort_by(|&a, &b| e[a].total_cmp(&e[b]));
    let n_lanes = if per_lane { lanes } else { 1 };
    let mut out: Vec<LaneTable> = (0..n_lanes)
        .map(|_| LaneTable { e: Vec::new(), cols: vec![Vec::new(); nodes.len()], acts: Vec::new() })
        .collect();
    let mut ops: Vec<Vec<crate::ir::Op>> = (0..n_lanes).map(|_| d.ops.clone()).collect();
    let mut vals: Vec<Vec<f64>> = (0..n_lanes).map(|_| vec![NAN; d.ops.len()]).collect();
    let mut overflow = Overflow::default(); // the column schedule doesn't count an event program's overflows
    let mut inputs = vec![NAN; nf + 2];
    for &i in &order {
        let l = lane_of[i];
        for (x, f) in inputs.iter_mut().zip(cols.fields) {
            *x = f[i];
        }
        inputs[nf] = e[i];
        inputs[nf + 1] = cols.period.map_or(NAN, |p| p[i]);
        run_row(&mut ops[l], &mut vals[l], &inputs, &mut overflow, 0);
        let t = &mut out[l];
        t.e.push(e[i]);
        for (c, &node) in t.cols.iter_mut().zip(nodes) {
            c.push(vals[l][node]);
        }
        if adjusts {
            t.acts.push([inputs[0], inputs[1], inputs[2], inputs[3], if nf > 4 { inputs[4] } else { 0.0 }]);
        }
    }
    Ok(out)
}

/// The `ev` columns of one lane's `n` rows: `t(k, r)` is row r's timestamp for input k (its time input), `rows(r)`
/// labels row r for errors, and `out[j][at(r)]` gets read j at row r. `tables[k]` is input k's table for this lane.
#[allow(clippy::too_many_arguments)]
fn lane_reads(ir: &Ir, n: usize, t: &dyn Fn(usize, usize) -> f64, rows: &dyn Fn(usize) -> usize, lane: Option<usize>,
              tables: &[&LaneTable], node_cols: &[Vec<usize>], out: &mut [Vec<f64>], at: &dyn Fn(usize) -> usize,
              actions: usize) -> Result<(), TickError> {
    let n_ev = ir.events.len();
    // design 0020: the adjust kernel of each input it reads, stepped as a stream steps it (`EventReads` in Python)
    let mut adjust: Vec<Option<Adjust>> = ir.events.iter()
        .map(|d| d.needs[0].as_ref().filter(|n| n.adjust).map(|n| Adjust::new(actions, 0, n.gaps)))
        .collect();
    let mut cursors: Vec<[ReadCursor; 2]> = ir.events.iter()
        .map(|d| {
            let w = |m: usize| d.needs[m].as_ref().map_or(0, |n| n.windows.len());
            [ReadCursor::new(w(0)), ReadCursor::new(w(1))]
        })
        .collect();
    let empty: Vec<f64> = Vec::new();
    let windows: Vec<[&[f64]; 2]> = ir.events.iter()
        .map(|d| {
            let w = |m: usize| d.needs[m].as_ref().map_or(&empty[..], |n| &n.windows[..]);
            [w(0), w(1)]
        })
        .collect();
    let mut prev = vec![f64::NEG_INFINITY; n_ev];
    let mut h = vec![NAN; n_ev];
    for r in 0..n {
        for (k, d) in ir.events.iter().enumerate() {
            let tr = t(k, r);
            h[k] = row_end(&d.bar, tr, prev[k]).map_err(|e| row_error(k, d.t_input, lane, Some(rows(r)), prev[k], tr, e))?;
            prev[k] = tr;
            cursors[k][0].advance(&tables[k].e, h[k], windows[k][0]);
            cursors[k][1].advance(&tables[k].e, tr, windows[k][1]);
            if let Some(adj) = &mut adjust[k] {
                for i in cursors[k][0].new_events() {
                    adj.take(&tables[k].acts[i]);
                }
                adj.settle(tr);
                if adj.pending() > actions {
                    return Err(TickError::ActionsFull { event: k, lane, row: Some(rows(r)), capacity: actions });
                }
            }
        }
        for (j, rd) in ir.reads.iter().enumerate() {
            let k = rd.input;
            if rd.kind == ADJUST {
                out[j][at(r)] = adjust[k].as_ref().map_or(NAN, |a| a.read(rd.n));
                continue;
            }
            let reads = Reads { e: &tables[k].e, cols: &tables[k].cols, node_col: &node_cols[k] };
            let bound = if rd.mode == 0 { h[k] } else { prev[k] };
            out[j][at(r)] = reads.read(&cursors[k][rd.mode], rd, bound, windows[k][rd.mode]);
        }
    }
    Ok(())
}

impl Program {
    /// [`Program::backtest`] for a program with event inputs (design 0023): `events` holds one table per event
    /// input ([`Program::event_inputs`]), in order. Gives the same bits as a fresh [`Stream`] fed the rows with
    /// each event pushed before the first row whose end reaches it, NaNs included (see [`Program::backtest`]).
    ///
    /// The timestamps of an input's rows (its [`EventInput::time_input`]) must not be closer than its `bar`, or,
    /// with `bar="session"`, start inside their session, one row per session ([`TickError::EventRow`]).
    pub fn backtest_events(&self, inputs: &[&[f64]], events: &[EventColumns], out: &mut [f64])
                           -> Result<Overflows, TickError> {
        self.backtest_events_with_actions(inputs, events, DEFAULT_ACTION_CAPACITY, out)
    }

    /// [`Program::backtest_events`] for a program with adjusted prices (design 0020) whose lanes may hold up to
    /// `actions` pending actions ([`Stream::reserve_actions`]; [`Program::backtest_events`] allows 8): a row that
    /// would leave more is [`TickError::ActionsFull`], as it is live.
    pub fn backtest_events_with_actions(&self, inputs: &[&[f64]], events: &[EventColumns], actions: usize,
                                        out: &mut [f64]) -> Result<Overflows, TickError> {
        action_capacity(actions)?;
        let ir = &self.inner.ir;
        let t = self.rows_of(inputs, out.len())?;
        crate::check_columns(&self.inner.time_inputs, inputs, &[])?;
        self.check_timeframes(inputs, &[])?;
        if events.len() != ir.events.len() {
            return Err(TickError::EventTables { expected: ir.events.len(), got: events.len() });
        }
        let mut node_cols = Vec::with_capacity(events.len());
        let mut tables = Vec::with_capacity(events.len());
        for (k, cols) in events.iter().enumerate() {
            let (nodes, node_col) = needed_nodes(ir, k);
            tables.push(lane_tables(ir, k, cols, 1, false, &nodes)?);
            node_cols.push(node_col);
        }
        let mut ev_cols = vec![vec![NAN; t]; ir.reads.len()];
        if !ir.events.is_empty() {
            let mine: Vec<&LaneTable> = tables.iter().filter_map(|t| t.first()).collect();
            let tcol = |k: usize, r: usize| inputs[ir.events[k].t_input][r];
            lane_reads(ir, t, &tcol, &|r| r, None, &mine, &node_cols, &mut ev_cols, &|r| r, actions)?;
        }
        let mut widened: Vec<&[f64]> = inputs.to_vec();
        widened.extend(ev_cols.iter().map(|c| &c[..]));
        let o = batch::Run::new(ir).run(ir, &widened, t, out);
        Ok(Overflows { count: o.count, first_row: (o.count > 0).then_some(o.first_row) })
    }

    /// [`Program::backtest_panel_long`] for a program with event inputs: a per-instrument input's table gives each
    /// event's lane ([`EventColumns::lane`]); a global input's applies to every lane. Each lane joins its own rows.
    #[allow(clippy::too_many_arguments)]
    pub fn backtest_panel_long_events(&self, inputs: &[&[f64]], row: &[usize], lane: &[usize], lanes: usize,
                                      rows: usize, events: &[EventColumns], out: &mut [f64])
                                      -> Result<PanelOverflows, TickError> {
        self.panel_long_events(inputs, row, lane, lanes, rows, events, None, DEFAULT_ACTION_CAPACITY, out, None)
    }

    /// [`Program::backtest_panel_long_events`] with room for `actions` pending actions per lane
    /// ([`Program::backtest_events_with_actions`]), storing only the outputs listed in `outputs`
    /// ([`Program::backtest_panel_long_outputs`]); `None` stores every output.
    #[allow(clippy::too_many_arguments)]
    pub fn backtest_panel_long_events_with_actions(&self, inputs: &[&[f64]], row: &[usize], lane: &[usize],
                                                   lanes: usize, rows: usize, events: &[EventColumns],
                                                   outputs: Option<&[usize]>, actions: usize, out: &mut [f64])
                                                   -> Result<PanelOverflows, TickError> {
        action_capacity(actions)?;
        self.panel_long_events(inputs, row, lane, lanes, rows, events, outputs, actions, out, None)
    }

    /// `backtest_panel_long_events_with_actions` (`events` empty for a program without event inputs), with the fills
    /// a portfolio with `absent="last_close"` made in lanes without a cell on the row (LUC-172), by grid row, then
    /// lane. For Weir's Python package.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn backtest_panel_long_absent_fills(&self, inputs: &[&[f64]], row: &[usize], lane: &[usize], lanes: usize,
                                            rows: usize, events: &[EventColumns], outputs: Option<&[usize]>,
                                            actions: usize, out: &mut [f64])
                                            -> Result<(PanelOverflows, Vec<AbsentFill>), TickError> {
        action_capacity(actions)?;
        let mut fills = Vec::new();
        let o = self.panel_long_events(inputs, row, lane, lanes, rows, events, outputs, actions, out,
                                       Some(&mut fills))?;
        Ok((o, fills))
    }

    #[allow(clippy::too_many_arguments)]
    fn panel_long_events(&self, inputs: &[&[f64]], row: &[usize], lane: &[usize], lanes: usize, rows: usize,
                         events: &[EventColumns], select: Option<&[usize]>, actions: usize, out: &mut [f64],
                         absent: Option<&mut Vec<AbsentFill>>) -> Result<PanelOverflows, TickError> {
        let ir = &self.inner.ir;
        self.check_panel_long(inputs, row, lane, lanes, rows, select, out.len(), &[])?;
        if events.len() != ir.events.len() {
            return Err(TickError::EventTables { expected: ir.events.len(), got: events.len() });
        }
        let cells = row.len();
        let mut node_cols = Vec::with_capacity(events.len());
        let mut tables = Vec::with_capacity(events.len());
        for (k, cols) in events.iter().enumerate() {
            let (nodes, node_col) = needed_nodes(ir, k);
            tables.push(lane_tables(ir, k, cols, lanes, true, &nodes)?);
            node_cols.push(node_col);
        }
        let mut ev_cols = vec![vec![NAN; cells]; ir.reads.len()];
        if !ir.events.is_empty() {
            let mut by_lane: Vec<Vec<usize>> = vec![Vec::new(); lanes];
            for (i, &l) in lane.iter().enumerate() {
                by_lane[l].push(i);
            }
            for (l, cells_l) in by_lane.iter().enumerate() {
                let tcol = |k: usize, r: usize| inputs[ir.events[k].t_input][cells_l[r]];
                let mine: Vec<&LaneTable> = tables.iter()
                    .map(|tb| if tb.len() == 1 { &tb[0] } else { &tb[l] })
                    .collect();
                lane_reads(ir, cells_l.len(), &tcol, &|r| row[cells_l[r]], Some(l), &mine, &node_cols, &mut ev_cols,
                           &|r| cells_l[r], actions)?;
            }
        }
        let mut widened: Vec<&[f64]> = inputs.to_vec();
        widened.extend(ev_cols.iter().map(|c| &c[..]));
        let o = panel::run_long(ir, &widened, row, lane, lanes, rows, select, out, absent);
        Ok(PanelOverflows { count: o.count, first: o.first })
    }
}
