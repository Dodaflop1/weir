//! Calendar tables (design 0018, §5.2 and §13): the buckets of a timeframe on
//! a calendar, as the IR carries them, and the forward cursor the `Tf` kernel
//! walks them with.
//!
//! A table is the calendar's whole stated range compressed losslessly into
//! runs of evenly spaced buckets, as Python's `calendars.encode` writes it:
//!
//! ```text
//! calendar <id> <shapes> <entries>
//! shape <parts> <off> <len> ...         a bucket's in-session parts, relative to its start
//! run <n> <start> <step> <date> <dstep> <shape>
//! group <count> <period> <dperiod> <runs>, then that many `run` lines
//! ```
//!
//! Bucket k of a run starts at `start + k * step`, has the date
//! `date + k * dstep` and the run's shape; its end is its start plus the
//! shape's length (its last part's end). A group repeats its block of runs
//! `count` times, repetition r shifted by `r * period` µs and `r * dperiod`
//! days.
//!
//! The parser checks everything the cursor relies on: buckets sorted and
//! non-overlapping, parts sorted inside their bucket, every instant and date
//! (at every corner of every run and group) within 2^53. It also checks the
//! form the encoder writes, so the same buckets can't be spelled in many ways:
//! shapes are distinct, all used and numbered in order of first use, with a
//! gap between two parts; a run is as long as it goes (no run continues the
//! one before it, in a block, across a repetition or after a group); a run of
//! one bucket has steps of 0; a group repeats at least twice, saves lines, is
//! followed by no further repetition of its block, and its block isn't itself
//! a shorter block repeated. Which block length the
//! encoder groups at each run (the one covering the most runs per line) is not
//! checked: a file grouped otherwise has the same buckets and another
//! fingerprint.
//!
//! Nothing is expanded: a table is O(lines) in memory however many buckets it
//! holds (a one-minute `"FX"` table for 1970–2099 is 49 million buckets in
//! 1,575 lines), shared by every stream and lane through `Arc`s, and the
//! cursor finds a row's bucket with O(1) amortised work and no allocation.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable)]

use std::collections::HashSet;
use std::sync::Arc;

use crate::cs::{planted, Bug};

/// Every instant, length, step and date is a whole number below this in magnitude.
pub(crate) const LIMIT: i64 = 1 << 53;

/// One in-session part of a bucket, relative to the bucket's start.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Part {
    off: i64,
    len: i64,
}

/// A bucket's parts (`parts[first..first + n]`) and its length.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
    first: usize,
    n: usize,
    len: i64,
}

/// `n` buckets of one shape, evenly spaced.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Run {
    n: i64,
    start: i64,
    step: i64,
    date: i64,
    dstep: i64,
    shape: usize,
    /// The shape's length (cached).
    len: i64,
}

/// A block of runs (`runs[first..first + n]`) repeated `count` times; a run
/// outside any group is a group of one repetition.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Group {
    count: i64,
    period: i64,
    dperiod: i64,
    first: usize,
    n: usize,
    /// The end of the block's last bucket in repetition 0, and in the last repetition.
    block_end: i64,
    end: i64,
}

/// A parsed, validated calendar table. Cheap to clone: everything is shared.
#[derive(Clone, Debug)]
pub(crate) struct Table {
    parts: Arc<[Part]>,
    shapes: Arc<[Shape]>,
    runs: Arc<[Run]>,
    groups: Arc<[Group]>,
    /// The range: the first bucket's start and the last one's end.
    pub lo: f64,
    pub hi: f64,
}

/// Where the cursor is: group `g`, repetition `r`, run `j` of the block,
/// bucket `k` of the run and part `p` of the bucket.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Cursor {
    g: usize,
    r: i64,
    j: usize,
    k: i64,
    p: usize,
}

/// The bucket and part at a cursor, as the `Tf` kernel reads them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct At {
    pub start: f64,
    pub end: f64,
    pub date: f64,
    pub part_start: f64,
}

/// A whole-number token below 2^53 in magnitude.
fn int(tok: Option<&str>, what: &str) -> Result<i64, String> {
    let s = tok.ok_or_else(|| format!("missing {what}"))?;
    let v: i64 = s.parse().map_err(|_| format!("bad {what} {s:?} (a whole number)"))?;
    if v <= -LIMIT || v >= LIMIT {
        return Err(format!("{what} {v} is beyond 2^53"));
    }
    Ok(v)
}

fn count(tok: Option<&str>, what: &str, min: i64) -> Result<i64, String> {
    let v = int(tok, what)?;
    if v < min {
        return Err(format!("{what} must be at least {min}, found {v}"));
    }
    Ok(v)
}

fn within(v: i128, what: &str) -> Result<i64, String> {
    if v <= -i128::from(LIMIT) || v >= i128::from(LIMIT) {
        return Err(format!("{what} {v} is beyond 2^53"));
    }
    Ok(v as i64)
}

/// The last bucket parsed so far: where a run that follows it may not merge with it.
#[derive(Clone, Copy, Debug)]
struct Last {
    run: Run,
    /// Its start and date (the run's last bucket, shifted to its repetition).
    start: i64,
    date: i64,
}

impl Last {
    fn of(run: &Run, shift: i64, dshift: i64) -> Last {
        Last { run: *run, start: run.start + (run.n - 1) * run.step + shift, date: run.date + (run.n - 1) * run.dstep + dshift }
    }

    /// Whether a run whose first bucket starts at `start` with the date `date`
    /// could have been written as part of this one: the encoder makes every run
    /// as long as it goes, so a bucket of the same shape that continues it (or
    /// follows a run of one bucket) can't start a new run.
    fn merges(&self, next: &Run, start: i64, date: i64) -> bool {
        next.shape == self.run.shape
            && (self.run.n == 1 || (start - self.start == self.run.step && date - self.date == self.run.dstep))
    }
}

/// The table builder: `parse` feeds it the lines after a `calendar` header.
pub(crate) struct Builder {
    parts: Vec<Part>,
    shapes: Vec<Shape>,
    runs: Vec<Run>,
    groups: Vec<Group>,
    /// The shapes so far, to refuse a repeated one, and how many runs have used (the first so many).
    shape_keys: HashSet<Vec<(i64, i64)>>,
    used: usize,
    /// The first bucket's start, the last one's end, and the last bucket.
    lo: Option<i64>,
    last_end: Option<i64>,
    last: Option<Last>,
}

impl Builder {
    pub(crate) fn new() -> Self {
        Builder { parts: Vec::new(), shapes: Vec::new(), runs: Vec::new(), groups: Vec::new(),
                  shape_keys: HashSet::new(), used: 0, lo: None, last_end: None, last: None }
    }

    /// `shape <n> <off> <len> ...` (the tokens after `shape`).
    pub(crate) fn shape<'a>(&mut self, mut tok: impl Iterator<Item = &'a str>) -> Result<(), String> {
        let n = count(tok.next(), "part count", 1)?;
        let first = self.parts.len();
        let mut end = 0i64;
        let mut key = Vec::new();
        for i in 0..n {
            let off = int(tok.next(), "part offset")?;
            let len = count(tok.next(), "part length", 1)?;
            if i == 0 && off != 0 {
                return Err("a shape's first part starts at 0 (the bucket's start)".into());
            }
            if i > 0 && off <= end {
                return Err("a shape's parts must be sorted, with a gap between two parts (touching parts are one)".into());
            }
            end = within(i128::from(off) + i128::from(len), "part end")?;
            self.parts.push(Part { off, len });
            key.push((off, len));
        }
        if tok.next().is_some() {
            return Err("unexpected tokens after the shape's parts".into());
        }
        if !self.shape_keys.insert(key) {
            return Err(format!("shape {} repeats an earlier shape", self.shapes.len()));
        }
        self.shapes.push(Shape { first, n: n as usize, len: end });
        Ok(())
    }

    /// One `run` line's tokens; `prev_end` is where the bucket before it ends.
    fn run<'a>(&mut self, mut tok: impl Iterator<Item = &'a str>, prev_end: Option<i64>) -> Result<Run, String> {
        let n = count(tok.next(), "run length", 1)?;
        let start = int(tok.next(), "run start")?;
        let step = int(tok.next(), "run step")?;
        let date = int(tok.next(), "run date")?;
        let dstep = int(tok.next(), "run date step")?;
        let shape = count(tok.next(), "run shape", 0)? as usize;
        if tok.next().is_some() {
            return Err("unexpected tokens after the run's shape".into());
        }
        let sh = *self.shapes.get(shape).ok_or_else(|| format!("run shape {shape} is not defined"))?;
        if shape > self.used {
            return Err(format!("run shape {shape} is used before shape {}: shapes are numbered in order of first use",
                               self.used));
        }
        if shape == self.used {
            self.used += 1;
        }
        if n == 1 && (step != 0 || dstep != 0) {
            return Err("a run of one bucket has steps of 0".into());
        }
        if n > 1 && step < sh.len {
            return Err(format!("a run's buckets overlap: step {step} is shorter than the bucket ({})", sh.len));
        }
        if let Some(e) = prev_end {
            if start < e {
                return Err(format!("buckets out of order or overlapping: a run starts at {start}, before {e}"));
            }
        }
        let last = i128::from(n - 1);
        within(i128::from(start) + last * i128::from(step) + i128::from(sh.len), "bucket end")?;
        within(i128::from(date) + last * i128::from(dstep), "date")?;
        Ok(Run { n, start, step, date, dstep, shape, len: sh.len })
    }

    fn end_of(r: &Run) -> i64 {
        r.start + (r.n - 1) * r.step + r.len
    }

    /// Refuse `next` (first bucket at `start`, `date`) if it could continue `last`.
    fn check_merge(last: Option<Last>, next: &Run, start: i64, date: i64) -> Result<(), String> {
        match last {
            Some(l) if l.merges(next, start, date) => {
                Err(format!("the run at {start} continues the run before it: write them as one run"))
            }
            _ => Ok(()),
        }
    }

    /// A standalone `run` line (the tokens after `run`).
    pub(crate) fn single<'a>(&mut self, tok: impl Iterator<Item = &'a str>) -> Result<(), String> {
        let r = self.run(tok, self.last_end)?;
        Builder::check_merge(self.last, &r, r.start, r.date)?;
        let end = Builder::end_of(&r);
        self.lo.get_or_insert(r.start);
        self.groups.push(Group { count: 1, period: 0, dperiod: 0, first: self.runs.len(), n: 1, block_end: end, end });
        self.last = Some(Last::of(&r, 0, 0));
        self.runs.push(r);
        self.last_end = Some(end);
        Ok(())
    }

    /// A `group` line (the tokens after `group`): returns how many `run` lines follow.
    pub(crate) fn group<'a>(&mut self, mut tok: impl Iterator<Item = &'a str>) -> Result<(i64, i64, i64, usize), String> {
        let count = count(tok.next(), "group count", 2)?;
        let period = int(tok.next(), "group period")?;
        let dperiod = int(tok.next(), "group date period")?;
        let n = count_runs(tok.next())?;
        if tok.next().is_some() {
            return Err("unexpected tokens after the group's run count".into());
        }
        if i128::from(count) * (n as i128) <= 1 + n as i128 {
            return Err(format!("a group of {count} x {n} runs saves no line: write the runs out"));
        }
        Ok((count, period, dperiod, n))
    }

    /// The group's runs, parsed: check the block and its repetitions and add them.
    pub(crate) fn finish_group(&mut self, head: (i64, i64, i64, usize), lines: &mut dyn Iterator<Item = (usize, &str)>)
                               -> Result<(), (usize, String)> {
        let (count, period, dperiod, n) = head;
        let first = self.runs.len();
        let mut prev = self.last_end;
        let mut block_start = None;
        let mut last = self.last;
        for _ in 0..n {
            let (ln, line) = lines.next().ok_or((0, "the table ended inside a group".to_string()))?;
            let mut tok = line.split_whitespace();
            if tok.next() != Some("run") {
                return Err((ln, "expected a `run` line inside the group".into()));
            }
            let r = self.run(tok, prev).map_err(|e| (ln, e))?;
            Builder::check_merge(last, &r, r.start, r.date).map_err(|e| (ln, e))?;
            last = Some(Last::of(&r, 0, 0));
            block_start.get_or_insert(r.start);
            prev = Some(Builder::end_of(&r));
            self.runs.push(r);
        }
        let (b0, block_end) = match (block_start, prev) {
            (Some(b0), Some(e)) => (b0, e),
            _ => return Err((0, "a group needs at least one run".into())),
        };
        if period < block_end - b0 {
            return Err((0, format!("a group's repetitions overlap: period {period} is shorter than its block \
                                    ({})", block_end - b0)));
        }
        // a block that is itself a shorter block repeated is that shorter block's group, repeated more often
        let block = &self.runs[first..];
        for d in (1..n).filter(|d| n % d == 0) {
            let (p, dp) = (block[d].start - block[0].start, block[d].date - block[0].date);
            let k = (n / d) as i128; // the shorter block, every p, k times a repetition: the same shift as `period`
            let repeats = i128::from(period) == k * i128::from(p)
                && i128::from(dperiod) == k * i128::from(dp)
                && (0..n - d).all(|j| {
                let (a, b) = (&block[j], &block[j + d]);
                (a.n, a.step, a.dstep, a.shape) == (b.n, b.step, b.dstep, b.shape)
                    && b.start - a.start == p
                    && b.date - a.date == dp
            });
            if repeats {
                return Err((0, format!("a group's block of {n} runs repeats a block of {d}: group that one")));
            }
        }
        // the block's last run and the next repetition's first may not merge either
        let (head_run, tail_run) = (self.runs[first], self.runs[self.runs.len() - 1]);
        Builder::check_merge(Some(Last::of(&tail_run, 0, 0)), &head_run, head_run.start + period, head_run.date + dperiod)
            .map_err(|e| (0, e))?;
        let reps = i128::from(count - 1);
        let end = within(i128::from(block_end) + reps * i128::from(period), "bucket end").map_err(|e| (0, e))?;
        for r in &self.runs[first..] {
            // every date of the run, in every repetition: the extremes are at the four corners
            for k in [0, i128::from(r.n - 1)] {
                for j in [0, reps] {
                    within(i128::from(r.date) + k * i128::from(r.dstep) + j * i128::from(dperiod), "date")
                        .map_err(|e| (0, e))?;
                }
            }
        }
        self.lo.get_or_insert(b0);
        self.groups.push(Group { count, period, dperiod, first, n, block_end, end });
        self.last = Some(Last::of(&tail_run, (count - 1) * period, (count - 1) * dperiod));
        self.last_end = Some(end);
        Ok(())
    }

    /// The `n` runs after group `g`, with their shifts: `(run, shift, date shift)`.
    fn runs_after(&self, g: usize, n: usize) -> Vec<(Run, i64, i64)> {
        let mut out = Vec::with_capacity(n);
        for grp in &self.groups[g + 1..] {
            for r in 0..grp.count {
                for run in &self.runs[grp.first..grp.first + grp.n] {
                    if out.len() == n {
                        return out;
                    }
                    out.push((*run, r * grp.period, r * grp.dperiod));
                }
            }
        }
        out
    }

    pub(crate) fn build(self) -> Result<Table, String> {
        let (lo, hi) = match (self.lo, self.last_end) {
            (Some(lo), Some(hi)) => (lo, hi),
            _ => return Err("a table needs at least one bucket".into()),
        };
        if self.used != self.shapes.len() {
            return Err(format!("shape {} is never used", self.used));
        }
        // a group repeats its block as often as it goes: the runs after it are not one more repetition
        for (g, grp) in self.groups.iter().enumerate().filter(|(_, grp)| grp.count > 1) {
            let after = self.runs_after(g, grp.n);
            let block = &self.runs[grp.first..grp.first + grp.n];
            let again = after.len() == grp.n
                && after.iter().zip(block).all(|((a, shift, dshift), b)| {
                    (a.n, a.step, a.dstep, a.shape) == (b.n, b.step, b.dstep, b.shape)
                        && i128::from(a.start) + i128::from(*shift) == i128::from(b.start) + i128::from(grp.count) * i128::from(grp.period)
                        && i128::from(a.date) + i128::from(*dshift) == i128::from(b.date) + i128::from(grp.count) * i128::from(grp.dperiod)
                });
            if again {
                return Err(format!("the runs after the group at {} repeat its block once more: count them in the group",
                                   block[0].start));
            }
        }
        Ok(Table {
            parts: self.parts.into(),
            shapes: self.shapes.into(),
            runs: self.runs.into(),
            groups: self.groups.into(),
            lo: lo as f64,
            hi: hi as f64,
        })
    }
}

fn count_runs(tok: Option<&str>) -> Result<usize, String> {
    let n = count(tok, "group run count", 1)?;
    usize::try_from(n).map_err(|_| "group run count too large".to_string())
}

impl Table {
    /// Whether two tables are the same one (the same `calendar` section).
    pub(crate) fn same(&self, other: &Table) -> bool {
        Arc::ptr_eq(&self.runs, &other.runs)
    }

    /// Whether `t` is inside the table's range, `lo <= t < hi` (§3.7).
    #[inline]
    pub(crate) fn contains(&self, t: f64) -> bool {
        self.lo <= t && t < self.hi
    }

    /// The start of bucket `k` of run `j` of group `g`'s block, repetition `r`.
    #[inline]
    fn start_of(&self, g: &Group, run: &Run, r: i64, k: i64) -> i64 {
        // a planted bug (design 0018, §6): the last bucket of a run decoded one period late
        let k = if planted(Bug::RunOffByOnePeriod) && run.n > 1 && k == run.n - 1 { k + 1 } else { k };
        run.start + r * g.period + k * run.step
    }

    /// The bucket and part at `c` (a cursor `seek` left inside the table).
    #[inline]
    pub(crate) fn at(&self, c: &Cursor) -> At {
        let g = &self.groups[c.g];
        let run = &self.runs[g.first + c.j];
        let shape = &self.shapes[run.shape];
        let part = &self.parts[shape.first + c.p];
        let start = self.start_of(g, run, c.r, c.k);
        let date = run.date + c.r * g.dperiod + c.k * run.dstep;
        At { start: start as f64, end: (start + run.len) as f64, date: date as f64, part_start: (start + part.off) as f64 }
    }

    /// The first group whose last bucket ends after `t` (a binary search):
    /// where `seek` starts on a stream's first row.
    pub(crate) fn locate(&self, t: f64) -> Cursor {
        let g = self.groups.partition_point(|g| g.end as f64 <= t);
        Cursor { g, ..Cursor::default() }
    }

    /// Move `c` forward to the first part that ends after `t`. False when no
    /// part does (`t` is past the table). Repetitions and buckets that end at
    /// or before `t` are skipped arithmetically, so a gap costs O(1), not one
    /// step per bucket; the estimate is corrected by exact comparisons.
    pub(crate) fn seek(&self, c: &mut Cursor, t: f64) -> bool {
        loop {
            let g = match self.groups.get(c.g) {
                Some(g) => g,
                None => return false,
            };
            if g.end as f64 <= t {
                *c = Cursor { g: c.g + 1, ..Cursor::default() };
                continue;
            }
            let rep_end = |r: i64| (g.block_end + r * g.period) as f64;
            if rep_end(c.r) <= t {
                // g.end > t, so some repetition up to count - 1 ends after t (count > 1, period > 0)
                let est = ((t - g.block_end as f64) / g.period as f64).floor() as i64;
                let mut r = (est - 1).max(c.r + 1).min(g.count - 1);
                while rep_end(r) <= t && r < g.count - 1 {
                    r += 1;
                }
                *c = Cursor { g: c.g, r, ..Cursor::default() };
                continue;
            }
            let run = match self.runs.get(g.first + c.j) {
                Some(run) if c.j < g.n => run,
                _ => return false,
            };
            let base = run.start + c.r * g.period;
            if (base + (run.n - 1) * run.step + run.len) as f64 <= t {
                // this repetition ends after t, so a later run of the block does
                c.j += 1;
                c.k = 0;
                c.p = 0;
                continue;
            }
            let bucket_end = |k: i64| (base + k * run.step + run.len) as f64;
            if bucket_end(c.k) <= t {
                if planted(Bug::CursorStuckAtGap) {
                    // a planted bug (design 0018, §6): one bucket per row, never past a gap
                    c.k += 1;
                    c.p = 0;
                    return true;
                }
                // the run ends after t, so some bucket up to n - 1 does (n > 1, step > 0)
                let est = ((t - (base + run.len) as f64) / run.step as f64).floor() as i64 + 1;
                let mut k = (est - 1).max(c.k + 1).min(run.n - 1);
                while bucket_end(k) <= t && k < run.n - 1 {
                    k += 1;
                }
                c.k = k;
                c.p = 0;
                continue;
            }
            let shape = &self.shapes[run.shape];
            let part = match self.parts.get(shape.first + c.p) {
                Some(part) if c.p < shape.n => part,
                _ => return false,
            };
            if (base + c.k * run.step + part.off + part.len) as f64 <= t {
                // the bucket ends after t and its last part ends where it does: a later part ends after t
                c.p += 1;
                continue;
            }
            return true;
        }
    }
}

/// One week in µs: a timetable's local time of week is taken modulo this.
const WEEK_US: f64 = 604_800_000_000.0;
/// µs from 1970-01-01 (a Thursday) back to its week's Monday 00:00.
const EPOCH_WEEKDAY_US: f64 = 259_200_000_000.0;
/// The most values, offset changes and parts of the week a timetable may have (the parser's bounds).
pub(crate) const MAX_TIMETABLE_VALUES: usize = 257;
pub(crate) const MAX_TIMETABLE_OFFSETS: usize = 4096;
pub(crate) const MAX_TIMETABLE_PARTS: usize = 7 * 2 * 256;

/// A cost timetable (design 0039, §3.4), as the IR carries it after the calendar tables:
///
/// ```text
/// timetable <id> <lo> <hi> <bar> <n values> <n offsets> <n parts>
/// values <default> <window 1> ...
/// offset <from µs> <offset µs>        (the zone's UTC offset from each change on; the first at `lo`)
/// part <start> <end> <index>          (a window's part of one local week, µs since Monday 00:00)
/// ```
///
/// An instant `t` reads `local = t + offset(t)`, its place in the week `w = (local + 3 days) % 1 week` (a week
/// added to a negative remainder) and the part holding `w`: that window's value, else the default. Both lookups
/// are binary searches over data read at load: no allocation and no time zone on the tick path. A row outside
/// `[lo, hi)` is refused before anything runs. `bar` (µs, 0 for none) prices a market-on-close at its bar's end.
#[derive(Clone, Debug)]
pub(crate) struct Timetable {
    pub values: Arc<[f64]>,
    pub bar: f64,
    pub lo: f64,
    pub hi: f64,
    /// (from, offset), sorted, the first at `lo`.
    offsets: Arc<[(f64, f64)]>,
    /// (start, end, index), sorted and non-overlapping, within one week.
    parts: Arc<[(f64, f64, usize)]>,
}

/// A whole number of µs within 2^53, from a token.
fn whole_us(tok: Option<&str>, what: &str) -> Result<f64, String> {
    Ok(int(tok, what)? as f64)
}

impl Timetable {
    /// The header's tokens (after `timetable <id>`): `(lo, hi, bar, values, offsets, parts)`, checked.
    pub(crate) fn header<'a>(mut tok: impl Iterator<Item = &'a str>) -> Result<(f64, f64, f64, usize, usize, usize), String> {
        let lo = whole_us(tok.next(), "timetable start")?;
        let hi = whole_us(tok.next(), "timetable end")?;
        let bar = whole_us(tok.next(), "timetable bar")?;
        let n_values = count(tok.next(), "value count", 2)? as usize;
        let n_offsets = count(tok.next(), "offset count", 1)? as usize;
        let n_parts = count(tok.next(), "part count", 0)? as usize;
        if tok.next().is_some() {
            return Err("unexpected tokens after the timetable's counts".into());
        }
        if lo >= hi || bar < 0.0 {
            return Err(format!("a timetable's range [{lo}, {hi}) is empty, or its bar {bar} is negative"));
        }
        if n_values > MAX_TIMETABLE_VALUES || n_offsets > MAX_TIMETABLE_OFFSETS || n_parts > MAX_TIMETABLE_PARTS {
            return Err(format!("a timetable has at most {MAX_TIMETABLE_VALUES} values, {MAX_TIMETABLE_OFFSETS} \
                                offsets and {MAX_TIMETABLE_PARTS} parts"));
        }
        Ok((lo, hi, bar, n_values, n_offsets, n_parts))
    }

    /// A timetable from its parsed lines, checked: every value finite and at least 0; offsets sorted, the first
    /// at `lo`, each before `hi`, each offset whole and under two days; parts sorted, non-overlapping, inside
    /// one week, each naming a window (index 1 to `values - 1`).
    pub(crate) fn new(lo: f64, hi: f64, bar: f64, values: Vec<f64>, offsets: Vec<(f64, f64)>,
                      parts: Vec<(f64, f64, usize)>) -> Result<Timetable, String> {
        if !values.iter().all(|v| *v >= 0.0 && v.is_finite()) {
            return Err("a timetable's values are finite and at least 0".into());
        }
        if offsets.first().map(|o| o.0) != Some(lo) {
            return Err("a timetable's first offset starts at its range's start".into());
        }
        let mut prev = f64::NEG_INFINITY;
        for &(from, off) in &offsets {
            if from <= prev || from >= hi || off.abs() >= 2.0 * 86_400_000_000.0 {
                return Err(format!("a timetable's offset at {from} is out of order, past its range, or too large"));
            }
            prev = from;
        }
        let mut end = 0.0;
        for &(a, b, idx) in &parts {
            if a < end || b <= a || b > WEEK_US || idx == 0 || idx >= values.len() {
                return Err(format!("a timetable's part [{a}, {b}) of window {idx} is out of order, outside the \
                                    week, or names no window"));
            }
            end = b;
        }
        Ok(Timetable { values: values.into(), bar, lo, hi, offsets: offsets.into(), parts: parts.into() })
    }

    /// The value at `t`.
    #[inline]
    pub(crate) fn value(&self, t: f64) -> f64 {
        let j = self.offsets.partition_point(|o| o.0 <= t).saturating_sub(1);
        let off = self.offsets.get(j).map_or(0.0, |o| o.1);
        let r = ((t + off) + EPOCH_WEEKDAY_US) % WEEK_US;
        let w = if r < 0.0 { r + WEEK_US } else { r };
        let k = self.parts.partition_point(|p| p.0 <= w);
        match k.checked_sub(1).and_then(|k| self.parts.get(k)) {
            Some(&(_, b, idx)) if w < b => self.values.get(idx).copied().unwrap_or(f64::NAN),
            _ => self.values.first().copied().unwrap_or(f64::NAN),
        }
    }
}

/// The most offset changes a zone table may have (the parser's bound): New York over 1970–2099 has 262.
pub(crate) const MAX_ZONE_OFFSETS: usize = 4096;
/// One day in µs.
const DAY_US: i64 = 86_400_000_000;

/// A time zone's UTC offsets over a range (LUC-119, design 0003 §8), as a saved file's declaration lines carry
/// them for its calendar fields:
///
/// ```text
/// zone <id> <name> <lo> <hi> <n offsets>
/// offset <from µs> <offset µs>        (the zone's UTC offset from each change on; the first at `lo`)
/// ```
///
/// Python writes them with `zoneinfo`, as it writes a timetable's (design 0039, §3.4), so the engine needs no
/// time-zone database. A row outside `[lo, hi)` is refused before anything runs.
#[derive(Clone, Debug)]
pub(crate) struct Zone {
    pub name: String,
    pub lo: f64,
    pub hi: f64,
    /// (from, offset), sorted, the first at `lo`.
    offsets: Arc<[(f64, f64)]>,
}

impl Zone {
    /// The header's tokens (after `zone <id>`): `(name, lo, hi, offsets)`, checked.
    pub(crate) fn header<'a>(mut tok: impl Iterator<Item = &'a str>) -> Result<(String, f64, f64, usize), String> {
        let name = tok.next().filter(|n| !n.chars().any(char::is_control)).ok_or("missing zone name")?;
        let lo = whole_us(tok.next(), "zone start")?;
        let hi = whole_us(tok.next(), "zone end")?;
        let n = count(tok.next(), "offset count", 1)? as usize;
        if tok.next().is_some() {
            return Err("unexpected tokens after the zone's offset count".into());
        }
        if lo >= hi {
            return Err(format!("a zone's range [{lo}, {hi}) is empty"));
        }
        if n > MAX_ZONE_OFFSETS {
            return Err(format!("a zone has at most {MAX_ZONE_OFFSETS} offsets"));
        }
        Ok((name.to_string(), lo, hi, n))
    }

    /// A zone from its parsed lines, checked as a timetable's offsets are: sorted, the first at `lo`, each
    /// before `hi`, each whole and under two days.
    pub(crate) fn new(name: String, lo: f64, hi: f64, offsets: Vec<(f64, f64)>) -> Result<Zone, String> {
        if offsets.first().map(|o| o.0) != Some(lo) {
            return Err("a zone's first offset starts at its range's start".into());
        }
        let mut prev = f64::NEG_INFINITY;
        for &(from, off) in &offsets {
            if from <= prev || from >= hi || off.abs() >= 2.0 * DAY_US as f64 {
                return Err(format!("a zone's offset at {from} is out of order, past its range, or too large"));
            }
            prev = from;
        }
        Ok(Zone { name, lo, hi, offsets: offsets.into() })
    }

    /// The UTC offset in force at `t`, in µs (the first one before the range).
    #[inline]
    fn offset(&self, t: f64) -> i64 {
        let j = self.offsets.partition_point(|o| o.0 <= t).saturating_sub(1);
        self.offsets.get(j).map_or(0.0, |o| o.1) as i64
    }
}

/// The most entries a flat-by table may have (the parser's bound): one per session at most, and a calendar
/// table's instants are below 2^53 µs, about 285 years of daily sessions.
pub(crate) const MAX_FLAT_ENTRIES: usize = 1 << 17;

/// Design 0037 (D13): the flat-by instants of `flat_by="HH:MM"` on one calendar table, as the IR carries them
/// after the timetables, so that the engine does no time-zone arithmetic:
///
/// ```text
/// flatby <id> <calendar id> <time of day µs> <n entries>
/// from <session start µs> <before µs>     (n lines)
/// ```
///
/// The session `[start, end)` of the calendar table flattens at `end - before`, with `before` the entry of the
/// last line whose `from` is at most `start`: Python's `min(next_local_time(start, tod), end)`, written once per
/// change (a half day, a DST change inside a session). Lines are sorted by `from`, the first at the calendar
/// table's start, and no line repeats the one before it. A broker finds its table by the calendar and the time
/// of day it names (its `table` and `flat_value` params).
#[derive(Clone, Debug)]
pub(crate) struct FlatBy {
    pub calendar: usize,
    pub tod: f64,
    from: Arc<[f64]>,
    before: Arc<[f64]>,
}

impl FlatBy {
    /// The header's tokens (after `flatby <id>`): `(calendar id, time of day, entries)`, checked.
    pub(crate) fn header<'a>(mut tok: impl Iterator<Item = &'a str>) -> Result<(usize, f64, usize), String> {
        let calendar = count(tok.next(), "calendar id", 0)? as usize;
        let tod = whole_us(tok.next(), "time of day")?;
        let n = count(tok.next(), "entry count", 1)? as usize;
        if tok.next().is_some() {
            return Err("unexpected tokens after the flat-by table's entry count".into());
        }
        if !(0.0..DAY_US as f64).contains(&tod) {
            return Err(format!("a flat-by time of day {tod} is outside [0, 1 day)"));
        }
        if n > MAX_FLAT_ENTRIES {
            return Err(format!("a flat-by table has at most {MAX_FLAT_ENTRIES} entries"));
        }
        Ok((calendar, tod, n))
    }

    /// A flat-by table from its parsed lines on `table` (its calendar table), checked: `from` sorted, the first
    /// at the table's start, each inside its range; each `before` whole, at least 0 and different from the one
    /// before it.
    pub(crate) fn new(calendar: usize, tod: f64, entries: Vec<(f64, f64)>, table: &Table) -> Result<FlatBy, String> {
        if entries.first().map(|e| e.0) != Some(table.lo) {
            return Err("a flat-by table's first entry is at its calendar table's start".into());
        }
        let (mut prev, mut last) = (f64::NEG_INFINITY, f64::NAN);
        for &(from, before) in &entries {
            if from <= prev || from >= table.hi || !(0.0..LIMIT as f64).contains(&before) || before == last {
                return Err(format!("a flat-by table's entry at {from} is out of order, past its calendar, \
                                    negative, or repeats the one before it"));
            }
            prev = from;
            last = before;
        }
        let (from, before): (Vec<f64>, Vec<f64>) = entries.into_iter().unzip();
        Ok(FlatBy { calendar, tod, from: from.into(), before: before.into() })
    }

    /// The flat-by instant of the session `[start, end)`.
    #[inline]
    pub(crate) fn instant(&self, start: f64, end: f64) -> f64 {
        let j = self.from.partition_point(|f| *f <= start).saturating_sub(1);
        end - self.before.get(j).copied().unwrap_or(0.0)
    }
}

/// A calendar field (Python's `CALENDAR_FIELDS`, computed by `weir.clock.calendar_field`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Field {
    Year,
    Month,
    DayOfMonth,
    Weekday,
    Hour,
    Minute,
    MinuteOfDay,
    LocalDate,
    TimeOfDay,
    SessionEnd,
    ToSessionEnd,
}

impl Field {
    pub(crate) fn parse(s: &str) -> Option<Field> {
        Some(match s {
            "year" => Field::Year,
            "month" => Field::Month,
            "day_of_month" => Field::DayOfMonth,
            "weekday" => Field::Weekday,
            "hour" => Field::Hour,
            "minute" => Field::Minute,
            "minute_of_day" => Field::MinuteOfDay,
            "local_date" => Field::LocalDate,
            "time_of_day" => Field::TimeOfDay,
            "session_end" => Field::SessionEnd,
            "to_session_end" => Field::ToSessionEnd,
            _ => return None,
        })
    }

    /// The field's name, as Python's `CALENDAR_FIELDS` spells it and `parse` reads it.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Field::Year => "year",
            Field::Month => "month",
            Field::DayOfMonth => "day_of_month",
            Field::Weekday => "weekday",
            Field::Hour => "hour",
            Field::Minute => "minute",
            Field::MinuteOfDay => "minute_of_day",
            Field::LocalDate => "local_date",
            Field::TimeOfDay => "time_of_day",
            Field::SessionEnd => "session_end",
            Field::ToSessionEnd => "to_session_end",
        }
    }

    /// Whether the field reads a session calendar (`session_close(..., calendar=)`) rather than a zone.
    pub(crate) fn sessions(self) -> bool {
        matches!(self, Field::SessionEnd | Field::ToSessionEnd)
    }
}

/// Where a calendar field's values come from: a zone's offsets, or a session calendar's `"1D"` table.
#[derive(Clone, Debug)]
pub(crate) enum Source {
    Zone(Zone),
    Sessions(Table),
}

/// A calendar field of a timestamp input: in the main program, the node that a saved file's `derived` line
/// turns its hidden input column into. Stateless: a function of the row's timestamp alone, the same in both
/// schedules, so it keeps backtest == live, and it reads nothing after the row (no lookahead).
#[derive(Clone, Debug)]
pub(crate) struct CalField {
    pub field: Field,
    /// The timestamp input it reads.
    pub src: usize,
    pub source: Source,
}

/// Days since 1970-01-01 as a proleptic Gregorian `(year, month, day)` (Howard Hinnant's `civil_from_days`),
/// exact in whole numbers.
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

impl CalField {
    /// The range a row's timestamp must be in: the zone's, or the session table's.
    pub(crate) fn range(&self) -> (f64, f64) {
        match &self.source {
            Source::Zone(z) => (z.lo, z.hi),
            Source::Sessions(t) => (t.lo, t.hi),
        }
    }

    /// The field at timestamp `t` (µs), as Python's `calendar_field` computes it: the instant truncated to a
    /// whole µs, plus the zone's offset, is the local wall clock, from which every field is whole-number
    /// arithmetic. `session_end` is the end of the session table's bucket holding `t` inside one of its parts
    /// (NaN between sessions), `to_session_end` that end minus `t`.
    #[inline]
    pub(crate) fn value(&self, t: f64) -> f64 {
        if t.is_nan() {
            return f64::NAN;
        }
        match &self.source {
            Source::Sessions(tab) => {
                let mut c = tab.locate(t);
                let end = if tab.seek(&mut c, t) {
                    let at = tab.at(&c);
                    if at.part_start <= t { at.end } else { f64::NAN }
                } else {
                    f64::NAN
                };
                if self.field == Field::ToSessionEnd { end - t } else { end }
            }
            Source::Zone(z) => {
                let local = t as i64 + z.offset(t); // `as` truncates toward zero, as numpy's astype(int64)
                let days = local.div_euclid(DAY_US);
                let tod = local.rem_euclid(DAY_US);
                let v = match self.field {
                    Field::Year => civil_from_days(days).0,
                    Field::Month => civil_from_days(days).1,
                    Field::DayOfMonth => civil_from_days(days).2,
                    Field::Weekday => (days + 3).rem_euclid(7), // 1970-01-01 was a Thursday; Monday is 0
                    Field::Hour => tod / 3_600_000_000,
                    Field::Minute => tod / 60_000_000 % 60,
                    Field::MinuteOfDay => tod / 60_000_000,
                    Field::LocalDate => days,
                    Field::TimeOfDay => tod,
                    Field::SessionEnd | Field::ToSessionEnd => return f64::NAN, // checked by the parser
                };
                v as f64
            }
        }
    }

    /// The field over a column of timestamps.
    pub(crate) fn fill(&self, t: &[f64], out: &mut [f64]) {
        for (o, &x) in out.iter_mut().zip(t) {
            *o = self.value(x);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod zone_tests {
    use super::{civil_from_days, CalField, Field, Source, Zone};

    const DAY: f64 = 86_400_000_000.0;

    #[test]
    fn field_names_round_trip() {
        let all = [Field::Year, Field::Month, Field::DayOfMonth, Field::Weekday, Field::Hour, Field::Minute,
                   Field::MinuteOfDay, Field::LocalDate, Field::TimeOfDay, Field::SessionEnd, Field::ToSessionEnd];
        for f in all {
            assert_eq!(Field::parse(f.name()), Some(f));
        }
        assert_eq!(Field::parse("Hour"), None);
    }

    #[test]
    fn civil_dates() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(-1), (1969, 12, 31));
        assert_eq!(civil_from_days(11_016), (2000, 2, 29));
        assert_eq!(civil_from_days(47_481), (2099, 12, 31));
    }

    #[test]
    fn fields_read_the_local_wall_clock() {
        // UTC-5 until 1e12, UTC-4 after
        let z = Zone::new("Test/Zone".into(), 0.0, 1e15, vec![(0.0, -5.0 * 3.6e9), (1e12, -4.0 * 3.6e9)]).unwrap();
        let f = |field| CalField { field, src: 0, source: Source::Zone(z.clone()) };
        // 1970-01-05 (a Monday) 14:30 UTC is 09:30 local
        let t = 4.0 * DAY + 14.5 * 3.6e9;
        assert_eq!(f(Field::Weekday).value(t), 0.0);
        assert_eq!(f(Field::Hour).value(t), 9.0);
        assert_eq!(f(Field::Minute).value(t), 30.0);
        assert_eq!(f(Field::MinuteOfDay).value(t), 570.0);
        assert_eq!(f(Field::TimeOfDay).value(t + 1.0), 9.5 * 3.6e9 + 1.0);
        assert_eq!(f(Field::LocalDate).value(t), 4.0);
        assert_eq!(f(Field::Year).value(t), 1970.0);
        assert_eq!(f(Field::DayOfMonth).value(t), 5.0);
        // 1970-01-05 03:00 UTC is still Sunday 22:00 local
        assert_eq!(f(Field::Weekday).value(4.0 * DAY + 3.0 * 3.6e9), 6.0);
        assert_eq!(f(Field::LocalDate).value(4.0 * DAY + 3.0 * 3.6e9), 3.0);
        assert!(f(Field::Hour).value(f64::NAN).is_nan());
    }

    #[test]
    fn a_zone_checks_its_lines() {
        assert!(Zone::new("Z".into(), 0.0, 10.0, vec![(1.0, 0.0)]).is_err());              // the first at lo
        assert!(Zone::new("Z".into(), 0.0, 10.0, vec![(0.0, 0.0), (0.0, 1.0)]).is_err());  // in order
        assert!(Zone::new("Z".into(), 0.0, 10.0, vec![(0.0, 0.0), (10.0, 1.0)]).is_err()); // before hi
        assert!(Zone::new("Z".into(), 0.0, 10.0, vec![(0.0, 2.0 * DAY)]).is_err());        // under two days
        assert!(Zone::header("Z 5 5 1".split_whitespace()).is_err());                      // an empty range
        assert!(Zone::header("Z 0 5 0".split_whitespace()).is_err());                      // one offset at least
        assert!(Zone::header("Z 0 5 99999".split_whitespace()).is_err());                  // too many
        assert!(Zone::header("Z 0 5 1".split_whitespace()).is_ok());
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod timetable_tests {
    use super::Timetable;

    const DAY: f64 = 86_400_000_000.0;

    fn table(offsets: Vec<(f64, f64)>, parts: Vec<(f64, f64, usize)>) -> Result<Timetable, String> {
        Timetable::new(0.0, 1e15, 0.0, vec![0.01, 0.5, 0.7], offsets, parts)
    }

    #[test]
    fn a_timetable_reads_local_time_of_week() {
        // UTC-5 until 1e12, UTC-4 after; window 1 Mondays 09:30-10:00 local, window 2 Sunday 23:00 to Monday 01:00
        let tt = table(vec![(0.0, -5.0 * 3.6e9), (1e12, -4.0 * 3.6e9)],
                       vec![(0.0, 3.6e9, 2), (9.5 * 3.6e9, 10.0 * 3.6e9, 1), (6.0 * DAY + 23.0 * 3.6e9, 7.0 * DAY, 2)])
            .unwrap();
        // 1970-01-05 (a Monday) 14:30 UTC is 09:30 local; 1970-01-05 05:30 UTC is 00:30 local (window 2)
        assert_eq!(tt.value(4.0 * DAY + 14.5 * 3.6e9), 0.5);
        assert_eq!(tt.value(4.0 * DAY + 15.0 * 3.6e9), 0.01);
        assert_eq!(tt.value(4.0 * DAY + 5.5 * 3.6e9), 0.7);
        assert_eq!(tt.value(4.0 * DAY + 4.5 * 3.6e9), 0.7); // Sunday 23:30 local
        assert_eq!(tt.value(-1.0), 0.01);                    // before the epoch: Wednesday 19:00 local, no window
    }

    #[test]
    fn a_timetable_checks_its_lines() {
        let ok = vec![(0.0, 0.0)];
        assert!(table(ok.clone(), vec![(0.0, 10.0, 1)]).is_ok());
        assert!(table(vec![(1.0, 0.0)], vec![]).is_err());                       // the first offset at lo
        assert!(table(vec![(0.0, 0.0), (0.0, 1.0)], vec![]).is_err());           // offsets in order
        assert!(table(vec![(0.0, 2.0 * DAY)], vec![]).is_err());                 // under two days
        assert!(table(ok.clone(), vec![(5.0, 10.0, 1), (9.0, 20.0, 2)]).is_err()); // parts overlap
        assert!(table(ok.clone(), vec![(0.0, 10.0, 3)]).is_err());               // no window 3
        assert!(table(ok.clone(), vec![(0.0, 10.0, 0)]).is_err());               // 0 is the default
        assert!(table(ok, vec![(0.0, 8.0 * DAY, 1)]).is_err());                  // inside the week
        assert!(Timetable::new(0.0, 1e15, 0.0, vec![0.01, -1.0], vec![(0.0, 0.0)], vec![]).is_err());
        assert!(Timetable::header("0 0 0 2 1 0".split_whitespace()).is_err());   // an empty range
        assert!(Timetable::header("0 10 0 2 1 99999".split_whitespace()).is_err()); // too many parts
    }
}
