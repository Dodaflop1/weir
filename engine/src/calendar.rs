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

/// A cost timetable (design 0039, §3.4): a table covering the calendar's range with no gap, whose bucket "dates"
/// index `values` (0 the default, k the k-th window), and the bar length a market-on-close is priced at the end of
/// (0: at the bar's start, as every other fill). As the IR carries it, after the calendar tables:
///
/// ```text
/// timetable <id> <calendar id> <bar µs> <n> <value 0> ... <value n-1>
/// ```
#[derive(Clone, Debug)]
pub(crate) struct Timetable {
    pub table: Table,
    pub values: Arc<[f64]>,
    pub bar: f64,
    /// The last bucket's value: an instant at or past the table's end reads it (rows there are refused first).
    last: f64,
}

impl Table {
    /// The smallest and largest bucket date (over every run and repetition: the extremes are at the corners).
    pub(crate) fn date_range(&self) -> (i64, i64) {
        let (mut lo, mut hi) = (i64::MAX, i64::MIN);
        for g in self.groups.iter() {
            for run in &self.runs[g.first..g.first + g.n] {
                for k in [0, run.n - 1] {
                    for r in [0, g.count - 1] {
                        let d = run.date + k * run.dstep + r * g.dperiod;
                        lo = lo.min(d);
                        hi = hi.max(d);
                    }
                }
            }
        }
        (lo, hi)
    }

    /// The date of the last bucket.
    fn last_date(&self) -> i64 {
        match self.groups.last() {
            Some(g) => {
                let run = &self.runs[g.first + g.n - 1];
                run.date + (run.n - 1) * run.dstep + (g.count - 1) * g.dperiod
            }
            None => 0,
        }
    }
}

impl Timetable {
    /// A timetable over `table`, checked: at least a default and one window, every value finite and at least 0,
    /// `bar` a whole number of µs from 0 to 2^53, and every bucket date an index into `values`.
    pub(crate) fn new(table: Table, values: Vec<f64>, bar: f64) -> Result<Timetable, String> {
        if values.len() < 2 {
            return Err("a timetable has a default and at least one window's value".into());
        }
        if !values.iter().all(|v| *v >= 0.0 && v.is_finite()) {
            return Err("a timetable's values are finite and at least 0".into());
        }
        if !(bar >= 0.0 && bar < LIMIT as f64 && bar.fract() == 0.0) {
            return Err(format!("a timetable's bar {bar} is a whole number of µs from 0 to 2^53"));
        }
        let (lo, hi) = table.date_range();
        if lo < 0 || hi >= values.len() as i64 {
            return Err(format!("a timetable's buckets index values {lo} to {hi}, beyond its {} values", values.len()));
        }
        let last = values.get(table.last_date() as usize).copied().unwrap_or(f64::NAN);
        Ok(Timetable { table, values: values.into(), bar, last })
    }

    /// The value at `t`: the bucket holding it (the cursor moves forward only; `None` until the first lookup).
    #[inline]
    pub(crate) fn value(&self, cursor: &mut Option<Cursor>, t: f64) -> f64 {
        let c = cursor.get_or_insert_with(|| self.table.locate(t));
        if !self.table.seek(c, t) {
            *cursor = None; // past the end: the next lookup starts afresh
            return self.last;
        }
        self.values.get(self.table.at(c).date as usize).copied().unwrap_or(self.last)
    }
}
