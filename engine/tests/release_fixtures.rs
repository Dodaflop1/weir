//! The release fixtures in `tests/release/` (design 0042, §4): what each published version saved, which every later
//! version must reproduce. For each program: the saved file loads and gives its output bits through both schedules
//! (backtest and live), and the snapshot taken part of the way through restores and continues with the same bits.
//! `tests/test_release_fixtures.py` checks the same files from Python; the format is in `tests/release/README.md`.
//! The files are never edited: a failure here means that a program or a snapshot that users saved no longer behaves
//! as it did.
// Not in the published crate, so not bound by its `rust-version` (Cargo.toml).
#![allow(clippy::incompatible_msrv)]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use weir_signals::{ChainBars, ChainOpenInterest, EventColumns, PanelStream, Program, Stream};

/// The saved values that the owner lets later versions give differently: the program, the output, the row and the new
/// value. The same list, with the reasons, is `CORRECTED` in `tests/release/exceptions.py`; a test compares the two.
const CORRECTED: [(&str, &str, usize, f64); 3] = [
    ("0.8.1/account_rules_end", "rule_level", 12, 397.5),
    ("0.8.1/account_rules_end", "rule_level", 36, 401.25),
    ("0.8.1/account_rules_end", "rule_level", 60, 445.25),
];

/// A float's hex digits, with the zeros at its end left out.
fn float(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(&format!("{s:0<16}"), 16).unwrap_or_else(|_| panic!("bad hex {s:?}")))
}

/// Rows of floats; `=` is the value above it.
fn rows(lines: &[String]) -> Vec<Vec<f64>> {
    let mut out: Vec<Vec<f64>> = Vec::with_capacity(lines.len());
    for line in lines {
        let row = line.split_whitespace().enumerate()
            .map(|(j, s)| if s == "=" { out.last().expect("a row above")[j] } else { float(s) }).collect();
        out.push(row);
    }
    out
}

/// One event: its input, its lane (none on one instrument, or for a table that every instrument shares) and its
/// values: `known_at`, the fields, then the period and the revision where declared.
type Event = (usize, Option<usize>, Vec<f64>);

/// A contract, and its open, high, low, close and volume.
type ContractBar = (usize, [f64; 5]);

struct Fixture {
    name: String,
    program: Program,
    rows: usize,
    /// How many steps ran before the snapshot, and the snapshot; none for a program that only backtests.
    snapshot: Option<(usize, Vec<u8>)>,
    events: Vec<Event>,
    /// Where live gets the events later than the table says: the step before which it gets one, and the event.
    pushes: Option<Vec<(usize, Event)>>,
    /// The lanes, once they have a row, of the instruments whose events the snapshot holds for it.
    listing: Vec<usize>,
    inputs: Vec<Vec<f64>>,
    cells: Vec<(usize, usize)>,
    bars: Vec<(usize, Vec<f64>)>,
    outputs: Vec<Vec<f64>>,
}

fn read(path: &Path) -> Fixture {
    let name = format!("{}/{}", path.parent().unwrap().file_name().unwrap().to_string_lossy(),
                       path.file_stem().unwrap().to_string_lossy());
    let program = Program::load(path).unwrap_or_else(|e| panic!("{name}: {e}"));
    let text = fs::read_to_string(path.with_extension("data")).unwrap();
    let (mut keys, mut sections): (HashMap<&str, &str>, HashMap<&str, Vec<String>>) = Default::default();
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        if let Some(head) = line.strip_prefix('[') {
            let (section, n) = head.trim_end_matches(']').split_once(' ').unwrap();
            sections.insert(section, lines.by_ref().take(n.parse().unwrap()).map(String::from).collect());
        } else if let Some((key, value)) = line.split_once(' ') {
            keys.insert(key, value);
        }
    }
    let section = |s: &str| sections.get(s).cloned().unwrap_or_default();
    let snapshot = keys.get("snapshot-after")
        .map(|k| (k.parse().unwrap(), fs::read(path.with_extension("weir-state")).unwrap()));
    let mut outputs = rows(&section("outputs"));
    for (_, output, row, value) in CORRECTED.iter().filter(|c| c.0 == name) {
        let j = program.outputs().iter().position(|o| o.name() == *output).expect("a corrected output");
        assert!(outputs[*row][j].to_bits() != value.to_bits(), "{name}: `{output}` at row {row} needs no correction");
        outputs[*row][j] = *value;
    }
    let two = |l: &String| {
        let (a, b) = l.split_once(' ').unwrap();
        (a.parse().unwrap(), b.parse().unwrap())
    };
    Fixture {
        program,
        rows: keys["rows"].parse().unwrap(),
        snapshot,
        events: section("events").iter().map(|l| {
            let tok: Vec<&str> = l.split_whitespace().collect();
            (tok[0].parse().unwrap(), tok[1].parse().ok(), tok[2..].iter().map(|s| float(s)).collect())
        }).collect(),
        pushes: sections.get("pushes").map(|lines| lines.iter().map(|l| {
            let tok: Vec<&str> = l.split_whitespace().collect();
            (tok[0].parse().unwrap(), (tok[1].parse().unwrap(), None, tok[2..].iter().map(|s| float(s)).collect()))
        }).collect()),
        listing: keys.get("listing-lanes").map_or(Vec::new(), |v| {
            v.split_whitespace().map(|l| l.parse().unwrap()).collect()
        }),
        inputs: rows(&section("inputs")),
        cells: section("cells").iter().map(two).collect(),
        bars: section("bars").iter().map(|l| {
            let tok: Vec<&str> = l.split_whitespace().collect();
            (tok[1].parse().unwrap(), std::iter::once(tok[0]).chain(tok[2..].iter().copied()).map(float).collect())
        }).collect(),
        outputs,
        name,
    }
}

fn fixtures() -> Vec<Fixture> {
    let dir: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("tests").join("release");
    let mut files: Vec<PathBuf> = fs::read_dir(dir).expect("tests/release exists")
        .map(|e| e.unwrap().path()).filter(|p| p.is_dir())
        .flat_map(|d| fs::read_dir(d).unwrap().map(|e| e.unwrap().path()))
        .filter(|p| p.extension().is_some_and(|e| e == "weir-ir")).collect();
    files.sort();
    files.iter().map(|p| read(p)).collect()
}

impl Fixture {
    fn check(&self, what: &str, row: usize, got: &[f64]) {
        let want = &self.outputs[row];
        assert_eq!(got.len(), want.len(), "{}: {what}", self.name);
        for (j, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(g.to_bits() == w.to_bits(), "{}: {what}: output `{}` at row {row}: {g} != {w}", self.name,
                    self.program.outputs()[j].name());
        }
    }

    fn columns(&self) -> Vec<Vec<f64>> {
        (0..self.program.inputs().len()).map(|j| self.inputs.iter().map(|r| r[j]).collect()).collect()
    }

    fn check_columns(&self, out: &[f64]) {
        let k = self.program.outputs().len();
        for i in 0..self.rows {
            let row: Vec<f64> = (0..k).map(|j| out[j * self.rows + i]).collect();
            self.check("backtest", i, &row);
        }
    }

    /// Each event input's table, by column.
    fn tables(&self) -> Vec<Table> {
        self.program.event_inputs().iter().enumerate().map(|(k, e)| {
            let events: Vec<&Event> = self.events.iter().filter(|v| v.0 == k).collect();
            let column = |j: usize| events.iter().map(|v| v.2[j]).collect::<Vec<f64>>();
            let n = e.fields().len();
            Table {
                known_at: column(0),
                fields: (1..=n).map(column).collect(),
                period: e.has_period().then(|| column(n + 1)),
                revision: e.has_revision().then(|| column(n + 1 + usize::from(e.has_period()))),
                lane: events.first().and_then(|v| v.1).map(|_| events.iter().map(|v| v.1.unwrap()).collect()),
            }
        }).collect()
    }

    /// Give `stream` the events that arrive before step `step`.
    fn push(&self, stream: &mut Stream, step: usize) {
        let all = self.events.iter().map(|e| (0, e));
        let events: Vec<(usize, &Event)> = self.pushes.as_ref()
            .map_or_else(|| all.collect(), |p| p.iter().map(|(s, e)| (*s, e)).collect());
        for (_, (input, _, values)) in events.into_iter().filter(|e| e.0 == step) {
            stream.push_event(*input, values[0], &values[1..]).unwrap_or_else(|e| panic!("{}: {e}", self.name));
        }
    }

    fn single(&self) {
        let (p, k) = (&self.program, self.program.outputs().len());
        let columns = self.columns();
        let refs: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
        let mut out = vec![0.0; k * self.rows];
        if self.events.is_empty() {
            p.backtest(&refs, &mut out).unwrap_or_else(|e| panic!("{}: {e}", self.name));
        } else {
            let tables = self.tables();
            let fields: Vec<Vec<&[f64]>> = tables.iter().map(Table::fields).collect();
            let events: Vec<EventColumns> = tables.iter().zip(&fields).map(|(t, f)| t.columns(f)).collect();
            p.backtest_events(&refs, &events, &mut out).unwrap_or_else(|e| panic!("{}: {e}", self.name));
        }
        self.check_columns(&out);

        let run = |what: &str, stream: &mut Stream, from: usize| {
            let mut out = vec![0.0; k];
            for i in from..self.rows {
                if i > from {
                    self.push(stream, i); // the snapshot already has those of its own step
                }
                stream.update_into(&self.inputs[i], &mut out).unwrap_or_else(|e| panic!("{}: {what}: {e}", self.name));
                self.check(what, i, &out);
            }
        };
        let mut live = p.stream();
        for input in 0..p.event_inputs().len() {
            live.reserve_events(input, self.events.len()).unwrap();
        }
        self.push(&mut live, 0);
        run("live", &mut live, 0);
        if let Some((k, state)) = &self.snapshot {
            // the snapshot holds the events already pushed
            let mut live = Stream::restore(p, state).unwrap_or_else(|e| panic!("{}: {e}", self.name));
            run("restored", &mut live, *k);
        }
    }

    fn panel(&self) {
        let (p, k) = (&self.program, self.program.outputs().len());
        let lanes = 1 + self.cells.iter().map(|c| c.1).max().unwrap();
        let steps = 1 + self.cells.last().unwrap().0;
        let (row, lane): (Vec<usize>, Vec<usize>) = self.cells.iter().copied().unzip();
        let columns = self.columns();
        let refs: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
        let mut out = vec![0.0; k * self.rows];
        if self.events.is_empty() {
            p.backtest_panel_long(&refs, &row, &lane, lanes, steps, &mut out)
                .unwrap_or_else(|e| panic!("{}: {e}", self.name));
        } else {
            let tables = self.tables();
            let fields: Vec<Vec<&[f64]>> = tables.iter().map(Table::fields).collect();
            let events: Vec<EventColumns> = tables.iter().zip(&fields).map(|(t, f)| t.columns(f)).collect();
            p.backtest_panel_long_events(&refs, &row, &lane, lanes, steps, &events, &mut out)
                .unwrap_or_else(|e| panic!("{}: {e}", self.name));
        }
        self.check_columns(&out);

        // `listed`: the lane of each instrument whose events wait for its first row, in order
        let run = |what: &str, stream: &mut PanelStream, from: usize, mut listed: Vec<usize>| {
            for step in from..steps {
                let here: Vec<usize> = (0..self.rows).filter(|&i| row[i] == step).collect();
                let before = stream.lanes();
                let n = here.iter().map(|&i| lane[i] + 1).max().unwrap_or(0).max(before);
                let (mut values, mut present) = (vec![f64::NAN; n * self.inputs[0].len()], vec![false; n]);
                for &i in &here {
                    present[lane[i]] = true;
                    values[lane[i] * self.inputs[i].len()..][..self.inputs[i].len()].copy_from_slice(&self.inputs[i]);
                }
                let given: Vec<(usize, usize)> = (before..n)
                    .filter_map(|l| listed.iter().position(|&x| x == l).map(|j| (l, j))).collect();
                let mut out = vec![0.0; n * k];
                stream.update_listings(&values, &present, &given, &mut out)
                    .unwrap_or_else(|e| panic!("{}: {what}: {e}", self.name));
                listed.retain(|l| !given.iter().any(|g| g.0 == *l));
                for &i in &here {
                    self.check(what, i, &out[lane[i] * k..][..k]);
                }
            }
        };
        let mut live = p.panel_stream();
        let mut listed: Vec<usize> = Vec::new();
        for (input, lane, values) in &self.events {
            live.reserve_events(*input, self.events.len()).unwrap();
            match lane {
                None => {
                    live.push_event(*input, None, values[0], &values[1..]).unwrap();
                }
                Some(l) => {
                    let j = listed.iter().position(|x| x == l).unwrap_or_else(|| {
                        listed.push(*l);
                        listed.len() - 1
                    });
                    live.push_listing(j, *input, values[0], &values[1..]).unwrap();
                }
            }
        }
        run("live", &mut live, 0, listed);
        if let Some((k, state)) = &self.snapshot {
            let mut live = PanelStream::restore(p, state).unwrap_or_else(|e| panic!("{}: {e}", self.name));
            run("restored", &mut live, *k, self.listing.clone());
        }
    }

    fn chain(&self) {
        let (p, k) = (&self.program, self.program.outputs().len());
        let contract: Vec<usize> = self.bars.iter().map(|b| b.0).collect();
        let c: Vec<Vec<f64>> = (0..6).map(|j| self.bars.iter().map(|b| b.1[j]).collect()).collect();
        let bars = ChainBars { t: &c[0], contract: &contract, open: &c[1], high: &c[2], low: &c[3], close: &c[4],
                               volume: &c[5] };
        // a chain's events are its open interest: the contract, when it was known, the value
        let oi_contract: Vec<usize> = self.events.iter().map(|e| e.1.unwrap()).collect();
        let (known, value): (Vec<f64>, Vec<f64>) = self.events.iter().map(|e| (e.2[0], e.2[1])).unzip();
        let interest = ChainOpenInterest { known_at: &known, contract: &oi_contract, value: &value };
        let interest = if known.is_empty() { None } else { Some(&interest) };
        let mut out = vec![0.0; k * self.bars.len()];
        let (run, _) = p.backtest_chain(&bars, interest, &mut out).unwrap_or_else(|e| panic!("{}: {e}", self.name));
        assert_eq!(run.rows, self.rows, "{}", self.name);
        self.check_columns(&out);

        // one step per bar start; a step that reaches no contract the program holds gives no row
        let mut steps: Vec<(f64, Vec<ContractBar>)> = Vec::new();
        for (contract, b) in &self.bars {
            if steps.last().is_none_or(|s| s.0 != b[0]) {
                steps.push((b[0], Vec::new()));
            }
            steps.last_mut().unwrap().1.push((*contract, [b[1], b[2], b[3], b[4], b[5]]));
        }
        let run = |what: &str, stream: &mut Stream, from: usize, mut row: usize| {
            let (mut out, mut starts) = (vec![0.0; k], Vec::new());
            for (t, bars) in &steps[from..] {
                starts.push(row);
                if stream.update_chain(*t, bars, &mut out).unwrap_or_else(|e| panic!("{}: {what}: {e}", self.name)) {
                    self.check(what, row, &out);
                    row += 1;
                }
            }
            assert_eq!(row, self.rows, "{}: {what}", self.name);
            starts
        };
        let mut live = p.stream();
        live.reserve_chain(4, 64.max(known.len())).unwrap();
        for ((&contract, &t), &v) in oi_contract.iter().zip(&known).zip(&value) {
            live.open_interest(contract, t, v).unwrap();
        }
        let starts = run("live", &mut live, 0, 0);
        if let Some((k, state)) = &self.snapshot {
            let mut live = Stream::restore(p, state).unwrap_or_else(|e| panic!("{}: {e}", self.name));
            run("restored", &mut live, *k, starts[*k]);
        }
    }
}

struct Table {
    known_at: Vec<f64>,
    fields: Vec<Vec<f64>>,
    period: Option<Vec<f64>>,
    revision: Option<Vec<f64>>,
    lane: Option<Vec<usize>>,
}

impl Table {
    fn fields(&self) -> Vec<&[f64]> {
        self.fields.iter().map(Vec::as_slice).collect()
    }

    fn columns<'a>(&'a self, fields: &'a [&'a [f64]]) -> EventColumns<'a> {
        EventColumns { known_at: &self.known_at, fields, period: self.period.as_deref(),
                       revision: self.revision.as_deref(), lane: self.lane.as_deref() }
    }
}

#[test]
#[cfg_attr(miri, ignore = "replays every release's programs: too slow under Miri")]
fn every_release_still_loads_runs_and_restores() {
    let all = fixtures();
    assert!(all.len() >= 73, "release fixtures missing: {} programs", all.len());
    for (program, ..) in CORRECTED {
        assert!(all.iter().any(|f| f.name == program), "no program {program} to correct");
    }
    for f in &all {
        if !f.bars.is_empty() {
            f.chain();
        } else if !f.cells.is_empty() {
            f.panel();
        } else {
            f.single();
        }
    }
}
