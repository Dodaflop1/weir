//! `weir-run`: load a saved Weir program and run it on columns of data, with
//! no Python in the process.
//!
//! ```text
//! weir-run PROGRAM DATA              run tick by tick (Stream::update_into)
//! weir-run --backtest PROGRAM DATA   run over whole columns (Program::backtest)
//! weir-run --panel PROGRAM PANEL     run a panel row by row (PanelStream::update)
//! weir-run --panel --backtest PROGRAM PANEL
//!                                    run a whole panel (Program::backtest_panel)
//! weir-run --describe PROGRAM        print the program's inputs and outputs
//! weir-run --version                 print the IR versions this engine reads
//! ```
//!
//! Live runs (without `--backtest`) also take `--restore STATE`, to start
//! from a snapshot (`Stream::restore` / `PanelStream::restore`, e.g. one
//! Python's `live.save_state(path)` wrote) instead of a fresh stream, and
//! `--save-state OUT`, to write the stream's snapshot to `OUT` after the run.
//! A restored panel keeps its lanes: the panel file's lanes are numbered as
//! the snapshot's, and a lane past them is added at its first present row.
//!
//! `PROGRAM` is a `.weir-ir` file, e.g. from Python's `signal.save(path)`.
//! `DATA` is a binary file of input columns: the 8 bytes `weircols`, then the
//! number of columns and the number of rows as little-endian `u64`s, then
//! each column in turn as little-endian `f64`s, in the order the program
//! lists its inputs (`--describe` shows it). Timestamps are integer
//! microseconds since the Unix epoch; a ticked price input takes whole tick
//! counts.
//!
//! The output is one line per tick, each output's `f64` bits as 16 hex
//! digits, separated by spaces, so results compare bit for bit.
//!
//! `PANEL` holds many instruments (design 0004): the 8 bytes `weirpanl`, the
//! number of input columns, lanes and rows as little-endian `u64`s, then the
//! presence mask (`lanes * rows` little-endian `f64`s, nonzero where lane l
//! has row r, at `l * rows + r`), then each input column laid out the same
//! way, lane after lane. The output is one line per present cell, by row and
//! then lane: the row, the lane, then each output's bits. Live, a lane is
//! added (with fresh state) at the first row where it is present.
//!
//! Exit status: 0 on success, 1 for a usage error, 2 if the program does not
//! load, 3 if the engine rejects the data (e.g. a timestamp goes backwards),
//! 4 if the data file is unreadable or malformed, 5 if the snapshot given to
//! `--restore` is refused (or `--save-state` can't be written).
//!
//! Build it with `cargo build --release --example weir-run`.
// Not in the published crate, so not bound by its `rust-version` (Cargo.toml).
#![allow(clippy::incompatible_msrv)]

use std::io::{BufWriter, Write};
use std::process::ExitCode;

use weir_signals::{PanelStream, Program, Stream};

const MAGIC: &[u8; 8] = b"weircols";
const PANEL_MAGIC: &[u8; 8] = b"weirpanl";
const USAGE: &str = "usage: weir-run [--backtest] PROGRAM DATA | weir-run --panel [--backtest] PROGRAM PANEL | \
                     weir-run --describe PROGRAM | weir-run --version; live runs also take --restore STATE and \
                     --save-state OUT";

/// What a run does besides reading the program and the data.
#[derive(Default)]
struct Opts<'a> {
    backtest: bool,
    panel: bool,
    restore: Option<&'a str>,
    save_state: Option<&'a str>,
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let strs: Vec<&str> = args.iter().map(String::as_str).collect();
    match strs.as_slice() {
        ["--version"] => {
            let (min, max) = Program::supported_ir_versions();
            let skipped: Vec<String> = (min..=max).filter(|&v| !Program::reads_ir_version(v)).map(|v| v.to_string()).collect();
            let except = match skipped.split_last() {
                None => String::new(),
                Some((last, [])) => format!(" except {last}"),
                Some((last, rest)) => format!(" except {} and {last}", rest.join(", ")),
            };
            println!("weir-run (weir-signals {}): reads IR {min} to {max}{except}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        ["--describe", program] => {
            return match load(program) {
                Ok(p) => {
                    describe(&p);
                    ExitCode::SUCCESS
                }
                Err(code) => code,
            }
        }
        _ => {}
    }
    match parse(&strs) {
        Some((opts, program, data)) if opts.panel => run_panel(program, data, &opts),
        Some((opts, program, data)) => run(program, data, &opts),
        None => {
            eprintln!("{USAGE}");
            ExitCode::from(1)
        }
    }
}

/// The options, the program and the data, or `None` for a usage error.
fn parse<'a>(args: &[&'a str]) -> Option<(Opts<'a>, &'a str, &'a str)> {
    let mut opts = Opts::default();
    let mut paths = Vec::new();
    let mut it = args.iter().copied();
    while let Some(a) = it.next() {
        match a {
            "--backtest" => opts.backtest = true,
            "--panel" => opts.panel = true,
            "--restore" => opts.restore = Some(it.next()?),
            "--save-state" => opts.save_state = Some(it.next()?),
            _ if a.starts_with("--") => return None,
            _ => paths.push(a),
        }
    }
    if opts.backtest && (opts.restore.is_some() || opts.save_state.is_some()) {
        return None; // snapshots are of live streams
    }
    match paths.as_slice() {
        [program, data] => Some((opts, program, data)),
        _ => None,
    }
}

/// The snapshot in `path`, or exit status 5.
fn read_state(path: &str) -> Result<Vec<u8>, ExitCode> {
    std::fs::read(path).map_err(|e| {
        eprintln!("weir-run: {path}: {e}");
        ExitCode::from(5)
    })
}

/// Write a snapshot to `path`: exit status 5 if it can't be written.
fn write_state(path: &str, bytes: &[u8]) -> Result<(), ExitCode> {
    std::fs::write(path, bytes).map_err(|e| {
        eprintln!("weir-run: {path}: {e}");
        ExitCode::from(5)
    })
}

fn load(path: &str) -> Result<Program, ExitCode> {
    Program::load(path).map_err(|e| {
        eprintln!("weir-run: {path}: {e}");
        ExitCode::from(2)
    })
}

fn describe(p: &Program) {
    println!("ir {}", p.ir_version());
    println!("fingerprint {:016x}", p.fingerprint());
    if let Some(name) = p.name() {
        println!("signal {name}");
    }
    if let Some(writer) = p.writer() {
        println!("writer {writer}");
    }
    for (i, s) in p.inputs().iter().enumerate() {
        let mut line = format!("input {i} {} {}", s.name(), s.unit());
        if s.is_time() {
            line.push_str(" time");
        }
        if let Some((n, d)) = s.tick() {
            line.push_str(&format!(" tick={n}/{d}"));
        }
        println!("{}", line.trim_end());
    }
    for (j, s) in p.outputs().iter().enumerate() {
        println!("{}", format!("output {j} {} {}", s.name(), s.unit()).trim_end());
    }
}

/// Columns from a `weircols` file.
fn read_columns(path: &str) -> Result<Vec<Vec<f64>>, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let (magic, rest) = bytes.split_at_checked(8).ok_or("too short for the header")?;
    if magic == PANEL_MAGIC {
        return Err("a weirpanl file holds a panel: run it with --panel".into());
    }
    if magic != MAGIC {
        return Err("not a weircols file (bad magic)".into());
    }
    let word = |b: &[u8]| -> u64 { u64::from_le_bytes(b.try_into().unwrap_or([0; 8])) };
    let (head, body) = rest.split_at_checked(16).ok_or("too short for the header")?;
    let (n, t) = (word(&head[..8]), word(&head[8..]));
    let expected = n.checked_mul(t).and_then(|c| c.checked_mul(8)).ok_or("column sizes overflow")?;
    if body.len() as u64 != expected {
        return Err(format!("{n} columns of {t} rows need {expected} bytes of data, found {}", body.len()));
    }
    if n > 1 << 16 {
        return Err(format!("{n} columns is more than any program takes"));
    }
    let t = t as usize;
    if t == 0 {
        return Ok(vec![Vec::new(); n as usize]);
    }
    // `body.len()` is a multiple of 8 (checked above), so nothing is left over
    let (words, _) = body.as_chunks::<8>();
    Ok(words.iter().map(|b| f64::from_bits(u64::from_le_bytes(*b))).collect::<Vec<_>>()
        .chunks(t).map(<[f64]>::to_vec).collect())
}

fn run(program: &str, data: &str, opts: &Opts) -> ExitCode {
    let backtest = opts.backtest;
    let p = match load(program) {
        Ok(p) => p,
        Err(code) => return code,
    };
    let columns = match read_columns(data) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("weir-run: {data}: {e}");
            return ExitCode::from(4);
        }
    };
    let cols: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
    let k = p.outputs().len();
    let t = cols.first().map_or(0, |c| c.len());
    let mut out = std::io::stdout().lock();
    let mut w = BufWriter::new(&mut out);
    let mut line = String::with_capacity(17 * k);
    let mut emit = |w: &mut BufWriter<_>, values: &mut dyn Iterator<Item = f64>| {
        line.clear();
        for (j, v) in values.enumerate() {
            if j > 0 {
                line.push(' ');
            }
            line.push_str(&format!("{:016x}", v.to_bits()));
        }
        line.push('\n');
        w.write_all(line.as_bytes())
    };
    let written = if backtest {
        let mut outs = vec![0.0; t * k];
        if let Err(e) = p.backtest(&cols, &mut outs) {
            eprintln!("weir-run: {e}");
            return ExitCode::from(3);
        }
        (0..t).try_for_each(|i| emit(&mut w, &mut (0..k).map(|j| outs[j * t + i])))
    } else {
        let mut stream = match opts.restore.map(read_state) {
            None => p.stream(),
            Some(Err(code)) => return code,
            Some(Ok(bytes)) => match Stream::restore(&p, &bytes) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("weir-run: {}: {e}", opts.restore.unwrap_or_default());
                    return ExitCode::from(5);
                }
            },
        };
        let mut row = vec![0.0; cols.len()];
        let mut outs = vec![0.0; k];
        let mut result = Ok(());
        for i in 0..t {
            for (r, c) in row.iter_mut().zip(&cols) {
                *r = c[i];
            }
            if let Err(e) = stream.update_into(&row, &mut outs) {
                let _ = w.flush();
                eprintln!("weir-run: tick {i}: {e}");
                return ExitCode::from(3);
            }
            result = emit(&mut w, &mut outs.iter().copied());
            if result.is_err() {
                break;
            }
        }
        if let Some(path) = opts.save_state {
            if let Err(code) = write_state(path, &stream.snapshot()) {
                return code;
            }
        }
        result
    };
    match written.and_then(|()| w.flush()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("weir-run: writing the output: {e}");
            ExitCode::from(1)
        }
    }
}

/// A panel from a `weirpanl` file: lanes, rows, presence, lane-major input columns.
type PanelData = (usize, usize, Vec<bool>, Vec<Vec<f64>>);

fn read_panel(path: &str) -> Result<PanelData, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let (magic, rest) = bytes.split_at_checked(8).ok_or("too short for the header")?;
    if magic != PANEL_MAGIC {
        return Err("not a weirpanl file (bad magic)".into());
    }
    let word = |b: &[u8]| -> u64 { u64::from_le_bytes(b.try_into().unwrap_or([0; 8])) };
    let (head, body) = rest.split_at_checked(24).ok_or("too short for the header")?;
    let (n, lanes, rows) = (word(&head[..8]), word(&head[8..16]), word(&head[16..]));
    if n > 1 << 16 {
        return Err(format!("{n} columns is more than any program takes"));
    }
    let cells = lanes.checked_mul(rows).ok_or("the panel's size overflows")?;
    let expected = (n + 1).checked_mul(cells).and_then(|c| c.checked_mul(8)).ok_or("the panel's size overflows")?;
    if body.len() as u64 != expected {
        return Err(format!("{n} columns of {lanes} lanes x {rows} rows need {expected} bytes of data, found {}",
                           body.len()));
    }
    let cells = cells as usize;
    let (words, _) = body.as_chunks::<8>();
    let values: Vec<f64> = words.iter().map(|b| f64::from_bits(u64::from_le_bytes(*b))).collect();
    let (mask, cols) = values.split_at(cells);
    let presence = mask.iter().map(|&p| p != 0.0).collect();
    let columns = if cells == 0 { vec![Vec::new(); n as usize] } else { cols.chunks(cells).map(<[f64]>::to_vec).collect() };
    Ok((lanes as usize, rows as usize, presence, columns))
}

fn run_panel(program: &str, data: &str, opts: &Opts) -> ExitCode {
    let backtest = opts.backtest;
    let p = match load(program) {
        Ok(p) => p,
        Err(code) => return code,
    };
    let (lanes, rows, presence, columns) = match read_panel(data) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("weir-run: {data}: {e}");
            return ExitCode::from(4);
        }
    };
    let k = p.outputs().len();
    let mut out = std::io::stdout().lock();
    let mut w = BufWriter::new(&mut out);
    let emit = |w: &mut BufWriter<_>, r: usize, l: usize, values: &mut dyn Iterator<Item = f64>| {
        let mut line = format!("{r} {l}");
        for v in values {
            line.push_str(&format!(" {:016x}", v.to_bits()));
        }
        line.push('\n');
        w.write_all(line.as_bytes())
    };
    let mut written = Ok(());
    if backtest {
        let cols: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
        let mut outs = vec![0.0; k * lanes * rows];
        if let Err(e) = p.backtest_panel(&cols, &presence, lanes, rows, &mut outs) {
            eprintln!("weir-run: {e}");
            return ExitCode::from(3);
        }
        'rows: for r in 0..rows {
            for l in (0..lanes).filter(|&l| presence[l * rows + r]) {
                written = emit(&mut w, r, l, &mut (0..k).map(|j| outs[(j * lanes + l) * rows + r]));
                if written.is_err() {
                    break 'rows;
                }
            }
        }
    } else {
        let mut stream = match opts.restore.map(read_state) {
            None => p.panel_stream(),
            Some(Err(code)) => return code,
            Some(Ok(bytes)) => match PanelStream::restore(&p, &bytes) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("weir-run: {}: {e}", opts.restore.unwrap_or_default());
                    return ExitCode::from(5);
                }
            },
        };
        if stream.lanes() > lanes {
            eprintln!("weir-run: {data}: the panel has {lanes} lanes, but the snapshot has {}", stream.lanes());
            return ExitCode::from(4);
        }
        stream.reserve_lanes(lanes);
        let mut live = stream.lanes();
        'live: for r in 0..rows {
            if let Some(l) = (0..lanes).rev().find(|&l| presence[l * rows + r]) {
                live = live.max(l + 1);
            }
            let values: Vec<f64> = (0..live).flat_map(|l| columns.iter().map(move |c| c[l * rows + r])).collect();
            let mask: Vec<bool> = (0..live).map(|l| presence[l * rows + r]).collect();
            let mut outs = vec![0.0; live * k];
            if let Err(e) = stream.update(&values, &mask, &mut outs) {
                let _ = w.flush();
                eprintln!("weir-run: row {r}: {e}");
                return ExitCode::from(3);
            }
            for l in (0..live).filter(|&l| mask[l]) {
                written = emit(&mut w, r, l, &mut outs[l * k..(l + 1) * k].iter().copied());
                if written.is_err() {
                    break 'live;
                }
            }
        }
        if let Some(path) = opts.save_state {
            if let Err(code) = write_state(path, &stream.snapshot()) {
                return code;
            }
        }
    }
    match written.and_then(|()| w.flush()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("weir-run: writing the output: {e}");
            ExitCode::from(1)
        }
    }
}
