# weir-signals

Run compiled [Weir](https://github.com/Dodaflop1/weir) trading signals from Rust, with no Python in the process.

Weir is a small language for trading signals, embedded in Python. You write a signal once, and Weir's compiler checks its units (no adding a price to a volume) and its lookahead (no peeking at the future) before it runs. The same compiled signal then runs over history (a backtest) and one tick at a time (live), and both schedules give the same bits. This crate is Weir's engine: it loads a signal saved from Python and runs it, in either schedule, from a Rust program.

- **Zero dependencies**, and `Program` is `Send + Sync`.
- **Backtest == live, bit for bit**: `Program::backtest` and `Stream::update` give the same `f64` bits, and the same bits as Weir's Python engines.
- **The tick path never allocates and never panics**, for any input values (see [Guarantees](#guarantees)).

The Python package, where signals are written and compiled, is [`weir-signals` on PyPI](https://pypi.org/project/weir-signals/) (imported as `weir`). The crate and the Python package share one version number. Weir's documentation is at [dodaflop1.github.io/weir](https://dodaflop1.github.io/weir/).

```toml
[dependencies]
weir-signals = "0.9"
```

## Saving a signal (Python)

```python
from weir import signal, Price, Time, Ratio, rolling_mean, rolling_std

@signal
def mean_rev(close: Price, t: Time) -> Ratio:
    return (close - rolling_mean(close, 20)) / rolling_std(close, "10min", t=t)

mean_rev.save("mean_rev.weir-ir")
```

The file is text (IR 7 to 27): it names every input and output, gives their units, and says which inputs are timestamps.

## Loading it (Rust)

```rust,no_run
use weir_signals::Program;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let program = Program::load("mean_rev.weir-ir")?;
    // or bake the file into the binary:
    // let program = Program::from_ir(include_str!("mean_rev.weir-ir"))?;

    for input in program.inputs() {
        println!("{} ({}){}", input.name(), input.unit(), if input.is_time() { ", a timestamp" } else { "" });
    }
    let close = program.input_index("close").ok_or("no input `close`")?;
    let t = program.input_index("t").ok_or("no input `t`")?;
    assert_eq!((close, t), (0, 1));
    Ok(())
}
```

Loading never panics: any bytes give either a `Program` or a `LoadError` (an unreadable file, a malformed line, an IR version this engine doesn't read, ...). The examples below use `Program::from_ir` with the text of a saved file, so they run as they are.

## Live: one tick at a time

A `Stream` holds the live state of one program. Inputs are positional `f64` slices, in the order `Program::inputs` lists them; resolve names to positions once, at start-up. Timestamps are integer microseconds since the Unix epoch, held in an `f64`.

```rust
use weir_signals::{Program, TickError};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // mean_rev from above, as `mean_rev.save(path)` writes it
    let program = Program::from_ir(
        "weir-ir 7\nsignal mean_rev\ninput 0 close Price\ninput 1 t Time time\noutput 0 value Ratio\n\
         inputs 2\nnodes 6\ninput 0 1 0.0\nrmean 1 0 1 20.0\nsub 2 0 1 0\ninput 0 1 1.0\n\
         trstd 2 0 3 1 600000000.0\ndiv 2 2 4 0\noutput 5\n",
    )?;
    let mut stream = program.stream();
    stream.reserve_time_windows(4096); // room for the "10min" window, so ticks never allocate

    let t0 = 1.7e15; // microseconds since the epoch
    let z = stream.update(&[101.5, t0])?; // returns the first output
    assert!(z.is_nan()); // not enough history yet: NaN is data, not an error

    let mut out = vec![0.0; program.outputs().len()];
    stream.update_into(&[101.7, t0 + 1e6], &mut out)?; // writes every output

    // A timestamp older than the last one is rejected, and the stream is left as it was.
    let err = stream.update(&[101.9, t0]).unwrap_err();
    assert!(matches!(err, TickError::TimeWentBack { .. }));
    assert_eq!(stream.ticks(), 2);
    Ok(())
}
```

`Stream::warmup` feeds history at start-up, to fill the windows before the first live tick. `Clone` on a stream makes an independent copy.

## Backtest: whole columns

`Program::backtest` runs over one column per input and gives exactly the bits a fresh stream would give, tick by tick.

```rust
use weir_signals::Program;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // `close - lag(close, 1)`
    let program = Program::from_ir(
        "weir-ir 7\nsignal change\ninput 0 close Price\noutput 0 value Price\n\
         inputs 1\nnodes 3\ninput 0 1 0.0\nlag 1 0 1 1.0\nsub 2 0 1 0\noutput 2\n",
    )?;
    let close = [100.0, 101.5, 101.0];
    let mut out = vec![0.0; close.len() * program.outputs().len()]; // output j at row i: out[j * rows + i]
    program.backtest(&[&close], &mut out)?;

    let mut stream = program.stream();
    for (i, &c) in close.iter().enumerate() {
        assert_eq!(stream.update(&[c])?.to_bits(), out[i].to_bits());
    }
    assert_eq!(&out[1..], &[1.5, -0.5]);
    Ok(())
}
```

## Panels: many instruments

A signal runs over many instruments at once. Each instrument is a *lane* with its own state, which steps only on the rows where that instrument is present. The cross-sectional ops (`cs_rank`, `cs_zscore`, `cs_demean`, ...) compare the lanes present at the same row. `Program::backtest_panel` runs a whole grid, lane-major, with a presence mask; a `PanelStream` takes one cross-section per call, and adds a lane (with fresh state) when an instrument lists.

```rust
use weir_signals::Program;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // `cs_demean(close)`: each instrument's close minus the mean of the closes present
    let program = Program::from_ir(
        "weir-ir 7\nsignal demeaned\ninput 0 close Price\noutput 0 value Price\n\
         inputs 1\nlanes 1\nnodes 4\ninput 0 1 0.0\nconst 0 1 nan\nconst 0 1 nan\n\
         cs_demean 3 0 1 2 0\noutput 3\n",
    )?;
    assert!(program.is_panel());

    // Live: three lanes, the third absent from this cross-section.
    let mut live = program.panel_stream();
    let mut out = vec![0.0; 3];
    live.update(&[10.0, 20.0, 0.0], &[true, true, false], &mut out)?;
    assert_eq!(&out[..2], &[-5.0, 5.0]);
    assert!(out[2].is_nan()); // absent lanes give NaN

    // Backtest: 2 lanes on a grid of 2 rows; lane l at row r is at [l * rows + r].
    let (lanes, rows) = (2, 2);
    let close = [10.0, 11.0, /* lane 1: */ 20.0, 0.0];
    let presence = [true, true, /* lane 1: */ true, false];
    let mut grid = vec![0.0; lanes * rows];
    program.backtest_panel(&[&close], &presence, lanes, rows, &mut grid)?;
    assert_eq!(&grid[..3], &[-5.0, 0.0, 5.0]);
    Ok(())
}
```

Lane order matters: sums run in lane order and ties break by lane, so a backtest and a live process must number instruments the same way. Weir's Python package numbers them by first timestamp, then by name, which is also the order in which a live process first sees them.

## Guarantees

- **Same bits.** A backtest and a stream fed the same rows give identical `f64` bits, and so do Weir's Python engines. Golden files saved by every IR version are checked in CI, so an old file never runs differently.
- **No allocation on the tick path.** Once a stream exists, `Stream::update`, `Stream::update_into` and `PanelStream::update` never allocate, rejected calls included. The exceptions are explicit: a count window longer than 4,096 steps (`rolling_mean(x, 100_000)`) grows during its own first `n` steps instead of reserving the whole window when the program loads, and never allocates after that (a gated window steps once per completed bar and a panel lane only where it is present, so a 5,000-bar window on a daily gate grows over 5,000 daily bars unless you warm up on history); a time window (`rolling_mean(x, "5min", t=t)`) allocates when it holds more points than it ever has, so reserve room with `reserve_time_windows` or warm up on representative history; and a `PanelStream` allocates when it adds a lane (`reserve_lanes` reserves the shared space).
- **No panics.** Loading never panics on any bytes, and the tick path never panics on any input values (NaN, ±inf, any bit pattern). Fuzz targets and an allocation-counting test check both.
- **Rejected calls change nothing.** A wrong input count, or a timestamp that is NaN or goes backwards, is a `TickError`, and the stream is left exactly as it was.

## More

- [Rust and C in detail](https://github.com/Dodaflop1/weir/blob/main/docs/rust.md): the full guide, the `weir-run` example binary, the C header and the file format.
- [Design 0006](https://github.com/Dodaflop1/weir/blob/main/docs/design/0006-rust-api.md): why the API looks the way it does.
- [Weir on GitHub](https://github.com/Dodaflop1/weir), and on [PyPI](https://pypi.org/project/weir-signals/).

The minimum supported Rust version is 1.66. Licensed under MIT.
