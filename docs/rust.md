# Running signals from Rust

Weir compiles signals in Python, where the unit, type and lookahead checks live, and runs them on a Rust engine. The engine is also a Rust crate, [`weir-signals`](../engine/) (imported as `weir_signals`), so a production process can load a compiled signal and run it with no Python at all. The design is [0006](design/0006-rust-api.md).

The workflow has two steps:

1. **In Python**, compile the signal as usual and save it: `signal.save("name.weir-ir")`.
2. **In Rust**, load the file with `Program::load` and feed it ticks through a `Stream`.

The results are the same bits as `backtest()` and `live()` in Python.

## Saving a program (Python)

```python
from weir import signal, Price, Time, Ratio, rolling_mean, rolling_std

@signal
def mean_rev(close: Price, t: Time) -> Ratio:
    return (close - rolling_mean(close, 20)) / rolling_std(close, "10min", t=t)

mean_rev.save("mean_rev.weir-ir")   # writes the file
text = mean_rev.saved_ir()          # the same text, as a string
```

`@strategy` objects save the same way. From Rust they produce the broker's 15 named per-bar outputs (`position`, `avg_price`, `cash`, `equity`, ..., `next_entry`, `stop`, `target`); the trade list, intents and `stats()` are derived from those in Python and aren't available from Rust yet.

`save()` refuses two kinds of program, with a compile-style error that points at your source:

| Code | What | Why |
|---|---|---|
| W0501 | Calendar fields: `year`, `month`, `day_of_month`, `weekday`, `hour`, `minute`, `minute_of_day`, `local_date`, `session_open`, `session_close` | Python computes them with its time-zone database. A Rust process computing them on its own could silently disagree (an older tz database, say), so the engine doesn't compute them yet (0006, D3). Compute the field before the signal and pass it in as an ordinary input, or run the signal from Python. |
| W0502 | Cross-sectional (panel) programs: `cs_*` operators and `Category` inputs | The Rust engine runs them from phase 3 of [design 0004](design/0004-cross-sectional.md). `save()` refuses them rather than write a file nothing can load. |

## Loading and running (Rust)

```rust
use weir_signals::{LoadError, Program, TickError};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let program = Program::load("mean_rev.weir-ir")?;
    // or bake the file into the binary:
    // let program = Program::from_ir(include_str!("mean_rev.weir-ir"))?;

    assert_eq!(program.inputs()[0].name(), "close");
    let (close, t) = (program.input_index("close").unwrap(), program.input_index("t").unwrap());
    assert_eq!((close, t), (0, 1));

    let mut stream = program.stream();
    let z = stream.update(&[101.5, 1.7e15])?;          // first output
    let mut outs = vec![0.0; program.outputs().len()];
    stream.update_into(&[101.7, 1.7e15 + 1e6], &mut outs)?;  // every output
    Ok(())
}
```

- **Inputs** are positional `f64` slices, in the order `program.inputs()` lists them. Resolve names to positions once, at start-up; the tick path does no string work.
- **Timestamps** are integer microseconds since the Unix epoch, held in an `f64`. Inputs declared as timestamps (`InputSpec::is_time()`) are checked on every tick: a NaN or a time older than the last accepted one is a `TickError`, and the stream is left exactly as it was.
- **Fixed-point prices** (`Price(tick=0.01)` in Python) take whole **tick counts**, not prices: `InputSpec::tick()` gives the tick as a fraction `(p, q)`, so a price `x` is fed as `x * q / p`, rounded to the nearest integer. Outputs are always plain `f64` prices.
- **A NaN value** is data, not an error, and flows through the kernels as in Python.
- `Program::backtest(&columns, &mut out)` runs whole columns (the backtest schedule) and gives the same bits as feeding the rows one by one; `Stream::warmup` feeds history at start-up.
- `Program` is immutable, `Send + Sync` and cheap to clone; `Stream` is `Send`, and `Clone` makes an independent copy.

### Errors

`Program::load`, `Program::from_ir` and `Program::from_bytes` never panic: any file gives either a program or a `LoadError`.

| `LoadError` | When |
|---|---|
| `Io` | The file can't be read. |
| `UnsupportedVersion { found, min, max, writer }` | The file's IR version is outside what this engine reads (IR 1 to 7). For a newer file the message names the Weir that wrote it and says to upgrade `weir-signals`. |
| `Parse { line, message }` | Malformed text: a bad token, a missing declaration, an argument used before it is defined, bytes that aren't UTF-8, ... |
| `Unsupported { line, op }` | A panel program (IR 6's `lanes` and `cs_*` ops), which this engine doesn't run yet. |
| `NeedsPython { line, feature }` | A `derived` line: a calendar field, which only Python computes (see W0501). |

`Display` gives a one-line message. A `TickError` (`InputCount`, `OutputCount`, `ColumnLength`, `TimeWentBack`, `TimeIsNan`) means the call was rejected and nothing changed.

## The `weir-run` example binary

`weir-run` loads a saved file and runs it on columns of data, which is handy for checking a file before wiring it into a Rust program. Build it from a checkout with `cargo build --release --example weir-run`; it lands in `target/release/examples/`.

```text
weir-run PROGRAM DATA              run tick by tick (Stream::update_into)
weir-run --backtest PROGRAM DATA   run over whole columns (Program::backtest)
weir-run --describe PROGRAM        print the IR version, fingerprint, inputs and outputs
weir-run --version                 print the IR versions this engine reads
```

`DATA` is a binary file: the 8 bytes `weircols`, the number of columns and the number of rows as little-endian `u64`s, then each column in turn as little-endian `f64`s, in input order, with timestamps in microseconds and fixed-point prices in ticks. From numpy:

```python
import struct, numpy as np
t_us = timestamps.astype("datetime64[us]").astype(np.int64).astype(np.float64)
arrays = [close, t_us]
with open("data.cols", "wb") as f:
    f.write(b"weircols" + struct.pack("<QQ", len(arrays), len(arrays[0])))
    for a in arrays:
        f.write(np.ascontiguousarray(a, dtype="<f8").tobytes())
```

The output is one line per tick: each output's `f64` bits as 16 hex digits, so results compare bit for bit. The exit status is 0 on success, 1 for a usage error, 2 if the program doesn't load, 3 if the engine rejects the data (e.g. a timestamp goes backwards) and 4 for a malformed data file.

## The file format (IR 7)

A saved file is text, so it reads well in review and diffs:

```text
weir-ir 7
writer weir-signals 0.1.0
signal mean_rev
input 0 close Price
input 1 t Time time
output 0 value Ratio
inputs 2
nodes 6
input 0 1 0.0
rmean 1 0 1 20.0
sub 2 0 1 0
input 0 1 1.0
trstd 2 0 3 1 600000000.0
div 2 2 4 0
output 5
```

- `weir-ir <version>` comes first. Blank lines and lines starting with `#` are ignored anywhere.
- The declaration lines come before `inputs`:
  - `writer <name> <version>`: what wrote the file. For error messages only; it never changes behaviour.
  - `signal <name>`: the signal's name.
  - `input <i> <name> <unit> [time] [tick=p/q]`, one per input, in order. `time` marks a timestamp input; `tick=p/q` a fixed-point price input that takes tick counts.
  - `output <j> <name> <unit>`, one per output, in order. A signal with one output names it `value`.
  - `derived <field> <tz> <input>` would declare a calendar field; the engine refuses it (`NeedsPython`).
- The rest is the same node format as IR 1 to 6 (`signal.ir.to_text()`), with one node per line: `<op> <nargs> <args...> <nparams> <params...>`, and the output line last.
- Units are the annotation's name (`Price`, `Volume`, `Notional`, `Ratio`, `Bool`, `Time`, `Duration`) or, for a derived unit, its algebraic name (`price/volume`). The engine doesn't interpret them; `InputSpec::unit()` and `OutputSpec::unit()` return them as text.
- **Fingerprint:** `Program::fingerprint()` is FNV-1a 64 over the normalised lines, leaving out the header, comments, `writer` and `signal`. Saving the same signal again, even from a newer Weir, gives the same fingerprint.

### Versions

The engine reads a closed range of IR versions, IR 1 to 7, and refuses anything outside it with a message naming both. `save()` always writes IR 7. Files of IR 1 to 6 (the text Python's ctypes binding sends the engine) still load, but they carry no names, units or timestamp declarations: their inputs are called `x0`, `x1`, ..., their outputs `y0`, `y1`, ..., and timestamps are only checked if you mark them with `Program::with_time_inputs`. Prefer IR 7 files.

Any change to the bits an existing op produces either gets a new op name or raises the minimum version, so an old file never runs differently. The golden files in [`tests/golden/`](../tests/golden/), saved programs of every version with their expected output bits, are written once and never regenerated; `cargo test` checks them, so a silent change fails CI.
