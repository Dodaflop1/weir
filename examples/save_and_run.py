"""Save a signal in Python, then run the saved file from Rust with no Python.

1. Compile a signal in Python and save it with `signal.save(path)`.
2. Write a day of synthetic data in the column format `weir-run` reads.
3. If `cargo` is on this machine, build the `weir-run` example binary (it uses
   `weir_signals::Program::load`, the public Rust API), run the saved file on
   the data, and check that every output matches Python's backtest bit for bit.
   Without `cargo`, print the commands to run instead.

Run it from a checkout with `python examples/save_and_run.py`. The files go to a
temporary directory that is removed at the end; pass a directory,
`python examples/save_and_run.py out/`, to keep them there instead. See
docs/rust.md for the file format and the Rust API.
"""
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

from weir import Price, Ratio, Time, rolling_mean, rolling_std, signal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@signal
def mean_rev(close: Price, t: Time) -> Ratio:
    """Distance from a 20-tick mean, in units of the last 10 minutes' volatility."""
    return (close - rolling_mean(close, 20)) / rolling_std(close, "10min", t=t)


def make_data(n=2_000, seed=3):
    """Irregular ticks: 1 to 60 seconds apart, with a random-walk price."""
    rng = np.random.default_rng(seed)
    t = np.datetime64("2024-03-01T14:30:00", "us") + np.cumsum(rng.integers(1, 61, n)).astype("timedelta64[s]")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 2e-4, n)))
    return close, t


def write_columns(path, arrays):
    """The `weircols` format: magic, column and row counts, then each column as little-endian f64."""
    with open(path, "wb") as f:
        f.write(b"weircols" + struct.pack("<QQ", len(arrays), len(arrays[0])))
        for a in arrays:
            f.write(np.ascontiguousarray(a, dtype="<f8").tobytes())


def find_cargo():
    return shutil.which("cargo") or shutil.which("cargo", path=os.path.expanduser(os.path.join("~", ".cargo", "bin")))


def build_weir_run(cargo):
    """Build `weir-run` from this checkout; return its path."""
    target = os.environ.get("CARGO_TARGET_DIR") or os.path.join(ROOT, "target")
    subprocess.run([cargo, "build", "--release", "--locked", "--package", "weir-signals", "--example", "weir-run"],
                   cwd=ROOT, check=True, capture_output=True, env=dict(os.environ, CARGO_TARGET_DIR=target))
    return os.path.join(target, "release", "examples", "weir-run.exe" if sys.platform == "win32" else "weir-run")


def main():
    close, t = make_data()
    python_out = mean_rev.backtest(close=close, t=t)

    keep = sys.argv[1] if len(sys.argv) > 1 else None
    if keep:
        os.makedirs(keep, exist_ok=True)
    tmp = keep or tempfile.mkdtemp(prefix="weir-example-")
    try:
        program = os.path.join(tmp, "mean_rev.weir-ir")
        mean_rev.save(program)
        print(f"saved {os.path.basename(program)}:")
        print("".join("    " + line + "\n" for line in open(program).read().splitlines()[:6]) + "    ...")

        # Inputs go in the order the file declares them (close, then t). Timestamps are
        # integer microseconds since the Unix epoch, held in f64.
        data = os.path.join(tmp, "data.cols")
        write_columns(data, [close, t.astype(np.int64).astype(np.float64)])

        cargo = find_cargo()
        if cargo is None or not os.path.exists(os.path.join(ROOT, "Cargo.toml")):
            where = keep or "DIR"
            print("\ncargo or the Rust sources are not available, so the Rust part is skipped.")
            if not keep:
                print("Run `python examples/save_and_run.py DIR` to keep the files, then,")
            print("from a checkout with a Rust toolchain (https://rustup.rs), run:")
            print("    cargo build --release --example weir-run")
            print(f"    target/release/examples/weir-run --describe {os.path.join(where, 'mean_rev.weir-ir')}")
            print(f"    target/release/examples/weir-run {os.path.join(where, 'mean_rev.weir-ir')} "
                  f"{os.path.join(where, 'data.cols')}")
            return

        print("\nbuilding weir-run with cargo ...")
        weir_run = build_weir_run(cargo)
        describe = subprocess.run([weir_run, "--describe", program], capture_output=True, text=True, check=True)
        print("$ weir-run --describe mean_rev.weir-ir")
        print("".join("    " + line + "\n" for line in describe.stdout.splitlines()), end="")

        run = subprocess.run([weir_run, program, data], capture_output=True, text=True, check=True)
        # One line per tick, each output's f64 bits as 16 hex digits.
        bits = np.array([int(line.split()[0], 16) for line in run.stdout.splitlines()], dtype=np.uint64)
        rust_out = bits.view(np.float64)

        same = np.array_equal(python_out.view(np.uint64), rust_out.view(np.uint64))
        print(f"\n{len(rust_out):,} ticks; last 3 values")
        print(f"    Python backtest: {np.round(python_out[-3:], 6)}")
        print(f"    Rust weir-run:   {np.round(rust_out[-3:], 6)}")
        print(f"identical bits: {same}")
        if not same:
            sys.exit("weir-run's output differs from Python's backtest")
    finally:
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
