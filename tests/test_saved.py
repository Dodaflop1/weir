"""Saved programs (design 0006, phase 2): ``signal.save(path)`` writes IR 7,
which Rust loads with ``weir_signals::Program::load`` and runs with no Python.

The parity tests save random programs (from the property-test generators),
run them through the ``weir-run`` example binary, which loads the file through
the public Rust API and feeds every tick through ``Stream::update_into`` (or
the whole columns through ``Program::backtest``), and require the output to
equal Python's backtest and live runs bit for bit. That checks the saved file,
the loader, the public tick path and backtest == live in one test.

``weir-run`` is built with cargo on first use; the tests skip when there is no
checkout to build it from (e.g. against an installed wheel) and ``WEIR_RUN``
does not point at a built binary.
"""

import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "python"))

import weir  # noqa: E402
from weir import (Bool, Category, Orders, Price, Ratio, Time, WeirError, cs_demean, ema, hour, lag,  # noqa: E402
                  minutes, rolling_mean, rolling_std, session_open, signal, strategy, units)
from weir.compiler import SAVED_IR_VERSION, CS_OPS  # noqa: E402

from test_guarantees import (N_PROGRAMS, TRANSCENDENTAL, gen_num, random_data, random_signal,  # noqa: E402
                             random_tick_data, random_ticked_signal, same)
from test_orders import ohlc, random_strategy  # noqa: E402

HAS_RUST = weir.engine() == "rust"
_WEIR_RUN = []


def weir_run_path():
    """The `weir-run` binary: $WEIR_RUN, else built from this checkout with cargo, else None."""
    if _WEIR_RUN:
        return _WEIR_RUN[0]
    path = os.environ.get("WEIR_RUN")
    if not path and os.path.exists(os.path.join(ROOT, "Cargo.toml")) and os.path.isdir(os.path.join(ROOT, "scripts")):
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        try:
            import build_engine
        finally:
            sys.path.pop(0)
        cargo = build_engine.find_cargo()
        if cargo is not None:
            target = build_engine.target_dir()
            subprocess.run([cargo, "build", "--release", "--locked", "--package", "weir-signals",
                            "--example", "weir-run"], cwd=ROOT, check=True,
                           env=dict(os.environ, CARGO_TARGET_DIR=target), capture_output=True)
            exe = "weir-run.exe" if sys.platform == "win32" else "weir-run"
            path = os.path.join(target, "release", "examples", exe)
    _WEIR_RUN.append(path if path and os.path.exists(path) else None)
    return _WEIR_RUN[0]


def write_columns(path, arrays) -> None:
    """The `weircols` format weir-run reads: magic, column and row counts, then each column."""
    T = len(arrays[0]) if arrays else 0
    with open(path, "wb") as f:
        f.write(b"weircols" + struct.pack("<QQ", len(arrays), T))
        for a in arrays:
            f.write(np.ascontiguousarray(a, dtype="<f8").tobytes())


def run(program_path, arrays=None, *flags, check=True):
    """weir-run's output as an (n_outputs, T) array, or the CompletedProcess if not `check`."""
    args = [weir_run_path(), *flags, program_path]
    if arrays is not None:
        data = program_path + ".cols"
        write_columns(data, arrays)
        args.append(data)
    res = subprocess.run(args, capture_output=True, text=True)
    if not check:
        return res
    if res.returncode != 0:
        raise AssertionError(f"weir-run failed ({res.returncode}): {res.stderr}")
    rows = [line.split() for line in res.stdout.splitlines()]
    bits = np.array([[int(h, 16) for h in r] for r in rows], dtype=np.uint64)
    T = len(arrays[0]) if arrays else 0
    return bits.view(np.float64).reshape(T, -1).T if T else np.empty((0, 0))


def random_time_signal(seed):
    """Random programs over a timestamp: time windows and elapsed time, no calendar fields."""
    def prog(t: Time, x: Ratio):
        rng = random.Random(seed)
        return gen_num(rng, [x, (t - lag(t, 1)) / minutes(10)], rng.randint(3, 6), t)

    return weir.Signal(prog, name=f"saved_time_{seed}")


def random_times(seed, T):
    rng = np.random.default_rng(seed)
    steps = rng.choice([0, 1_000_000, 30_000_000, 600_000_000, 7_200_000_000], size=T)
    return (np.int64(1_700_000_000_000_000) + np.cumsum(steps)).astype("datetime64[us]")


class _Saved(unittest.TestCase):
    def setUp(self):
        if weir_run_path() is None:
            self.skipTest("weir-run is not built and there is no checkout to build it from")
        self.tmp = tempfile.mkdtemp(prefix="weir-saved-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def save(self, sig, name=None) -> str:
        path = os.path.join(self.tmp, (name or sig.name) + ".weir-ir")
        sig.save(path)
        return path


class Parity(_Saved):
    """Saved in Python, loaded in Rust, run on the same data: the same bits."""

    def check(self, sig, data, *, ir_text=False):
        """Run `sig` on `data` in weir-run (tick by tick and as a backtest) and in
        Python; returns the number of comparisons made."""
        arrays, _ = sig._columns(data, {})
        if ir_text:  # an older IR version, as Python's ctypes binding sends it
            path = os.path.join(self.tmp, sig.name + ".old.weir-ir")
            with open(path, "w", newline="\n") as f:
                f.write(sig.ir.to_text())
        else:
            path = self.save(sig)
        live = run(path, arrays)
        batch = run(path, arrays, "--backtest")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="fixed-point overflow:", category=RuntimeWarning)
            engines = [None] + ([weir.engine_rust] if HAS_RUST else [])
            refs = []
            for engine in engines:
                program = sig._program(engine)
                refs.append(("backtest", engine, program.batch(arrays)))
                refs.append(("live", engine, program.stream().feed(arrays)))
        k = len(sig.ir.outputs)
        self.assertEqual(live.shape, (k, len(arrays[0])) if len(arrays[0]) else (0, 0))
        self.assertTrue(same(live, batch) or len(arrays[0]) == 0, sig.name)
        transcendental = any(n.op in TRANSCENDENTAL for n in sig.ir.walk())
        n = 0
        for what, engine, ref in refs:
            if engine is None and transcendental:
                continue  # libm's log / exp / pow may differ from Python's by an ulp
            if len(arrays[0]) == 0:
                continue
            with self.subTest(program=sig.name, against=what, engine=getattr(engine, "__name__", "python")):
                self.assertTrue(same(live, ref), f"\n{sig.explain()}")
                n += 1
        return n

    def test_random_signals(self):
        checked = 0
        for seed in range(N_PROGRAMS):
            sig = random_signal(seed)
            a, b, c = random_data(seed + 70_000)
            checked += self.check(sig, {"a": a, "b": b, "c": c})
        self.assertGreater(checked, N_PROGRAMS)

    def test_random_ticked_signals(self):
        for seed in range(max(1, N_PROGRAMS // 3)):
            sig = random_ticked_signal(seed)
            a, b, c = random_tick_data(seed + 70_000, sig.inputs[0][1].tick)
            self.check(sig, {"a": a, "b": b, "c": c})

    def test_random_time_signals(self):
        """Timestamp inputs are declared in the file, so no `with_time_inputs` call is needed."""
        for seed in range(max(1, N_PROGRAMS // 3)):
            sig = random_time_signal(seed)
            T = [0, 1, 9, 150, 400][seed % 5]
            x = np.random.default_rng(seed).normal(0, 1, T)
            x[np.random.default_rng(seed + 1).random(T) < 0.05] = np.nan
            self.check(sig, {"t": random_times(seed, T), "x": x})

    def test_random_strategies(self):
        """A strategy saves like a signal; Rust gets the broker's per-bar outputs."""
        for seed in range(12):
            s = random_strategy(seed)
            self.assertGreater(self.check(s, ohlc(T=600, seed=300 + seed, nan_rate=0.01 * (seed % 3))), 0)

    def test_live_signal_updates(self):
        """The per-tick `update` of `LiveSignal`, as a user calls it, gives weir-run's bits too."""
        for seed in range(6):
            sig = random_signal(seed)
            a, b, c = random_data(seed + 71_000, 150)
            out = run(self.save(sig), [a, b, c])
            for engine in ["python"] + (["rust"] if HAS_RUST else []):
                live = sig.live(engine=engine)
                rows = [live.update(x, y, z) for x, y, z in zip(a, b, c)]
                got = np.array([list(r.values()) if isinstance(r, dict) else [r] for r in rows]).T
                if engine == "python" and any(n.op in TRANSCENDENTAL for n in sig.ir.walk()):
                    continue
                self.assertTrue(same(got, out), f"{sig.name} on {engine}")

    def test_older_ir_versions_still_load(self):
        """IR 4 and 5 text (what `ir.to_text()` writes for the ctypes binding) runs in weir-run too."""
        for seed in range(max(1, N_PROGRAMS // 10)):
            sig = random_signal(seed)
            a, b, c = random_data(seed + 72_000)
            self.check(sig, {"a": a, "b": b, "c": c}, ir_text=True)
        sig = random_ticked_signal(1)
        self.assertTrue(sig.ir.to_text().startswith("weir-ir 5"))
        a, b, c = random_tick_data(9, sig.inputs[0][1].tick)
        self.check(sig, {"a": a, "b": b, "c": c}, ir_text=True)


def describe(path) -> list[str]:
    res = subprocess.run([weir_run_path(), "--describe", path], capture_output=True, text=True, check=True)
    return res.stdout.splitlines()


class Format(_Saved):
    def test_declarations_match_the_signal(self):
        cents = Price(tick="0.01")

        @signal
        def quoted(bid: cents, ask: cents, t: Time, size: weir.Volume) -> {"mid": Price, "wide": Bool}:
            spread = weir.as_float(ask - bid)
            return {"mid": weir.as_float(bid + ask) / 2.0,
                    "wide": spread > rolling_mean(spread, "5min", t=t) * (size / size)}

        path = self.save(quoted)
        lines = describe(path)
        self.assertEqual(lines[0], f"ir {SAVED_IR_VERSION}")
        self.assertEqual(lines[2:], ["signal quoted", f"writer weir-signals {weir.__version__}",
                                     "input 0 bid Price tick=1/100", "input 1 ask Price tick=1/100",
                                     "input 2 t Time time", "input 3 size Volume",
                                     "output 0 mid Price", "output 1 wide Bool"])

    def test_saving_again_gives_the_same_text_and_fingerprint(self):
        for seed in range(0, max(3, N_PROGRAMS // 10)):
            sig = random_signal(seed)
            text = sig.saved_ir()
            self.assertEqual(random_signal(seed).saved_ir(), text)
            path = self.save(sig)
            with open(path, encoding="utf-8") as f:
                self.assertEqual(f.read(), text)
            names = [n for n, _ in sig.inputs]
            outs = sig.output_names or ["value"]
            lines = describe(path)
            self.assertEqual([ln.split()[2] for ln in lines if ln.startswith("input ")], names)
            self.assertEqual([ln.split()[2] for ln in lines if ln.startswith("output ")], outs)
            # a newer writer, comments and spacing don't change the fingerprint
            other = os.path.join(self.tmp, "other.weir-ir")
            with open(other, "w", newline="\n") as f:
                f.write(text.replace(f"writer weir-signals {weir.__version__}", "writer weir-signals 99.0")
                        .replace("\nnodes", "\n# a comment\nnodes").replace(" 1 ", "  1 "))
            self.assertEqual(describe(other)[1], lines[1])

    def test_file_is_utf8_with_unix_newlines(self):
        @signal
        def odd(x: Ratio) -> Ratio:
            return x * 2.0

        odd.name = "odd name\twith spaces"
        path = os.path.join(self.tmp, "odd.weir-ir")
        odd.save(path)
        with open(path, "rb") as f:
            raw = f.read()
        self.assertNotIn(b"\r", raw)
        self.assertIn(b"\nsignal odd_name_with_spaces\n", raw)
        self.assertEqual(describe(path)[2], "signal odd_name_with_spaces")

    def test_engine_reads_the_saved_version(self):
        out = subprocess.run([weir_run_path(), "--version"], capture_output=True, text=True, check=True).stdout
        self.assertIn(f"reads IR 1 to {SAVED_IR_VERSION}", out)

    def test_weir_run_reports_errors(self):
        @signal
        def m(x: Price, t: Time) -> Price:
            return rolling_mean(x, "1min", t=t)

        path = self.save(m)
        bad = run(path, [np.array([1.0, 2.0]), np.array([5e6, 4e6])], check=False)
        self.assertEqual(bad.returncode, 3)
        self.assertIn("tick 1", bad.stderr)
        self.assertIn("went backwards", bad.stderr)
        wrong = run(path, [np.array([1.0, 2.0])], check=False)
        self.assertEqual(wrong.returncode, 3)
        with open(path, "a") as f:
            f.write("garbage\n")
        broken = run(path, [np.array([1.0]), np.array([1.0])], check=False)
        self.assertEqual(broken.returncode, 2)
        self.assertIn("unexpected line", broken.stderr)
        derived = os.path.join(self.tmp, "derived.weir-ir")
        with open(derived, "w") as f:
            f.write("weir-ir 7\ninput 0 t Time time\nderived hour UTC 0\noutput 0 value Ratio\n"
                    "inputs 2\nnodes 1\ninput 0 1 1.0\noutput 0\n")
        res = subprocess.run([weir_run_path(), "--describe", derived], capture_output=True, text=True)
        self.assertEqual(res.returncode, 2)
        self.assertIn("calendar field `hour`", res.stderr)


class Refusals(unittest.TestCase):
    """D3 and panels: `save` refuses what the Rust engine can't run, with a
    compile-style error naming it. These need no Rust."""

    def refused(self, sig, code) -> WeirError:
        with self.assertRaises(WeirError) as cm:
            sig.saved_ir()
        self.assertEqual(cm.exception.codes, [code])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "x.weir-ir")
            with self.assertRaises(WeirError):
                sig.save(path)
            self.assertFalse(os.path.exists(path))  # nothing half-written
        return cm.exception

    def test_calendar_fields_are_refused_by_name(self):
        @signal
        def by_hour(t: Time, x: Ratio) -> Ratio:
            return x * hour(t, "America/New_York")

        err = self.refused(by_hour, "W0501")
        self.assertIn("calendar field `hour(t, 'America/New_York')`", str(err))
        loc = err.diagnostics[0].loc
        self.assertEqual(os.path.basename(loc.filename), "test_saved.py")

        @signal
        def opening(t: Time, x: Ratio) -> Bool:
            return session_open(t, "09:30", "America/New_York") & (x > 0.0)

        self.assertIn("`session_open` / `session_close`", str(self.refused(opening, "W0501")))
        self.assertIn("calendar fields", weir.explain_error("W0501"))
        self.assertIn("phase 3 of design 0004", weir.explain_error("W0502"))

    def test_panel_programs_are_refused(self):
        @signal
        def demeaned(x: Ratio) -> Ratio:
            return cs_demean(x)

        err = self.refused(demeaned, "W0502")
        self.assertIn("`cs_demean`", str(err))
        self.assertTrue(any(n.op in CS_OPS for n in demeaned.ir.walk()))

        @signal
        def by_sector(x: Ratio, sector: Category) -> Ratio:
            return cs_demean(x, by=sector)

        self.refused(by_sector, "W0502")

    def test_ordinary_signals_and_strategies_save(self):
        @signal
        def z(close: Price) -> Ratio:
            return (close - rolling_mean(close, 20)) / rolling_std(close, 20)

        @strategy(size=units(1))
        def s(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=weir.where(close > ema(close, 5), 1.0, 0.0))

        self.assertTrue(z.saved_ir().startswith("weir-ir 7\n"))
        text = s.saved_ir()
        self.assertIn("\noutput 0 position Volume\n", text)
        self.assertIn("\nbroker ", text)


if __name__ == "__main__":
    unittest.main()
