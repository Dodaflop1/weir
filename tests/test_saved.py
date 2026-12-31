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
from weir import (Bool, Category, Orders, Price, Ratio, Time, WeirError, cs_demean, cs_rank, cs_zscore,  # noqa: E402
                  ema, hour, lag, minutes, panel, rolling_mean, rolling_std, session_open, signal, strategy, units)
from weir.compiler import (ACCOUNT_IR_VERSION, ACCOUNT_RULES_IR_VERSION, CALENDAR_IR_VERSION, CORRECTED_IR_VERSION, CS_RESEARCH_IR_VERSION, DIVIDENDS_IR_VERSION,  # noqa: E402
                           COST_SERIES_IR_VERSION, CS_OPS, FUTURES_IR_VERSION, MANAGEMENT_IR_VERSION, OPERATORS_IR_VERSION,
                           PERCENT_COSTS_IR_VERSION, SAVED_IR_VERSION, SCALING_IR_VERSION, STRESSED_IR_VERSION)
from weir.orders import Strategy, delist_flags  # noqa: E402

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


def write_panel(path, presence, grids) -> None:
    """The `weirpanl` format `weir-run --panel` reads: magic, column, lane and
    row counts, the presence mask, then each input, all lane-major."""
    T, N = presence.shape
    with open(path, "wb") as f:
        f.write(b"weirpanl" + struct.pack("<QQQ", len(grids), N, T))
        f.write(np.ascontiguousarray(presence.T, dtype="<f8").tobytes())
        for g in grids:
            f.write(np.ascontiguousarray(np.asarray(g, dtype=np.float64).T, dtype="<f8").tobytes())


def run_panel(program_path, k, presence, grids, *flags):
    """weir-run --panel's output as a (k, T, N) array, NaN where absent."""
    data = program_path + ".panel"
    write_panel(data, presence, grids)
    res = subprocess.run([weir_run_path(), "--panel", *flags, program_path, data], capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(f"weir-run failed ({res.returncode}): {res.stderr}")
    lines = [ln.split() for ln in res.stdout.splitlines()]
    T, N = presence.shape
    out = np.full((k, T, N), np.nan)
    seen = np.zeros((T, N), dtype=bool)
    for ln in lines:
        r, lane = int(ln[0]), int(ln[1])
        out[:, r, lane] = np.array([int(h, 16) for h in ln[2:]], dtype=np.uint64).view(np.float64)
        seen[r, lane] = True
    assert (seen == presence).all(), "weir-run --panel must print exactly the present cells"
    return out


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
        # a saved file computes its calendar fields (IR 24): it takes the user's inputs alone
        user = arrays if ir_text else arrays[:len(arrays) - len(sig.ir.derived)]
        live = run(path, user)
        batch = run(path, user, "--backtest")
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

    def test_random_time_signals(self):
        """LUC-119: random programs whose leaves include calendar fields in several zones, saved as IR 24 and run
        by weir-run from the file alone, on irregular timestamps across DST changes, weekends and duplicates."""
        from test_time import irregular_times, random_time_signal
        checked = 0
        for seed in range(24):
            sig = random_time_signal(seed)
            T = [1, 7, 150, 400][seed % 4]
            x = np.random.default_rng(seed).normal(0, 1, T)
            x[np.random.default_rng(seed + 1).random(T) < 0.05] = np.nan
            self.assertEqual(sig.saved_ir().split("\n", 1)[0], f"weir-ir {CALENDAR_IR_VERSION}")
            checked += self.check(sig, {"t": irregular_times(T, seed), "x": x})
        self.assertGreater(checked, 40)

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

    def test_two_exit_strategies(self):
        """Design 0016: reversing strategies with a market-on-close save as IR 10, and weir-run gives Python's
        bits, the second exit slot included."""
        from test_two_exits import reversing_strategy, single_data
        two = 0
        for seed in range(12):
            s = reversing_strategy(seed, clock=False)
            if not s.ir.two_exits:
                continue
            self.assertTrue(s.saved_ir().startswith("weir-ir 10\n"))
            df = single_data(seed)
            self.assertGreater(self.check(s, df[[name for name, _ in s.inputs]]), 0)
            two += 1
        self.assertGreaterEqual(two, 6)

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


class PanelParity(_Saved):
    """Panel programs (design 0004, phase 3) saved in Python, run by weir-run
    on a panel through `PanelStream` and `Program::backtest_panel`: the same
    bits as Python's panel backtest on each engine."""

    def check(self, sig, df):
        long = panel.from_long(df, {})
        g = panel.grid(long)
        if any(name == Strategy.DELIST_INPUT for name, _ in sig.inputs):  # sleeves: the delisting flags
            long.src[Strategy.DELIST_INPUT] = delist_flags(g)
        arrays = []
        for name, ty in sig.inputs:
            if ty.is_time:
                arrays.append(long.us)
            elif ty.tick is not None:
                arrays.append(weir.ticks.tick_counts(np.asarray(long.src[name], dtype=float), ty.tick, name))
            else:
                arrays.append(np.asarray(long.src[name], dtype=float))
        grids = [panel.lay_out(g, a) for a in arrays]
        path = self.save(sig)
        k = len(sig.ir.outputs)
        live = run_panel(path, k, g.presence, grids)
        batch = run_panel(path, k, g.presence, grids, "--backtest")
        self.assertTrue(same(live, batch), sig.name)
        transcendental = any(n.op in TRANSCENDENTAL for n in sig.ir.walk())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for engine in [None] + ([weir.engine_rust] if HAS_RUST else []):
                if engine is None and transcendental:
                    continue  # libm's log / exp / pow may differ from Python's by an ulp
                ref = sig._program(engine).batch_panel(grids, g.presence, g.rows)
                with self.subTest(program=sig.name, engine=getattr(engine, "__name__", "python")):
                    self.assertTrue(same(live, ref), f"\n{sig.explain()}")

    def test_reversing_panel_strategies(self):
        """Design 0016: reversing panel strategies (IR 10), delistings included, in weir-run."""
        from test_two_exits import panel_data, reversing_strategy
        done, seed = 0, 0
        while done < 6:
            df = panel_data(seed)
            n = df.index.get_level_values(1).nunique()
            if n:
                s = reversing_strategy(seed, sleeves=n, capital=25_000.0 * n)
                self.assertTrue(s.saved_ir().startswith("weir-ir 10\n"))
                self.check(s, df)
                done += 1
            seed += 1

    def test_random_panel_programs(self):
        from test_cross_section import program_panel, random_panel_signal
        for seed in range(max(4, N_PROGRAMS // 8)):
            self.check(random_panel_signal(seed), program_panel(seed))

    def test_ticked_and_timed_panel_program(self):
        from test_panel import random_panel
        tick = Price(tick="0.25")

        @signal
        def mom(close: tick, t: Time, sector: Category):
            chg = close - lag(close, 1)
            return {"z": cs_zscore(chg, by=sector), "rank": cs_rank(close),
                    "smooth": rolling_mean(cs_zscore(chg), "3min", t=t)}

        df = random_panel(11, tick=0.25).rename(columns={"a": "close"})
        df["sector"] = np.random.default_rng(0).integers(0, 3, len(df)).astype(float)
        self.check(mom, df[["close", "sector"]])
        text = mom.saved_ir()
        self.assertIn("\ninputs 3\nlanes 1\nnodes ", text)
        self.assertIn("\ninput 2 sector Category\n", text)
        self.assertIn("input 2 sector Category", describe(self.save(mom)))


class PortfolioParity(_Saved):
    """Portfolios (design 0015, phase 2) saved as IR 9, run by weir-run on a
    panel through `PanelStream` and `Program::backtest_panel`: the same bits
    as the portfolio's panel backtest on each engine."""

    def test_random_portfolios(self):
        from test_portfolio import random_panel, random_portfolio
        from weir.clock import calendar_field
        from weir.orders import delist_flags
        checked = derived_seen = 0
        for seed in range(12):
            pf = random_portfolio(seed)
            df = random_panel(seed)
            if df.empty:
                continue
            long = panel.from_long(df, {})
            g = panel.grid(long)
            long.src[pf.DELIST_INPUT] = delist_flags(g)
            arrays = [long.us if ty.is_time else np.asarray(long.src[name], dtype=float) for name, ty in pf.inputs]
            # the saved file computes `weekday(t)` and the like itself (IR 24, LUC-119); the programs here are fed them
            fields = [calendar_field(f, key, arrays[src]) for f, key, src in pf.ir.derived]
            grids = [panel.lay_out(g, a) for a in arrays]
            fed = grids + [panel.lay_out(g, a) for a in fields]
            path = self.save(pf)
            with open(path, encoding="utf-8") as f:
                self.assertTrue(f.read().startswith(
                    f"weir-ir {27 if pf.absent == 'hold' else CALENDAR_IR_VERSION if pf.ir.derived else 9}\n"))
            derived_seen += bool(pf.ir.derived)
            k = len(pf.ir.outputs)
            live = run_panel(path, k, g.presence, grids)
            batch = run_panel(path, k, g.presence, grids, "--backtest")
            self.assertTrue(same(live, batch), pf.name)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                bars = pf.backtest(df).bars.to_numpy().T  # (k, long rows), on the default engine
                for engine in [None] + ([weir.engine_rust] if HAS_RUST else []):
                    ref = pf._program(engine).batch_panel(fed, g.presence, g.rows)
                    with self.subTest(seed=seed, engine=getattr(engine, "__name__", "python")):
                        self.assertTrue(same(live, ref))
            self.assertTrue(same(live[:, g.t, g.lane], bars))
            checked += 1
        self.assertGreaterEqual(checked, 5)
        self.assertGreaterEqual(derived_seen, 1)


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
        # IR 20 adds design 0040's operators, IR 21 percent costs (0039), IR 22 trade management (0036, phase 2),
        # IR 23 cost series (0039, phase 2), IR 24 calendar fields (LUC-119), IR 25 account rules (0037, phase 2)
        # and IR 26 futures chains (0038, phase 3), IR 27 the two corrections (LUC-176, LUC-178), IR 28 the broker's cash dividends and
        # back-adjusted prices (0020, phases 4 and 5);
        # IR 17 is design 0023's event inputs and IR 18 design 0020's adjusted prices (phase 2);
        # IR 29 is sizing, IR 30 the trade state and IR 31 scaling (0036, phases 3 to 5), IR 32
        # design 0024's cross-sectional operators, IR 33 the delay and the worst fill (0026, phase 2)
        self.assertIn(f"reads IR 1 to {STRESSED_IR_VERSION}\n", out)
        self.assertGreater(DIVIDENDS_IR_VERSION, CORRECTED_IR_VERSION)
        self.assertEqual(SCALING_IR_VERSION, 31)
        self.assertEqual(CS_RESEARCH_IR_VERSION, 32)
        self.assertEqual(STRESSED_IR_VERSION, 33)
        self.assertEqual(CORRECTED_IR_VERSION, 27)
        self.assertEqual(FUTURES_IR_VERSION, 26)
        self.assertEqual(CALENDAR_IR_VERSION, 24)
        self.assertEqual(COST_SERIES_IR_VERSION, 23)
        self.assertEqual(PERCENT_COSTS_IR_VERSION, 21)
        self.assertEqual(OPERATORS_IR_VERSION, 20)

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

    def test_calendar_fields_save(self):
        """LUC-119: calendar fields save as IR 24 (W0501 no longer names them), with the program's fingerprint."""
        @signal
        def by_hour(t: Time, x: Ratio) -> Ratio:
            return x * hour(t, "America/New_York")

        @signal
        def opening(t: Time, x: Ratio) -> Bool:
            return session_open(t, "09:30", "America/New_York") & (x > 0.0)

        for sig in (by_hour, opening):
            text = sig.saved_ir()
            self.assertEqual(text.split("\n", 1)[0], f"weir-ir {CALENDAR_IR_VERSION}")
            self.assertIn("zone 0 America/New_York ", text)
            self.assertEqual(weir.snapshot.fingerprint(text), sig._program(None).fingerprint)
        self.assertNotIn("calendar field", weir.explain_error("W0501").split("\n\n")[0])
        self.assertIn("No longer raised", weir.explain_error("W0502"))

    def test_panel_programs_save(self):
        """Phase 3 of design 0004: no more W0502."""
        @signal
        def demeaned(x: Ratio) -> Ratio:
            return cs_demean(x)

        @signal
        def by_sector(x: Ratio, sector: Category) -> Ratio:
            return cs_demean(x, by=sector)

        self.assertTrue(any(n.op in CS_OPS for n in demeaned.ir.walk()))
        for sig in (demeaned, by_sector):
            text = sig.saved_ir()
            self.assertTrue(text.startswith(f"weir-ir {SAVED_IR_VERSION}\n"))
            self.assertIn("\nlanes 1\n", text)
            self.assertIn("\ncs_demean 3 ", text)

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
