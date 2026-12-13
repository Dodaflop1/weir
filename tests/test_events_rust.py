"""Event inputs in the Rust engine and the IR (design 0023, phase 3: IR 17).

`engine="auto"` runs a program with an event input on the Rust engine, and
`save()` writes it as IR 17. This file checks, on top of `test_events.py` and
`test_events_live.py` (whose backtests and live runs now go through Rust, and
whose planted bugs stay in the Python reference engine):

- Rust == Python, bit for bit (any NaN matching any NaN), on
  `test_events.random_program`'s random programs and random event tables, on
  one instrument and on panels with per-instrument and global inputs;
- live on both engines alike: the same outputs, the same event logs and the
  same snapshot bytes, with late events, restarts and listings, and each
  engine restoring the other's snapshots;
- the saved form: IR 17, the lines phase 2's `events_text()` fingerprinted
  (so its snapshots restore), a `t <input>` for a signal with several `Time`
  inputs, and a saved file running in Rust as the signal does;
- the golden files `tests/golden/v17_events*`, written once from
  `events_golden_program.py` by the Python engine: still described by it, and
  reproduced by both engines;
- the queue: more events between two rows than the Rust engine's 64 reserved,
  and the same error messages from both engines for rejected pushes and rows;
- compatibility: every digest of `events_rust_compat.py`, recorded on main
  before any change, is unchanged.

The Rust engine's own tests (`engine/src/events_tests.rs`, `engine/tests/`)
plant the bugs only Rust can hold (a global input stepped once per lane, the
queue left out of a snapshot), check the goldens, the tick path's allocations,
and fuzz pushes against updates (`engine/fuzz/fuzz_targets/events.rs`)."""

import contextlib
import json
import os
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

os.environ["NO_COLOR"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import Ratio, Time, WeirWarning, hours, lag, load_state, signal  # noqa: E402
from weir import compiler  # noqa: E402
from weir import events as wev  # noqa: E402
from weir.events import Events  # noqa: E402
from weir.snapshot import fingerprint  # noqa: E402

from test_events import H, T0, panel_program, random_case, random_events, random_panel, same  # noqa: E402

RUST = weir.engine() == "rust"
N = int(os.environ.get("WEIR_EVENTS_N", "150"))
needs_rust = unittest.skipUnless(RUST, "the Rust engine isn't built")


def quiet(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return fn(*args, **kw)


def mat(res) -> np.ndarray:
    return np.asarray(res, dtype=np.float64)


@contextlib.contextmanager
def on_python():
    """Everything inside runs on the Python reference engine, whatever ``engine=`` says."""
    with mock.patch.object(compiler, "_engine", lambda engine=None, ir=None: None):
        yield


def panel_case(seed):
    """A random panel program (per-instrument or global input), panel and table (``events_rust_compat``'s)."""
    scope = "global" if seed % 2 else "instrument"
    sig = panel_program(seed, scope)
    bar = sig.ir.events[0].decl.bar
    df, names = random_panel(seed + 300, bar)
    rng = np.random.default_rng(seed + 700)
    t = np.unique(df.index.get_level_values(0).to_numpy().astype("datetime64[us]").astype(np.int64)
                  ).astype(np.float64)
    ev = random_events(rng, t, bar, period=sig.ir.events[0].decl.period)
    if scope == "instrument":
        ev["instrument"] = [names[int(i)] for i in rng.integers(0, len(names), len(ev))]
    return sig, df, names, ev


@needs_rust
class RustEqualsPython(unittest.TestCase):
    def test_one_instrument(self):
        for seed in range(N):
            sig, t, x, ev = random_case(seed)
            py = quiet(sig.backtest, t=t, x=x, ev=ev, engine="python")
            rust = quiet(sig.backtest, t=t, x=x, ev=ev, engine="rust")
            with self.subTest(seed=seed):
                self.assertTrue(same(mat(py), mat(rust)))

    def test_panels(self):
        for seed in range(max(20, N // 3)):
            sig, df, _, ev = panel_case(seed)
            py = quiet(sig.backtest, df, ev=ev, engine="python")
            rust = quiet(sig.backtest, df, ev=ev, engine="rust")
            with self.subTest(seed=seed, scope=sig.ir.events[0].decl.scope):
                self.assertTrue(same(mat(py), mat(rust)))

    def test_auto_runs_rust(self):
        sig, t, x, ev = random_case(3)
        self.assertEqual(type(sig._program(compiler._engine(None, sig.ir))).__name__, "RustProgram")
        self.assertTrue(same(mat(quiet(sig.backtest, t=t, x=x, ev=ev)),
                             mat(quiet(sig.backtest, t=t, x=x, ev=ev, engine="rust"))))


@needs_rust
class LiveOnBothEngines(unittest.TestCase):
    """The same live run on each engine: outputs, event logs, late events and snapshot bytes alike."""

    def run_both(self, drive, make, **kw):
        """``drive(*make(), **kw)`` on each engine (``make`` builds fresh arguments, generators included)."""
        with on_python():
            py = quiet(drive, *make(), **kw)
        rust = quiet(drive, *make(), **kw)
        return py, rust

    def test_single_instrument_with_late_events_and_restarts(self):
        from test_events_live import drive, live_case
        for seed in range(max(12, N // 6)):
            def args(seed=seed):
                sig, t, x, ev, rng = live_case(seed)
                return sig, t, x, ev, rng
            split = int(np.random.default_rng(seed).integers(1, 30))
            (gp, lp, livep), (gr, lr, liver) = self.run_both(drive, args, late_p=0.3, open_p=0.15, split=split)
            with self.subTest(seed=seed):
                self.assertTrue(same(gp, gr))
                self.assertEqual(len(lp), len(lr))
                for (logp, evp), (logr, evr) in zip(lp, lr):
                    pd.testing.assert_frame_equal(logp, logr)
                    pd.testing.assert_frame_equal(evp, evr)
                self.assertEqual(livep.state_bytes(), liver.state_bytes())
                late = lambda live: [(e.seq, None if e.e != e.e else e.e) for e in live.late_events]  # noqa: E731
                self.assertEqual(late(livep), late(liver))

    def test_panels_with_listings_and_global_inputs(self):
        from test_events_live import Clock, Pushes, drive_panel  # noqa: F401
        for seed in range(max(8, N // 10)):
            for scope in ("instrument", "global"):
                def args(seed=seed, scope=scope):
                    sig = panel_program(seed, scope)
                    bar = sig.ir.events[0].decl.bar
                    df, names = random_panel(seed + 7, bar)
                    rng = np.random.default_rng(seed)
                    grid = np.unique(df.index.get_level_values(0).to_numpy().astype("datetime64[us]")
                                     .astype(np.int64).astype(float))
                    ev = random_events(rng, grid, bar, period=sig.ir.events[0].decl.period)
                    if scope == "instrument":
                        ev["instrument"] = rng.choice(names, len(ev)) if len(ev) else []
                    return sig, df, names, ev, np.random.default_rng(seed), 0.3, len(grid) // 2
                (gp, lp, livep), (gr, lr, liver) = self.run_both(drive_panel, args, open_p=0.15)
                with self.subTest(seed=seed, scope=scope):
                    self.assertEqual(gp.keys(), gr.keys())
                    self.assertTrue(all(same(gp[k], gr[k]) for k in gp))
                    for (logp, evp), (logr, evr) in zip(lp, lr):
                        pd.testing.assert_frame_equal(evp, evr)
                    self.assertEqual(livep.state_bytes(), liver.state_bytes())

    def test_each_engine_restores_the_others_snapshots(self):
        from test_events_live import drive, live_case
        for seed in range(8):
            sig, t, x, ev, rng = live_case(seed)
            with on_python():
                _, _, livep = quiet(drive, sig, t[:len(t) // 2], x[:len(x) // 2], ev, rng, late_p=0.3)
            snap = livep.state_bytes()
            for engine in ("python", "rust"):
                restored = load_state(sig, snap, engine=engine)
                self.assertEqual(restored.state_bytes(), snap, (seed, engine))

    def test_more_events_between_two_rows_than_the_queue_reserves(self):
        @signal
        def s(t: Time, x: Ratio, ev: Events(v=Ratio, bar="1h")) -> {"n": Ratio, "l": Ratio}:
            return {"n": ev.new_count, "l": lag(ev.v, 150)}
        outs = []
        for engine in ("python", "rust"):
            live = s.live(engine=engine, clock=lambda: 4e9)
            for i in range(200):
                live.event("ev", known_at=int(T0 + i), v=float(i))
            outs.append(live.update(t=T0, x=0.0))
        self.assertEqual(outs[0], outs[1])
        self.assertEqual(outs[1]["n"], 200.0)
        self.assertEqual(outs[1]["l"], 49.0)


@needs_rust
class Errors(unittest.TestCase):
    """A rejected push or row: the same exception from both engines, and nothing changes."""

    @staticmethod
    def sig():
        @signal
        def s(t: Time, x: Ratio, ev: Events(v=Ratio, bar="1h", period=True, revision=True, vintage="pit")) -> Ratio:
            return ev.latest(ev.v)
        return s

    def messages(self, act):
        got = []
        for engine in ("python", "rust"):
            live = self.sig().live(engine=engine, clock=lambda: 4e9)
            live.update(t=T0, x=0.0)
            live.event("ev", known_at=int(T0 + 10), v=1.0, period=int(T0 - H), revision=2)
            before = live.state_bytes()
            with self.assertRaises(Exception) as cm:
                act(live)
            self.assertEqual(live.state_bytes(), before, engine)
            got.append((type(cm.exception), str(cm.exception)))
        self.assertEqual(got[0], got[1])
        return got[0][1]

    def test_known_at_going_back(self):
        self.assertIn("went back", self.messages(
            lambda live: live.event("ev", known_at=int(T0 + 5), v=1.0, period=int(T0 - H), revision=3)))

    def test_a_revision_going_down(self):
        self.assertIn("goes down", self.messages(
            lambda live: live.event("ev", known_at=int(T0 + 20), v=1.0, period=int(T0 - H), revision=1)))

    def test_a_row_closer_than_the_bar(self):
        self.assertIn("closer than", self.messages(lambda live: live.update(t=T0 + H - 1, x=0.0)))


class Saved(unittest.TestCase):
    def test_ir_17_keeps_phase_2s_fingerprint(self):
        for seed in range(30):
            sig = random_case(seed)[0]
            text = sig.ir.to_text()
            self.assertTrue(text.startswith("weir-ir 17\n"), seed)
            self.assertEqual(text.split("\n", 1)[1], sig.ir.events_text().split("\n", 1)[1])
            self.assertEqual(fingerprint(sig.program_text()), fingerprint(sig.ir.events_text()))
            self.assertTrue(sig.saved_ir().startswith("weir-ir 17\n"))

    @needs_rust
    def test_a_saved_file_runs_in_rust_as_the_signal_does(self):
        from weir import engine_rust
        for seed in range(20):
            sig, t, x, ev = random_case(seed)
            want = mat(quiet(sig.backtest, t=t, x=x, ev=ev, engine="python")).reshape(len(t), -1).T
            prog = engine_rust.RustProgram(sig.ir, sig.saved_ir())
            table = wev.prepare(sig.event_inputs[0][1], ev, single=True)
            got = quiet(prog.batch, [np.asarray(t, dtype=np.float64), np.asarray(x, dtype=np.float64)],
                        [("global", table)])
            self.assertTrue(same(got, want), seed)

    def test_several_time_inputs_name_the_one_joined(self):
        @signal
        def s(t: Time, u: Time, x: Ratio, ev: Events(v=Ratio, bar="1h", t="u")) -> Ratio:
            return ev.v + (t - u) / hours(1) * 0.0
        self.assertIn("fields 1 t 1\n", s.saved_ir())
        n = 6
        t = T0 + H * np.arange(n)
        ev = pd.DataFrame({"known_at": T0 + H * np.arange(n) + 1.0, "v": np.arange(n, dtype=float)})
        outs = [mat(quiet(s.backtest, t=t - 7 * H, u=t, x=np.zeros(n), ev=ev, engine=e))
                for e in (["python", "rust"] if RUST else ["python"])]
        self.assertTrue(all(same(o, outs[0]) for o in outs))
        self.assertEqual(outs[0][0], 0.0)  # the event 1 us after `u`'s row starts is visible at its end


class Goldens(unittest.TestCase):
    """``tests/golden/v17_events*`` (IR 17) were written once from ``events_golden_program`` by the Python engine:
    its programs and data still match them, and both engines reproduce them (``cargo test`` checks Rust alone)."""

    @staticmethod
    def lines(name):
        with open(os.path.join(HERE, "golden", name), encoding="utf-8") as f:
            return [ln for ln in f if not ln.startswith("#")]

    @staticmethod
    def unhex(v):
        return np.uint64(int(v, 16)).view(np.float64)

    def test_the_files_describe_the_programs(self):
        import events_golden_program as g
        strip = lambda text: [ln for ln in text.splitlines() if not ln.startswith(("#", "writer "))]  # noqa: E731
        for sig, name in ((g.v17_events, "v17_events"), (g.v17_events_panel, "v17_events_panel")):
            with open(os.path.join(HERE, "golden", name + ".weir-ir"), encoding="utf-8") as f:
                self.assertEqual(strip(f.read()), strip(sig.saved_ir()))
            self.assertTrue(sig.saved_ir().startswith("weir-ir 17\n"))
        t, x, eps, fund = g.single()
        fund_engine = fund.assign(mark=fund["mark"] * 4.0)
        self.assertEqual(self.lines("v17_events.events"), g.event_lines(g.v17_events, [eps, fund_engine]))
        df, peps, cpi = g.panel()
        lanes = {name: j for j, name in enumerate(g.NAMES)}
        self.assertEqual(self.lines("v17_events_panel.events"), g.event_lines(g.v17_events_panel, [peps, cpi], lanes))

    def test_one_instrument(self):
        import events_golden_program as g
        t, x, eps, fund = g.single()
        golden = self.lines("v17_events.golden")
        self.assertEqual(len(golden), len(t))
        for engine in (["python", "rust"] if RUST else ["python"]):
            out = mat(quiet(g.v17_events.backtest, t=t, x=x, eps=eps, fund=fund, engine=engine))
            for i, line in enumerate(golden):
                ins, outs = line.split("->")
                self.assertTrue(same([self.unhex(v) for v in ins.split()], [t[i], x[i]]), i)
                self.assertTrue(same([self.unhex(v) for v in outs.split()], out[i]), (engine, i))

    def test_panel(self):
        import events_golden_program as g
        df, peps, cpi = g.panel()
        golden = self.lines("v17_events_panel.panel-golden")
        lanes, rows = int(golden[0].split()[1]), int(golden[0].split()[3])
        self.assertEqual(lanes, len(g.NAMES))
        grid = sorted({int(ts.value // 1000) for ts in df.index.get_level_values(0)})
        self.assertEqual(rows, len(grid))
        want = {}
        for line in golden[1:]:
            at, rest = line.split(":")
            r, lane = map(int, at.split())
            want[(grid[r], g.NAMES[lane])] = [self.unhex(v) for v in rest.split("->")[1].split()]
        for engine in (["python", "rust"] if RUST else ["python"]):
            res = quiet(g.v17_events_panel.backtest, df, eps=peps, cpi=cpi, engine=engine)
            got = {(int(ts.value // 1000), name): list(v)
                   for (ts, name), v in zip(res.index, res.to_numpy(dtype=np.float64))}
            self.assertEqual(got.keys(), want.keys())
            self.assertTrue(all(same(got[k], want[k]) for k in want), engine)


class Compatibility(unittest.TestCase):
    """Every digest recorded on main before LUC-135 (``events_rust_compat.py``): the IR versions, texts,
    fingerprints, outputs, trades and snapshots of programs without event inputs, and the fingerprints, Python
    outputs and Python snapshots of programs with one, are unchanged.

    One allowance, for a program with an event input only: its default engine is Rust since phase 3, whose column
    schedule may give a NaN another sign bit where both operands of an addition are NaN (IEEE 754 leaves which NaN
    to the hardware, and the compiler's vectorised loop may take the other operand). Such an ``out`` digest may
    differ from the one recorded with the Python engine, provided the Python engine's own (``out_python``) is
    unchanged and the two engines agree as numbers, NaN matching NaN."""

    def test_every_digest_is_unchanged(self):
        import events_rust_compat as c
        with open(os.path.join(HERE, "fixtures", "events_rust_compat.json"), encoding="utf-8") as f:
            fixture = json.load(f)
        now = c.digests()
        self.assertEqual(set(now), set(fixture))
        cases = {name: (sig, t, x, ev) for name, sig, t, x, ev in c._event_cases()}
        panels = {name: (sig, df, ev) for name, sig, df, ev in c._event_panel_cases()}
        for name in sorted(fixture):
            want, got = dict(fixture[name]), dict(now[name])
            if name.startswith("events") and want.get("out") != got.get("out"):
                self.assertEqual(got["out_python"], want["out"], name)
                if name in cases:
                    sig, t, x, ev = cases[name]
                    a = quiet(sig.backtest, t=t, x=x, ev=ev, engine="python")
                    b = quiet(sig.backtest, t=t, x=x, ev=ev, engine="rust")
                else:
                    sig, df, ev = panels[name]
                    a, b = quiet(sig.backtest, df, ev=ev, engine="python"), quiet(sig.backtest, df, ev=ev,
                                                                                  engine="rust")
                self.assertTrue(same(mat(a), mat(b)), name)
                want.pop("out")
                got.pop("out")
            self.assertEqual(got, want, name)


if __name__ == "__main__":
    unittest.main()
