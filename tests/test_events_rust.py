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
- the saved form: IR 17 (or 19, 20 with their features), snapshots naming
  the saved text's fingerprint so that they move both ways between Python
  and a Rust process running the saved file, a `t <input>` for a signal with
  several `Time` inputs, and a saved file running in Rust as the signal does;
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
import platform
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


def hand_signal(scope="instrument"):
    @signal
    def s(t: Time, x: Ratio, ev: Events(v=Ratio, bar="1h", scope=scope)) -> {"v": Ratio, "lag": Ratio, "n": Ratio}:
        return {"v": ev.v + x, "lag": lag(ev.v, 1), "n": ev.new_count}
    return s


class Saved(unittest.TestCase):
    def test_snapshots_name_the_saved_text(self):
        """IR 17's lines are §5.2's; snapshots name the saved text's
        fingerprint, as every saved program's do, so they move between Python and a Rust process running the saved
        file."""
        for seed in range(30):
            sig = random_case(seed)[0]
            text = sig.ir.to_text()
            self.assertTrue(text.startswith("weir-ir 17\n"), seed)
            self.assertTrue(sig.saved_ir().startswith("weir-ir 17\n"))
            self.assertEqual(sig.program_text(), sig.saved_ir())
            self.assertEqual(sig._program(None).fingerprint, fingerprint(sig.saved_ir()))

    @needs_rust
    def test_python_snapshots_continue_in_a_rust_process_on_the_saved_file(self):
        """Warm up in Python (either engine), continue in Rust on `Program::load` of the saved file: one instrument
        and a panel, with events pending at the snapshot."""
        from weir import engine_rust
        for scope in ("instrument", "global"):
            s = hand_signal(scope)
            rust = engine_rust.RustProgram(s.ir, s.saved_ir())  # what a Rust process loads
            for engine in ("python", "rust"):
                live = s.live(engine=engine, clock=lambda: 4e9) if scope == "instrument" else \
                    s.live(universe=["A", "B"], engine=engine, clock=lambda: 4e9)
                for i in range(3):
                    live.event("ev", known_at=int(T0 + i * H + 10), v=float(i))
                rows = {"A": {"x": 1.0}, "B": {"x": 2.0}}
                if scope == "instrument":
                    live.update(t=T0, x=1.0)
                else:
                    live.update(t=T0, rows=rows)
                snap = live.state_bytes()
                if scope == "instrument":
                    stream = rust.restore(snap)
                    self.assertEqual(stream.snapshot(), snap)
                    got = stream.update_all([T0 + H, 1.0])
                    want = list(live.update(t=T0 + H, x=1.0).values())
                else:
                    stream = rust.restore_panel(snap)
                    self.assertEqual(stream.snapshot(), snap)
                    got = stream.update(np.array([[T0 + H, 1.0], [T0 + H, 2.0]]), np.array([True, True]))[0]
                    want = list(live.update(t=T0 + H, rows=rows)["A"].values())
                self.assertTrue(same(got, want), (scope, engine))

    @needs_rust
    def test_a_rust_process_snapshot_restores_through_load_state(self):
        """A Rust process running the saved file snapshots; `load_state` restores it on both engines."""
        from weir import engine_rust
        for scope in ("instrument", "global"):
            s = hand_signal(scope)
            rust = engine_rust.RustProgram(s.ir, s.saved_ir())
            nan = float("nan")
            if scope == "instrument":
                stream = rust.stream()
                for i in range(3):
                    stream.push_event(0, T0 + i * H + 10, [float(i), nan, nan, T0 + i * H + 10, nan])
                stream.update_all([T0, 1.0])
            else:
                stream = rust.panel_stream()
                for i in range(3):
                    stream.push_event(0, None, T0 + i * H + 10, [float(i), nan, nan, T0 + i * H + 10, nan])
                stream.update(np.array([[T0, 1.0], [T0, 2.0]]), np.array([True, True]))
            snap = stream.snapshot()
            if scope == "instrument":
                want = stream.update_all([T0 + H, 1.0])
            else:
                want = list(stream.update(np.array([[T0 + H, 1.0], [T0 + H, 2.0]]), np.array([True, True]))[0])
            for engine in ("python", "rust"):
                if scope == "instrument":
                    live = load_state(s, snap, engine=engine, clock=lambda: 4e9)
                    got = list(live.update(t=T0 + H, x=1.0).values())
                else:
                    live = load_state(s, snap, universe=["A", "B"], instruments=["A", "B"], engine=engine,
                                      clock=lambda: 4e9)
                    got = list(live.update(t=T0 + H, rows={"A": {"x": 1.0}, "B": {"x": 2.0}})["A"].values())
                self.assertTrue(same(got, want), (scope, engine))

    def test_with_a_feature_of_a_later_version(self):
        """An event program with an operator of IR 20 or a stop entry (IR 19) saves at that version, with its event
        lines, and runs on both engines alike."""
        from weir import Orders, Price, stop, units
        from weir.orders import Strategy
        @signal
        def op20(t: Time, x: Ratio, ev: Events(v=Ratio, bar="1h")) -> Ratio:
            return round(ev.v * 3.0, 1) + x

        def rules(t: Time, open: Price, high: Price, low: Price, close: Price,
                  ev: Events(v=Ratio, bar="1h")) -> Orders:
            return Orders(entry=where_(ev.v > 0.0), entry_type=stop(high), expire=2, exit=ev.v < 0.0)
        stop19 = Strategy(rules, "stop19", size=units(1))
        n = 40
        t = T0 + H * np.arange(n)
        ev = pd.DataFrame({"known_at": T0 + H * np.arange(0, n, 3) + 7.0,
                           "v": np.sin(np.arange(0, n, 3, dtype=float))})
        rng = np.random.default_rng(5)
        c = 100.0 + np.cumsum(rng.normal(0, 1, n))
        bars = pd.DataFrame({"t": t, "open": c, "high": c + 1.5, "low": c - 1.5, "close": c + 0.2})
        for sig, version in ((op20, 20), (stop19, 19)):
            text = sig.saved_ir()
            self.assertTrue(text.startswith(f"weir-ir {version}\n"), text[:12])
            self.assertIn("\nevent 0 ev scope instrument", text)
            self.assertIn("\nevprog 0 ", text)
        engines = ["python", "rust"] if RUST else ["python"]
        outs = [mat(quiet(op20.backtest, t=t, x=np.zeros(n), ev=ev, engine=e)) for e in engines]
        self.assertTrue(all(same(o, outs[0]) for o in outs))
        res = [quiet(stop19.backtest, bars, ev=ev, engine=e) for e in engines]
        self.assertTrue(all(same(r.bars.to_numpy(dtype=np.float64), res[0].bars.to_numpy(dtype=np.float64))
                            for r in res))
        self.assertGreater(len(res[0].trades), 0)


    def test_with_percent_costs(self):
        """An event strategy with percent costs (design 0039) saves as IR 21, with its event lines; Rust runs the
        saved file and gives the same bars, trades and adverse moves as the Python engine."""
        from weir import Costs, Orders, Price, units
        from weir.orders import Strategy

        def rules(t: Time, open: Price, high: Price, low: Price, close: Price,
                  ev: Events(v=Ratio, bar="1h")) -> Orders:
            return Orders(entry=ev.v > 0.0, exit=ev.v < 0.0)
        s21 = Strategy(rules, "pct21", size=units(1), costs=Costs(slippage=0.01, slippage_pct=0.1,
                                                                   half_spread_pct=0.05))
        text = s21.saved_ir()
        self.assertTrue(text.startswith("weir-ir 21\n"), text[:12])
        self.assertIn("\nevent 0 ev scope instrument", text)
        self.assertIn("\nevprog 0 ", text)
        self.assertEqual(s21.program_text(), text)
        n = 60
        t = T0 + H * np.arange(n)
        ev = pd.DataFrame({"known_at": T0 + H * np.arange(0, n, 4) + 7.0,
                           "v": np.sin(np.arange(0, n, 4, dtype=float) * 0.7)})
        rng = np.random.default_rng(21)
        c = 100.0 + np.cumsum(rng.normal(0, 1, n))
        bars = pd.DataFrame({"t": t, "open": c, "high": c + 1.5, "low": c - 1.5, "close": c + 0.2})
        engines = ["python", "rust"] if RUST else ["python"]
        res = [quiet(s21.backtest, bars, ev=ev, engine=e) for e in engines]
        self.assertIn("entry_adverse", res[0].bars.columns)
        self.assertTrue(all(same(r.bars.to_numpy(dtype=np.float64), res[0].bars.to_numpy(dtype=np.float64))
                            for r in res))
        self.assertTrue(all(r.trades.equals(res[0].trades) for r in res))
        self.assertGreater(len(res[0].trades), 0)
        if RUST:  # engine="rust" above ran the saved file itself (it loads `program_text()`, the saved text)
            from weir import engine_rust
            self.assertEqual(s21._program(engine_rust).fingerprint, fingerprint(text))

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


def where_(c):
    from weir import where
    return where(c, 1.0, 0.0)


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
    """Every digest recorded on main before LUC-135 (``events_rust_compat.py``, ``events_rust_compat.json``): the IR
    versions, texts, fingerprints, outputs, trades and snapshots of the 814 programs without event inputs are
    unchanged, as are the 76 event programs' Python outputs.

    One change, pinned: the 76 event programs' snapshots now name their saved text's fingerprint (phase 2, never
    released, named ``events_text()``'s), so their ``fingerprint`` and ``snapshot_python`` digests are those of
    ``events_rust_compat_phase3.json``, and differ from main's. An event program's output and snapshot digests
    write every NaN as the positive quiet NaN, since its sign is the platform's (``events_rust_compat
    ._event_snapshot``); every other bit is compared, on every platform. The default engine of an event program is
    Rust since phase 3, so its ``out`` digest is now Rust's, unchanged.

    ``test_nan_signs_on_linux_x86_64`` pins the NaN signs where they were measured: Rust's column schedule may give
    a NaN the other sign bit where both operands of an addition are NaN (IEEE 754 leaves which NaN to the hardware,
    and the compiler's vectorised loop may take the other operand), and of the 60 random event programs exactly
    ``NAN_SIGN`` do so on Linux x86_64, CI's and the fixture's platform."""

    NAN_SIGN = {"events_48", "events_59"}

    def test_every_digest_is_unchanged(self):
        import calendar_fields_compat
        import events_rust_compat as c
        with open(os.path.join(HERE, "fixtures", "events_rust_compat.json"), encoding="utf-8") as f:
            fixture = json.load(f)
        with open(os.path.join(HERE, "fixtures", "events_rust_compat_phase3.json"), encoding="utf-8") as f:
            phase3 = json.load(f)
        now = c.digests()
        self.assertEqual(set(now), set(fixture))
        events = {name for name in fixture if name.startswith("events")}
        self.assertEqual(len(events), 76)
        self.assertEqual(set(phase3), events)
        for name in sorted(fixture):
            want, got = dict(fixture[name]), dict(now[name])
            for key in ("saved", "version"):  # LUC-119: a strategy with calendar fields saves as IR 24
                if key in got and calendar_fields_compat.newly_saved(self, name, key, want.get(key), got):
                    got.pop(key)
                    want.pop(key, None)
            if name not in events:
                self.assertEqual(got, want, name)
                continue
            for field in ("fingerprint", "snapshot_python"):
                self.assertEqual(got.pop(field, None), phase3[name].get(field), (name, field))
                if field in phase3[name]:
                    self.assertNotEqual(phase3[name][field], want[field], (name, field))
                want.pop(field, None)
            self.assertEqual(got, want, name)

    @unittest.skipUnless(RUST and sys.platform.startswith("linux") and platform.machine() == "x86_64",
                         "the NaN signs were measured on Linux x86_64; elsewhere numpy's and the hardware's choice of "
                         "NaN differ (test_every_digest_is_unchanged compares every other bit everywhere)")
    def test_nan_signs_on_linux_x86_64(self):
        import events_rust_compat as c
        for name, sig, t, x, ev in c._event_cases():
            a = mat(quiet(sig.backtest, t=t, x=x, ev=ev, engine="python"))
            b = mat(quiet(sig.backtest, t=t, x=x, ev=ev, engine="rust"))
            nan = np.isnan(a)
            self.assertTrue(np.array_equal(nan, np.isnan(b)), name)
            self.assertTrue(np.array_equal(a[~nan].view(np.int64), b[~nan].view(np.int64)), name)
            self.assertEqual(not np.array_equal(a.view(np.int64), b.view(np.int64)), name in self.NAN_SIGN, name)


if __name__ == "__main__":
    unittest.main()
