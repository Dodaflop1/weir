"""Snapshots of live state from Python (design 0006, D7: phase 5).

``live.save_state(path)`` / ``live.state_bytes()`` and ``weir.load_state``, on
both engines, in the snapshot format of the Rust engine (``docs/rust.md``).

- **Rust == Python:** for random programs of every kind (the shared
  generators' signals and ticked signals, strategies with every broker
  feature, reversing strategies with two exit slots (design 0016), panel
  signals and panel strategies with listings and delistings, reversing ones
  included)
  at random split points, both engines' snapshots are byte-identical, and
  each engine restores the other's and continues as its own uninterrupted run.
- **Split point**, on both engines: run all n ticks, or run k, save, restore
  and run the rest: outputs (and a strategy's trades) and the final snapshot
  are bit-identical. Portfolios (design 0015) are checked on the panel row
  schedule and on one instrument here; live portfolios (0015's phase 4, with
  their intents) in ``tests/test_portfolio_live.py``.
- **Across processes:** a Python snapshot restored by ``weir-run --restore``
  (Rust's ``Stream::restore`` on the saved program) continues bit for bit, and
  ``weir-run --save-state``'s snapshot restores in Python. The golden
  snapshot in ``tests/golden/snapshots/`` is restored by a Rust test too.
- **Refusals**, with the same exception from both engines: another program,
  a parameter change, every single-byte flip, truncation at every length, the
  other kind of stream, another version, impossible state under a valid
  checksum.
- **Planted bugs** in the Python engine, each caught by the checks above.
"""

import io
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "python"))

import weir  # noqa: E402
from weir import Price, Ratio, Time, engine_py, signal  # noqa: E402
from weir import snapshot as snap  # noqa: E402
from weir.compiler import _engine  # noqa: E402
from weir.diagnostics import WeirWarning  # noqa: E402
from weir.orders import Strategy, trades_from_bars  # noqa: E402

from test_guarantees import (N_PROGRAMS, TRANSCENDENTAL, mat, random_data, random_signal,  # noqa: E402
                             random_tick_data, random_ticked_signal)
from test_live_panel import first_universe, panel_rows, signal_cases, strategy_cases, vectors  # noqa: E402
from test_orders import ohlc, random_strategy  # noqa: E402
from test_portfolio import random_panel, random_portfolio, run_captured  # noqa: E402
from test_saved import weir_run_path, write_columns, write_panel  # noqa: E402
from test_two_exits import reversing_strategy, single_data  # noqa: E402

HAS_RUST = weir.engine() == "rust"
ENGINES = ["python", "rust"] if HAS_RUST else ["python"]
N = max(6, N_PROGRAMS // 10)
GOLDEN = os.path.join(ROOT, "tests", "golden", "snapshots")


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return fn(*args, **kwargs)


def identical(a, b) -> bool:
    """Bit for bit, NaN payloads included (one engine, one state: nothing may differ)."""
    a, b = np.ascontiguousarray(a, dtype=np.float64), np.ascontiguousarray(b, dtype=np.float64)
    return a.shape == b.shape and bool(np.all(a.view(np.int64) == b.view(np.int64)))


def transcendental(sig) -> bool:
    """libm's log / exp / pow may differ by an ulp between the engines (test_guarantees)."""
    return any(n.op in TRANSCENDENTAL for n in sig.ir.walk())


# --- single streams ------------------------------------------------------------------
def single_cases(n=N):
    """(signal or strategy, its input columns by name) for random programs of every kind."""
    out = []
    for seed in range(n):
        a, b, c = random_data(seed + 50_000, int(np.random.default_rng(seed).choice([0, 1, 40, 150, 300])))
        out.append((random_signal(seed), {"a": a, "b": b, "c": c}))
    for seed in range(max(2, n // 3)):
        sig = random_ticked_signal(seed)
        a, b, c = random_tick_data(seed + 50_000, sig.inputs[0][1].tick, 120)
        out.append((sig, {"a": a, "b": b, "c": c}))
    for seed in range(max(3, n // 2)):
        s = random_strategy(seed)
        df = ohlc(260, seed, nan_rate=0.02 if seed % 3 == 0 else 0.0)
        out.append((s, {name: df[name].to_numpy() for name, _ in s.inputs}))
    for seed in range(max(3, n // 2)):  # design 0016: reversing, with a market-on-close (two exit slots)
        s, df = reversing_strategy(seed, clock=False), single_data(seed).iloc[:300]
        out.append((s, {name: df[name].to_numpy() for name, _ in s.inputs}))
    return out


def run_ticks(sig, live, data, lo, hi) -> np.ndarray:
    """Ticks lo..hi through ``live.warmup``: the outputs as (k, hi - lo)."""
    k = len(sig.ir.outputs)
    if hi <= lo:
        return np.empty((k, 0))
    cols = {name: data[name][lo:hi] for name in data}
    res = quiet(live.warmup, **cols)
    if isinstance(sig, Strategy):  # the engine's own outputs (bars also has an empty second exit slot: 0016, D3)
        return res.bars[list(sig.output_names)].to_numpy().T
    return mat(sig, res)


def split_points(T, seed) -> list:
    rng = np.random.default_rng(seed)
    return sorted({0, T, *(int(x) for x in rng.integers(0, T + 1, 2))})


def split_mismatch(sig, data, k, engine, cont) -> str | None:
    """Stream B runs k ticks on ``engine`` and saves; C restores it on ``cont``
    and runs the rest; A runs everything on ``cont``. C's outputs, trades and
    final snapshot must be A's, bit for bit."""
    T = len(next(iter(data.values())))
    a = sig.live(engine=cont)
    out_a = run_ticks(sig, a, data, 0, T)
    b = sig.live(engine=engine)
    out_b = run_ticks(sig, b, data, 0, k)
    saved = b.state_bytes()
    c = weir.load_state(sig, saved, engine=cont)
    if c.state_bytes() != saved:
        return "the restored stream's snapshot differs from the one it came from"
    out_c = run_ticks(sig, c, data, k, T)
    if not identical(out_a[:, k:], out_c):
        return f"outputs after the split differ (k={k})"
    if isinstance(sig, Strategy):
        names = list(sig.output_names)
        whole = pd.DataFrame(out_a.T, columns=names)
        joined = pd.DataFrame(np.concatenate([out_b, out_c], axis=1).T, columns=names)
        (ta, oa), (tj, oj) = trades_from_bars(whole), trades_from_bars(joined)
        if not ta.equals(tj) or oa != oj:
            return f"trades differ (k={k})"
    if a.state_bytes() != c.state_bytes():
        return f"final snapshots differ (k={k})"
    if c.overflowed != a.overflowed or c._row != a._row:
        return "the tick or overflow counts differ"
    return None


def stream_mismatch(cases, pairs) -> str | None:
    for i, (sig, data) in enumerate(cases):
        T = len(next(iter(data.values())))
        for engine, cont in pairs:
            if engine != cont and transcendental(sig):
                continue
            for k in split_points(T, i):
                bad = split_mismatch(sig, data, k, engine, cont)
                if bad:
                    return f"{sig.name} ({engine} -> {cont}): {bad}"
    return None


def engines_mismatch(cases) -> str | None:
    """Both engines' snapshots after k ticks are the same bytes."""
    for i, (sig, data) in enumerate(cases):
        if transcendental(sig):
            continue
        T = len(next(iter(data.values())))
        for k in split_points(T, i):
            got = []
            for engine in ("python", "rust"):
                live = sig.live(engine=engine)
                run_ticks(sig, live, data, 0, k)
                got.append(live.state_bytes())
            if got[0] != got[1]:
                at = next((j for j in range(min(map(len, got))) if got[0][j] != got[1][j]), min(map(len, got)))
                return f"{sig.name} k={k}: the snapshots differ from byte {at}"
    return None


# --- panels ------------------------------------------------------------------------
def panel_cases(n=N):
    return signal_cases(range(max(4, n // 2))) + strategy_cases(range(max(4, n // 2)))


def panel_feed(s, live, sections, lo, hi) -> list:
    out = []
    for t, rows in sections[lo:hi]:
        for inst in rows:
            if inst not in live.universe and inst not in live._ever:
                live.add(inst)
        out.append(vectors(s, quiet(live.update, t, rows)))
    return out


def long_panel_case(min_sections=8, start=0):
    """A random panel signal with at least ``min_sections`` cross-sections: (signal, panel, sections)."""
    seed = start
    while True:
        s, df = signal_cases([seed])[0][1:]
        sections, _, _ = panel_rows(s, df)
        if len(sections) >= min_sections:
            return s, df, sections
        seed += 1


def panel_split_mismatch(s, df, k, engine, cont) -> str | None:
    sections, _, _ = panel_rows(s, df)
    a = s.live(universe=first_universe(sections), engine=cont)
    out_a = panel_feed(s, a, sections, 0, len(sections))
    b = s.live(universe=first_universe(sections), engine=engine)
    panel_feed(s, b, sections, 0, k)
    saved = b.state_bytes()
    t = sections[k - 1][0] if k else None
    try:
        c = weir.load_state(s, saved, universe=b.universe, instruments=b.instruments, t=t, engine=cont)
    except Exception as e:  # noqa: BLE001 (a planted bug may make the restore itself fail)
        return f"the restore failed: {e}"
    if c.state_bytes() != saved:
        return "the restored panel's snapshot differs from the one it came from"
    out_c = panel_feed(s, c, sections, k, len(sections))
    for want, got in zip(out_a[k:], out_c):
        if list(want) != list(got) or not identical(np.array(list(want.values()), dtype=float),
                                                    np.array(list(got.values()), dtype=float)):
            return f"outputs after the split differ (k={k})"
    if a.state_bytes() != c.state_bytes():
        return f"final snapshots differ (k={k})"
    if a.instruments != c.instruments:
        return "the lanes differ"
    return None


def panels_mismatch(cases, pairs) -> str | None:
    for seed, s, df in cases:
        sections, _, _ = panel_rows(s, df)
        for engine, cont in pairs:
            if engine != cont and transcendental(s):
                continue
            for k in split_points(len(sections), seed):
                bad = panel_split_mismatch(s, df, k, engine, cont)
                if bad:
                    return f"{s.name} seed {seed} ({engine} -> {cont}): {bad}"
    return None


def panel_engines_mismatch(cases) -> str | None:
    for seed, s, df in cases:
        if transcendental(s):
            continue
        sections, _, _ = panel_rows(s, df)
        for k in split_points(len(sections), seed):
            got = []
            for engine in ("python", "rust"):
                live = s.live(universe=first_universe(sections), engine=engine)
                panel_feed(s, live, sections, 0, k)
                got.append(live.state_bytes())
            if got[0] != got[1]:
                return f"{s.name} seed {seed} k={k}: the panel snapshots differ"
    return None


# --- portfolios (design 0015) ----------------------------------------------------------
def portfolio_rows(cap):
    """The row schedule's cross-sections from a captured backtest: (values, presence) per row."""
    grids, presence = cap["grids"], np.asarray(cap["presence"])
    listed = 0
    for t in range(presence.shape[0]):
        present = np.flatnonzero(presence[t])
        listed = max(listed, int(present.max()) + 1 if len(present) else 0)
        values = np.stack([np.asarray(g)[t, :listed] for g in grids], axis=1) if grids else np.zeros((listed, 0))
        yield values, presence[t, :listed]


PORTFOLIOS = []


def portfolio_cases(n=N):
    """(seed, portfolio, the row schedule's cross-sections) for random portfolios (design 0015)."""
    if not PORTFOLIOS:
        for seed in range(n):
            pf, df = random_portfolio(seed), random_panel(seed)
            _, cap = run_captured(pf, df)
            PORTFOLIOS.append((seed, pf, list(portfolio_rows(cap))))
    return PORTFOLIOS[:n]


def program_of(sig, engine):
    return sig._program(_engine(engine, sig.ir))


def portfolio_mismatch(pairs, n=N) -> str | None:
    """Split points of the portfolio node on the panel row schedule: B runs k
    rows on ``engine`` and snapshots, C restores on ``cont`` and runs the rest,
    A runs everything on ``cont``."""
    for seed, pf, rows in portfolio_cases(n):
        for engine, cont in pairs:
            a = program_of(pf, cont).panel_stream()
            out_a = [a.update(v, p) for v, p in rows]
            for k in split_points(len(rows), seed):
                b = program_of(pf, engine).panel_stream()
                for v, p in rows[:k]:
                    b.update(v, p)
                saved = b.snapshot()
                try:
                    c = program_of(pf, cont).restore_panel(saved)
                except snap.SnapshotError as e:
                    return f"portfolio {seed} k={k} ({engine} -> {cont}): refused: {e}"
                if c.snapshot() != saved:
                    return f"portfolio {seed} k={k} ({engine} -> {cont}): the restored snapshot differs"
                for t, (v, p) in enumerate(rows[k:], start=k):
                    if not identical(out_a[t], c.update(v, p)):
                        return f"portfolio {seed} k={k} ({engine} -> {cont}): row {t} differs"
                if c.snapshot() != a.snapshot():
                    return f"portfolio {seed} k={k} ({engine} -> {cont}): final snapshots differ"
    return None


def portfolio_engines_mismatch(n=N) -> str | None:
    for seed, pf, rows in portfolio_cases(n):
        for k in split_points(len(rows), seed):
            got = []
            for engine in ("python", "rust"):
                st = program_of(pf, engine).panel_stream()
                for v, p in rows[:k]:
                    st.update(v, p)
                got.append(st.snapshot())
            if got[0] != got[1]:
                at = next((j for j in range(min(map(len, got))) if got[0][j] != got[1][j]), min(map(len, got)))
                return f"portfolio {seed} k={k}: the snapshots differ from byte {at}"
    return None


class Format(unittest.TestCase):
    def test_floats_keep_their_bits(self):
        payloads = [0x7FF8DEAD0000BEEF, 0xFFF8000000000001, 0x8000000000000000, 0x7FF0000000000000,
                    0x0000000000000001]
        w = snap.Writer()
        for p in payloads:
            w.f64(struct.unpack("<d", struct.pack("<Q", p))[0])
        r = snap.Reader(bytes(w.out), 0)
        for p in payloads:
            self.assertEqual(struct.unpack("<Q", struct.pack("<d", r.f64()))[0], p)

    def test_fnv1a(self):
        self.assertEqual(snap.fnv1a(b""), 0xCBF29CE484222325)
        self.assertEqual(snap.fnv1a(b"a"), 0xAF63DC4C8601EC8C)  # the published FNV-1a 64 test vector

    @unittest.skipUnless(HAS_RUST, "Rust engine not built")
    def test_fingerprint_is_rusts(self):
        """Python's fingerprint of a program's text is the Rust loader's, for
        every golden file and random saved programs (comments, `writer` and
        spacing included)."""
        from weir import engine_rust
        texts = []
        gold = os.path.join(ROOT, "tests", "golden")
        for name in sorted(os.listdir(gold)):
            if name.endswith(".weir-ir"):
                with open(os.path.join(gold, name), encoding="utf-8") as f:
                    texts.append(f.read())
        for sig, _ in single_cases():
            texts.append(sig.program_text())
            texts.append(sig.program_text().replace("\n", "  \n# a comment\n\n", 3).replace(" ", "\t ", 5))
        checked = 0
        for text in texts:
            lib = engine_rust._load()
            prog = lib.weir_program_from_ir(text.encode())
            if not prog:
                continue  # a golden file that must be refused
            try:
                self.assertEqual(snap.fingerprint(text), lib.weir_program_fingerprint(prog), text[:200])
            finally:
                lib.weir_program_free(prog)
            checked += 1
        self.assertGreater(checked, 20)

    def test_live_signals_use_the_saved_programs_fingerprint(self):
        """A snapshot names the program as Rust's ``Program::load`` of the saved file does."""
        sig = random_signal(3)
        for engine in ENGINES:
            live = sig.live(engine=engine)
            self.assertEqual(snap.header_of(live.state_bytes())["fingerprint"], snap.fingerprint(sig.saved_ir()))


class RustEqualsPython(unittest.TestCase):
    @unittest.skipUnless(HAS_RUST, "Rust engine not built")
    def test_snapshots_are_the_same_bytes(self):
        self.assertIsNone(engines_mismatch(single_cases()))

    @unittest.skipUnless(HAS_RUST, "Rust engine not built")
    def test_panel_snapshots_are_the_same_bytes(self):
        self.assertIsNone(panel_engines_mismatch(panel_cases()))

    @unittest.skipUnless(HAS_RUST, "Rust engine not built")
    def test_portfolio_snapshots_are_the_same_bytes(self):
        """The portfolio node (design 0015): Python writes Rust's layout (0015 §12)."""
        self.assertIsNone(portfolio_engines_mismatch())

    @unittest.skipUnless(HAS_RUST, "Rust engine not built")
    def test_each_engine_restores_the_others_portfolios(self):
        self.assertIsNone(portfolio_mismatch([("python", "rust"), ("rust", "python")]))

    @unittest.skipUnless(HAS_RUST, "Rust engine not built")
    def test_each_engine_restores_the_others(self):
        self.assertIsNone(stream_mismatch(single_cases(), [("python", "rust"), ("rust", "python")]))

    @unittest.skipUnless(HAS_RUST, "Rust engine not built")
    def test_each_engine_restores_the_others_panels(self):
        self.assertIsNone(panels_mismatch(panel_cases(), [("python", "rust"), ("rust", "python")]))


class SplitPoint(unittest.TestCase):
    def test_the_cases_have_two_exit_brokers(self):
        """Design 0016: the cases above include brokers with two exit slots, single and panel."""
        self.assertGreaterEqual(sum(getattr(s.ir, "two_exits", False) for s, _ in single_cases()), 2)
        self.assertGreaterEqual(sum(getattr(s.ir, "two_exits", False) for _, s, _ in panel_cases()), 1)

    def test_streams(self):
        self.assertIsNone(stream_mismatch(single_cases(), [(e, e) for e in ENGINES]))

    def test_panels(self):
        """Lanes listing after the split, delistings and absent lanes included."""
        self.assertIsNone(panels_mismatch(panel_cases(), [(e, e) for e in ENGINES]))

    def test_portfolios(self):
        self.assertIsNone(portfolio_mismatch([(e, e) for e in ENGINES]))

    def test_a_portfolio_on_one_instrument(self):
        """A single stream of a portfolio program writes the node's state after
        its tag (a lane of one); both engines write the same bytes."""
        pf, df = random_portfolio(1), random_panel(1)
        _, cap = run_captured(pf, df)
        presence = np.asarray(cap["presence"])
        lane = int(np.argmax(presence.sum(axis=0)))
        rows = [[float(np.asarray(g)[t, lane]) for g in cap["grids"]] for t in np.flatnonzero(presence[:, lane])]
        k = len(rows) // 2
        saved = {}
        for engine in ENGINES:
            prog = program_of(pf, engine)
            a, b = prog.stream(), prog.stream()
            out_a = [a.update_all(r) for r in rows]
            for r in rows[:k]:
                b.update_all(r)
            saved[engine] = b.snapshot()
            for src in ENGINES:
                if src not in saved:
                    continue
                c = prog.restore(saved[src])
                self.assertTrue(identical(out_a[k:], [c.update_all(r) for r in rows[k:]]))
                self.assertEqual(a.snapshot(), c.snapshot())
        if len(saved) == 2:
            self.assertEqual(saved["python"], saved["rust"])

    def test_nan_payloads_and_negative_zero_survive(self):
        """The planted float-round-trip bug's witness: a lag holds NaNs with
        payloads and -0.0, the snapshot holds their bits, and the restored
        stream gives back the same outputs and holds the same bits."""
        @signal
        def held(x: Ratio) -> Ratio:
            return weir.lag(x, 3) + 0.0 * weir.ffill(x)

        odd = [struct.unpack("<d", struct.pack("<Q", p))[0] for p in (0x7FF8DEAD0000BEEF, 0xFFF8000000000001)]
        x = np.array([1.0, odd[0], -0.0, odd[1], 2.0, -0.0, odd[0], 3.0, 4.0, 5.0])
        self.assertIsNone(nan_payload_mismatch(held, x))


def nan_payload_mismatch(sig, x, held=3) -> str | None:
    """``sig`` is a lag of ``held`` ticks of ``x`` (and more). Every output NaN
    is the same NaN (LUC-137), so the outputs alone can't show a lost payload:
    while the lag holds a NaN, the snapshot must hold its bits, and so must the
    snapshot of a stream restored from it."""
    for engine in ENGINES:
        a = sig.live(engine=engine)
        whole = np.array([a.update(v) for v in x])
        for k in range(len(x) + 1):
            b = sig.live(engine=engine)
            for v in x[:k]:
                b.update(v)
            nans = {struct.pack("<d", v) for v in x[max(0, k - held):k] if v != v}
            saved = b.state_bytes()
            if not all(n in saved for n in nans):
                return f"{engine}, k={k}: the snapshot lost a NaN payload or a sign"
            for cont in ENGINES:
                c = weir.load_state(sig, saved, engine=cont)
                if not all(n in c.state_bytes() for n in nans):
                    return f"{engine} -> {cont}, k={k}: the restored state lost a NaN payload or a sign"
                rest = np.array([c.update(v) for v in x[k:]])
                raw = sig.live(engine=cont)
                ref = np.array([raw.update(v) for v in x])[k:]
                if not identical(rest, ref) or not identical(rest, whole[k:]):
                    return f"{engine} -> {cont}, k={k}: the restored stream's outputs differ"
    return None


class AcrossProcesses(unittest.TestCase):
    """Python's snapshots in a Rust process, and Rust's in Python (``weir-run``)."""

    def setUp(self):
        if weir_run_path() is None:
            self.skipTest("weir-run not built")

    def _run(self, *args):
        res = subprocess.run([weir_run_path(), *args], capture_output=True, text=True)
        if res.returncode != 0:
            raise AssertionError(f"weir-run failed ({res.returncode}): {res.stderr}")
        rows = [ln.split() for ln in res.stdout.splitlines()]
        return rows

    def test_streams(self):
        with tempfile.TemporaryDirectory() as d:
            prog, data, state, out = (os.path.join(d, n) for n in ("p.weir-ir", "d.cols", "s.state", "o.state"))
            for sig, cols in single_cases():
                if transcendental(sig):
                    continue
                arrays = sig._columns(None, cols)[0]  # as the engine takes them: prices in ticks
                T = len(arrays[0])
                k = T // 3
                sig.save(prog)
                for engine in ENGINES:
                    with self.subTest(program=sig.name, engine=engine):
                        live = sig.live(engine=engine)
                        run_ticks(sig, live, cols, 0, k)
                        live.save_state(state)
                        write_columns(data, [a[k:] for a in arrays])
                        rows = self._run("--restore", state, "--save-state", out, prog, data)
                        whole = sig.live(engine=engine)
                        want = run_ticks(sig, whole, cols, 0, T)[:, k:]
                        got = np.array([[int(h, 16) for h in r] for r in rows], dtype=np.uint64)
                        got = got.view(np.float64).reshape(T - k, -1).T if T > k else np.empty((want.shape[0], 0))
                        self.assertTrue(identical(want, got))
                        # the reverse: Rust's final snapshot restores here, and is the bytes Python's run ends with
                        with open(out, "rb") as f:
                            rust_final = f.read()
                        self.assertEqual(rust_final, whole.state_bytes())
                        back = weir.load_state(sig, out, engine=engine)
                        self.assertEqual(back.state_bytes(), rust_final)

    def test_panels(self):
        with tempfile.TemporaryDirectory() as d:
            prog, data, state, out = (os.path.join(d, n) for n in ("p.weir-ir", "d.panel", "s.state", "o.state"))
            for seed, s, df in panel_cases():
                if transcendental(s):
                    continue
                sections, long, g = panel_rows(s, df)
                k = len(sections) // 2
                s.save(prog)
                for engine in ENGINES:
                    with self.subTest(program=s.name, seed=seed, engine=engine):
                        live = s.live(universe=first_universe(sections), engine=engine)
                        panel_feed(s, live, sections, 0, k)
                        live.save_state(state)
                        whole = s.live(universe=first_universe(sections), engine=engine)
                        sent = []  # what the engine received: (values (N, inputs), presence (N,)) per row
                        real = whole._stream.update
                        whole._stream.update = lambda v, p: (sent.append((np.array(v), np.array(p))), real(v, p))[1]
                        panel_feed(s, whole, sections, 0, len(sections))
                        # the rows after the split as a weirpanl file, lanes numbered as the live panel numbers them
                        rest = sent[k:]
                        lanes = max([len(p) for _, p in rest], default=0)
                        presence = np.zeros((len(rest), lanes), dtype=bool)
                        grids = [np.full((len(rest), lanes), np.nan) for _ in range(len(s.ir.inputs))]
                        for r, (v, p) in enumerate(rest):
                            presence[r, :len(p)] = p
                            for c, g in enumerate(grids):
                                g[r, :len(p)] = v[:, c]
                        write_panel(data, presence, grids)
                        self._run("--panel", "--restore", state, "--save-state", out, prog, data)
                        with open(out, "rb") as f:
                            self.assertEqual(f.read(), whole.state_bytes())

    def test_the_golden_snapshot(self):
        """``tests/golden/snapshots``: a snapshot Python wrote when the format
        was pinned. Both engines still write those bytes from the same ticks,
        restore them, and continue with the recorded output bits; the Rust
        test ``python_snapshot`` in ``engine/tests/snapshot.rs`` restores the same file."""
        sig_text, cols, k, state, expected = read_golden_snapshot()
        sig = golden_signal()
        self.assertEqual(snap.fingerprint(sig.saved_ir()), snap.fingerprint(sig_text))
        for engine in ENGINES:
            live = sig.live(engine=engine)
            for row in cols[:k]:
                live.update(*row)
            self.assertEqual(live.state_bytes(), state)
            restored = weir.load_state(sig, state, engine=engine)
            got = np.array([list(restored.update(*row).values()) for row in cols[k:]])
            self.assertTrue(identical(got, expected))


# --- the golden snapshot ------------------------------------------------------------
def golden_signal():
    @signal
    def golden_state(x: Price, t: Time):
        z = (x - weir.rolling_mean(x, 5)) / weir.rolling_std(x, 5)
        trail = weir.scan(0.0, lambda s: weir.where(x > s, x, s * 0.99), unit=Price)
        return {"z": z, "ema": weir.ema(x, 4), "lagged": weir.lag(x, 2), "hi": weir.rolling_max(x, 3),
                "tmean": weir.rolling_mean(x, "3s", t=t), "trail": trail, "since": weir.bars_since(x > 101.0)}
    return golden_state


def read_golden_snapshot():
    with open(os.path.join(GOLDEN, "golden_state.weir-ir"), encoding="utf-8") as f:
        text = f.read()
    with open(os.path.join(GOLDEN, "golden_state.weir-state"), "rb") as f:
        state = f.read()
    rows, k, expected = [], None, []
    with open(os.path.join(GOLDEN, "golden_state.ticks"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line == "snapshot":
                k = len(rows)
                continue
            ins, _, outs = line.partition("->")
            rows.append([struct.unpack("<d", struct.pack("<Q", int(h, 16)))[0] for h in ins.split()])
            if k is not None:
                expected.append([struct.unpack("<d", struct.pack("<Q", int(h, 16)))[0] for h in outs.split()])
    return text, rows, k, state, np.array(expected)


class Refusals(unittest.TestCase):
    """The same refusal, with the same details, from both engines."""

    def _refusals(self, sig, data, **kw):
        """The exception each engine raises restoring ``data`` into ``sig``."""
        out = []
        for engine in ENGINES:
            try:
                weir.load_state(sig, data, engine=engine, **kw)
            except snap.SnapshotError as e:
                out.append(e)
            else:
                out.append(None)
        return out

    def _same(self, errors, cls, **fields):
        for e in errors:
            self.assertIsInstance(e, cls)
            for name, v in fields.items():
                self.assertEqual(getattr(e, name), v, name)
        if len(errors) == 2:
            a, b = errors
            self.assertEqual(type(a), type(b))
            self.assertEqual(vars(a), vars(b))
            self.assertEqual(str(a), str(b))

    def test_another_program(self):
        sigs = [random_signal(s) for s in range(8)]
        states = []
        for s in sigs:
            live = s.live()
            live.update(1.0, 2.0, 3.0)
            states.append(live.state_bytes())
        for i, s in enumerate(sigs):
            for j, data in enumerate(states):
                if i == j:
                    continue
                with self.subTest(i=i, j=j):
                    self._same(self._refusals(s, data), weir.WrongProgramError,
                               expected=snap.fingerprint(s.saved_ir()), found=snap.header_of(data)["fingerprint"])

    def test_a_parameter_change(self):
        """Programs that differ only in a parameter have the same state layout:
        only the fingerprint tells them apart."""
        def make(span):
            @signal
            def smooth(x: Ratio) -> Ratio:
                return weir.ema(x, span)
            return smooth

        live = make(20).live()
        live.update(1.0)
        errors = self._refusals(make(30), live.state_bytes())
        self._same(errors, weir.WrongProgramError)
        self.assertNotEqual(errors[0].expected, errors[0].found)

    def test_the_other_kind_of_stream(self):
        s, df = signal_cases([2])[0][1:]
        sections, _, _ = panel_rows(s, df)
        live = s.live(universe=first_universe(sections))
        panel_feed(s, live, sections, 0, 3)
        self._same(self._refusals(s, live.state_bytes()), weir.WrongKindError, panel=True)
        single = s.live()
        self._same(self._refusals(s, single.state_bytes(), universe=["A"]), weir.WrongKindError, panel=False)

    def _victims(self):
        out = []
        for seed in (0, 4, 7):
            sig = random_signal(seed)
            a, b, c = random_data(seed, 40)
            live = sig.live()
            quiet(live.warmup, a=a, b=b, c=c)
            out.append((sig, live.state_bytes(), {}))
        s, df = signal_cases([5])[0][1:]
        sections, _, _ = panel_rows(s, df)
        live = s.live(universe=first_universe(sections))
        panel_feed(s, live, sections, 0, len(sections) // 2)
        out.append((s, live.state_bytes(), {"universe": live.universe, "instruments": live.instruments}))
        return out

    def test_every_single_byte_flip(self):
        for sig, data, kw in self._victims():
            for i in range(len(data)):
                bad = bytearray(data)
                bad[i] ^= 0xFF if i % 2 else 0x01
                errors = self._refusals(sig, bytes(bad), **kw)
                with self.subTest(program=sig.name, byte=i):
                    self.assertTrue(all(e is not None for e in errors), "a changed byte was restored")
                    if len(errors) == 2:
                        self.assertEqual((type(errors[0]), vars(errors[0])), (type(errors[1]), vars(errors[1])))

    def test_truncation_at_every_length(self):
        for sig, data, kw in self._victims():
            for n in range(len(data)):
                errors = self._refusals(sig, data[:n], **kw)
                with self.subTest(program=sig.name, length=n):
                    self._same(errors, weir.TruncatedSnapshotError, got=n,
                               needed=len(data) if n >= snap.PREFIX else snap.PREFIX)

    def test_appended_bytes_another_version_and_not_a_snapshot(self):
        sig, data, kw = self._victims()[0]
        self._same(self._refusals(sig, data + b"\0"), weir.CorruptSnapshotError, offset=len(data))
        newer = data[:10] + struct.pack("<I", 2) + data[14:]
        self._same(self._refusals(sig, newer), weir.UnsupportedVersionError, found=2, min=1, max=1)
        self.assertIn("upgrade weir-signals", str(self._refusals(sig, newer)[0]))
        self._same(self._refusals(sig, b"not a snapshot at all"), weir.CorruptSnapshotError, offset=0)

    def test_impossible_state_under_a_valid_checksum(self):
        """Every byte of the state flipped and the checksum recomputed, so the
        kernels' own checks see it: both engines refuse it (the same error)
        or both restore it, to a stream whose snapshot is those bytes."""
        for sig, data, kw in self._victims():
            start = snap.PREFIX + 1 + 8 + 4 + 4 * len(snap.header_of(data)["time_inputs"]) + 24
            for i in range(start, len(data) - 8):
                for flip in (0x01, 0x80, 0xFF):
                    bad = bytearray(data)
                    bad[i] ^= flip
                    bad[-8:] = struct.pack("<Q", snap.fnv1a(bytes(bad[:-8])))
                    got = []
                    for engine in ENGINES:
                        try:
                            live = quiet(weir.load_state, sig, bytes(bad), engine=engine, **kw)
                        except snap.SnapshotError as e:
                            got.append((type(e).__name__, str(e)))
                        else:
                            self.assertEqual(live.state_bytes(), bytes(bad))
                            got.append("restored")
                    with self.subTest(program=sig.name, byte=i, flip=flip):
                        self.assertEqual(len(set(map(str, got))), 1, got)


class Api(unittest.TestCase):
    def test_save_state_to_a_path_a_file_and_bytes(self):
        sig = random_signal(1)
        a, b, c = random_data(1, 60)
        live = sig.live()
        live.warmup(a=a[:30], b=b[:30], c=c[:30])
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.weir-state")
            live.save_state(path)
            self.assertEqual(os.listdir(d), ["s.weir-state"])  # no temporary file left behind
            buf = io.BytesIO()
            live.save_state(buf)
            for state in (path, buf.getvalue(), io.BytesIO(buf.getvalue()), live.state_bytes()):
                restored = weir.load_state(sig, state)
                self.assertEqual(restored.state_bytes(), live.state_bytes())
                self.assertIsInstance(restored, weir.LiveSignal)

    def test_strategies_restore_as_strategies(self):
        s = random_strategy(2)
        df = ohlc(80, 2)
        live = s.live()
        quiet(live.warmup, df.iloc[:40])
        restored = weir.load_state(s, live.state_bytes())
        self.assertIs(type(restored), type(live))
        step = quiet(restored.update, **{n: df[n].iloc[40] for n, _ in s.inputs})
        self.assertTrue(hasattr(step, "intents"))

    def test_a_restored_stream_still_checks_its_timestamps(self):
        @signal
        def tw(x: Ratio, t: Time) -> Ratio:
            return weir.rolling_mean(x, "1s", t=t)

        for engine in ENGINES:
            live = tw.live(engine=engine)
            live.update(1.0, 5_000_000)
            r = weir.load_state(tw, live.state_bytes(), engine=engine)
            with self.assertRaises(ValueError):
                r.update(1.0, 4_000_000)
            self.assertEqual(r.state_bytes(), live.state_bytes())  # the rejected tick changed nothing

    def test_panel_needs_its_instruments(self):
        s, df, sections = long_panel_case(start=3)
        live = s.live(universe=first_universe(sections))
        panel_feed(s, live, sections, 0, 4)
        data = live.state_bytes()
        with self.assertRaisesRegex(ValueError, "instruments"):
            weir.load_state(s, data, universe=live.universe)
        with self.assertRaisesRegex(ValueError, "twice"):
            weir.load_state(s, data, universe=live.universe, instruments=[live.instruments[0]] * len(live.instruments))
        with self.assertRaises(TypeError):
            weir.load_state(s, data, instruments=live.instruments)
        r = weir.load_state(s, data, universe=live.universe, instruments=live.instruments, t=sections[3][0])
        self.assertEqual(r.instruments, live.instruments)
        with self.assertRaisesRegex(ValueError, "not after"):
            r.update(sections[3][0], sections[3][1])
        self.assertIn("4 cross-sections", repr(r))

    def test_the_assembler_after_a_restore(self):
        """The Assembler's pending ticks are not state: flush, save, restore, and a new Assembler carries on."""
        s, df, sections = long_panel_case(start=6)
        whole = s.live(universe=first_universe(sections))
        want = panel_feed(s, whole, sections, 0, len(sections))
        live = s.live(universe=first_universe(sections))
        asm = live.assembler()
        k = len(sections) // 2
        for t, rows in sections[:k]:
            for inst, row in rows.items():
                if inst not in live.universe and inst not in live._ever:
                    live.add(inst)
                quiet(asm.push, inst, t, row)
        quiet(asm.flush)
        r = weir.load_state(s, live.state_bytes(), universe=live.universe, instruments=live.instruments,
                            t=sections[k - 1][0])
        asm2 = r.assembler()
        got = []
        for t, rows in sections[k:]:
            for inst, row in rows.items():
                if inst not in r.universe and inst not in r._ever:
                    r.add(inst)
                got += [c.values for c in quiet(asm2.push, inst, t, row)]
        got += [c.values for c in quiet(asm2.flush)]
        self.assertEqual(len(got), len(sections) - k)
        for w, g in zip(want[k:], got):
            g = vectors(s, g)
            self.assertEqual(list(w), list(g))
            self.assertTrue(identical(np.array(list(w.values()), dtype=float), np.array(list(g.values()), dtype=float)))


# --- planted bugs ----------------------------------------------------------------------
def _no_compensation(self, w):
    w.f64s(self.buf)
    w.u64(self.head)
    w.u64(self.count)
    w.u64(self.nans)
    w.f64(self.acc.s)
    w.f64(0.0)  # the compensation term forgotten


_real_lag_load = engine_py.Lag.load


def _lag_one_slot_off(self, r):
    _real_lag_load(self, r)
    self.i = (self.i + 1) % self.k


_real_panel_restore = engine_py.PyPanelStream.restore.__func__


def _only_lane_zero(cls, program, data):
    s = _real_panel_restore(cls, program, data)
    del s._lanes[1:]  # the lane count not restored: the other lanes come back fresh when they report
    for held in s._held.values():
        del held[1:]
    return s


_real_f64 = snap.Writer.f64


def _float_round_trip(self, v):
    _real_f64(self, float(repr(float(v))))  # through text: every NaN becomes the default one


class PlantedBugs(unittest.TestCase):
    """Each bug, planted in the Python engine, is caught by the checks above."""

    def _python_split(self, cases):
        return stream_mismatch(cases, [("python", "python")])

    def test_a_kernel_that_forgets_its_compensation_term(self):
        cases = [(s, d) for s, d in single_cases() if any(n.op in ("rsum", "rmean") for n in s.ir.walk())]
        self.assertGreater(len(cases), 2)
        self.assertIsNone(self._python_split(cases))
        with mock.patch.object(engine_py.RollSum, "save", _no_compensation):
            self.assertIsNotNone(self._python_split(cases))
            if HAS_RUST:
                self.assertIsNotNone(engines_mismatch(cases))

    def test_a_ring_buffer_restored_one_slot_off(self):
        cases = [(s, d) for s, d in single_cases() if any(n.op == "lag" for n in s.ir.walk())]
        self.assertGreater(len(cases), 2)
        with mock.patch.object(engine_py.Lag, "load", _lag_one_slot_off):
            self.assertIsNotNone(self._python_split(cases))
            if HAS_RUST:
                self.assertIsNotNone(stream_mismatch(cases, [("rust", "python")]))

    def test_a_lane_count_not_restored(self):
        cases = panel_cases()
        self.assertIsNone(panels_mismatch(cases[:4], [("python", "python")]))
        with mock.patch.object(engine_py.PyPanelStream, "restore", classmethod(_only_lane_zero)):
            self.assertIsNotNone(panels_mismatch(cases, [("python", "python")]))

    def test_a_float_round_trip_that_loses_a_nan_payload(self):
        @signal
        def held(x: Ratio) -> Ratio:
            return weir.lag(x, 3)

        odd = struct.unpack("<d", struct.pack("<Q", 0x7FF8DEAD0000BEEF))[0]
        x = np.array([1.0, odd, 2.0, odd, 3.0, 4.0, 5.0])
        self.assertIsNone(nan_payload_mismatch(held, x))
        with mock.patch.object(snap.Writer, "f64", _float_round_trip):
            self.assertIsNotNone(nan_payload_mismatch(held, x))


if __name__ == "__main__":
    unittest.main()
