"""Design 0021, phase 2: the capacity broker in the Rust engine (IR 15).

Phase 1's Python broker is the oracle (``tests/test_capacity.py``). Here:

- Rust == Python, bit for bit, on all 22 broker columns and the two strategy
  outputs, and on the trade lists, over phase 1's whole random corpus (single
  instruments, a third on a tick grid, and panels with sleeves).
- Phase 1's checks run again with every backtest and live run on Rust
  (``on_rust``): the hand cases, the uncapped equality (§3.4), batch == live
  (Rust's stream, its live panel and ``backtest(live.log)``), the replay of the
  live intents, snapshots split at random bars (taken in Rust, restored in
  Python), causality and intra-bar causality (§3.6), with ``fill_bar`` still
  caught.
- Snapshots cross engines both ways: a Python snapshot (whose fingerprint is
  phase 1's) restores in Rust and continues with the same bits.
- Saved programs: ``save()`` writes IR 15, which ``weir-run`` (Rust with no
  Python) runs on one instrument and on a panel, with the same bits.
- The IR 15 goldens still describe ``capacity_golden_program`` and hold what
  §6 asks of them.
- The flag word (design 0022, §5.1) is parsed whole: a bit this file's IR
  can't have is refused with the IR it needs, a reserved bit as reserved, and
  a capacity line in an IR 14 file, a wrong count and an out-of-range param
  are refused.
"""

import math
import os
import sys
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import test_capacity as tc  # noqa: E402
from test_guarantees import same  # noqa: E402
import weir  # noqa: E402
from weir import engine_py, load_state, orders, units  # noqa: E402
from weir.compiler import DIVIDENDS_IR_VERSION  # noqa: E402
from weir.orders import Capacity, Strategy  # noqa: E402

RUST = weir.engine() == "rust"
quiet = tc.quiet


def _rust(fn):
    def run(self, *args, **kwargs):
        kwargs["engine"] = "rust"
        return fn(self, *args, **kwargs)
    return run


def on_rust(case: unittest.TestCase) -> None:
    """Run every ``Strategy.backtest`` and ``Strategy.live`` of ``case`` on the Rust engine, whatever engine the
    test asks for. Phase 1's corpus is built first, on Python, so the checks compare Rust with Python's results."""
    tc.single_corpus()
    tc.panel_corpus()
    for name in ("backtest", "live"):
        patcher = mock.patch.object(Strategy, name, _rust(getattr(Strategy, name)))
        patcher.start()
        case.addCleanup(patcher.stop)


@unittest.skipUnless(RUST, "the Rust engine is not built")
class RustEqualsPython(unittest.TestCase):
    def check(self, cases):
        n = 0
        for seed, s, df, res in cases:
            r = quiet(s.backtest, df, engine="rust")
            with self.subTest(seed=seed, strategy=s.name):
                self.assertIn("weir.engine_rust", s._programs)
                self.assertEqual(list(r.bars.columns), list(res.bars.columns))
                self.assertTrue(same(r.bars.to_numpy(), res.bars.to_numpy()))
                self.assertTrue(r.trades.equals(res.trades))
                self.assertEqual(r.capacity, res.capacity)
            n += len(res.trades)
        return n

    def test_single_instruments(self):
        self.assertGreater(self.check(tc.single_corpus()), 1000)

    def test_panels_with_sleeves(self):
        self.assertGreater(self.check(tc.panel_corpus()), 500)

    def test_a_cent_grid(self):
        """Rust == Python on 120 more strategies on a 0.01 grid, which isn't exact in binary: the impact's tick
        count lands a few ulps off a whole number there, so 0002's snap decides it (a no-snap mutation of the
        Rust broker differs on dozens of these seeds; the corpus's 1/64 grid can't see it)."""
        checked = 0
        for seed in range(120):
            df = tc.single_data(seed)
            for c in ("open", "high", "low", "close"):
                df[c] = np.round(df[c] / 0.01) * 0.01
            s = tc.ticked(tc.cap_strategy(seed), 0.01)
            a, b = quiet(s.backtest, df, engine="python"), quiet(s.backtest, df, engine="rust")
            with self.subTest(seed=seed):
                self.assertTrue(same(a.bars.to_numpy(), b.bars.to_numpy()))
            checked += int((a.bars["impact"] > 0.0).sum())
        self.assertGreater(checked, 1000)

    def test_auto_picks_rust(self):
        seed, s, df, res = tc.single_corpus()[1]
        fresh = tc.cap_strategy(seed)
        quiet(fresh.backtest, df)
        self.assertEqual(set(fresh._programs), {"weir.engine_rust"})

    def test_sweeps(self):
        """A sweep of capacity programs on Rust equals each setting's own backtest (on Python)."""
        seed, df = 4, tc.single_data(4)

        def make(k, cap):
            return tc.cap_strategy(seed, capacity=Capacity(cap, impact=k))

        sw = quiet(weir.sweep, make, df, grid={"k": [0.0, 0.05], "cap": [0.05, 1.0]}, workers=1, engine="rust",
                   freq=None)
        for i, row in enumerate(sw.settings):
            st = quiet(make(**row).backtest, df, engine="python").stats(sw.periods, None)
            with self.subTest(row=i):
                for key in ("trades", "return_pct", "win_rate_pct", "profit_factor", "sharpe"):
                    self.assertTrue(same(np.array([sw.table.at[i, key]], dtype=float),
                                         np.array([st[key]], dtype=float)), key)


@unittest.skipUnless(RUST, "the Rust engine is not built")
class RustHand(tc.Hand):
    """§3.2's and §6's hand cases, on Rust."""

    def setUp(self):
        on_rust(self)


@unittest.skipUnless(RUST, "the Rust engine is not built")
class RustUncappedEquality(tc.UncappedEquality):
    """§3.4 on Rust: a cap that never binds is the Rust broker without capacity, bit for bit."""

    def setUp(self):
        on_rust(self)


@unittest.skipUnless(RUST, "the Rust engine is not built")
class RustSingleInstrument(tc.SingleInstrument):
    """Phase 1's single-instrument checks with Rust's backtests and streams (the invariants and the replay read
    Rust's live columns; snapshots are taken in Rust and restored in Python)."""

    def setUp(self):
        on_rust(self)


@unittest.skipUnless(RUST, "the Rust engine is not built")
class RustPanels(tc.Panels):
    """Rust's live panel and ``backtest(live.log)``, each sleeve alone, on Rust."""

    def setUp(self):
        on_rust(self)


@unittest.skipUnless(RUST, "the Rust engine is not built")
class Snapshots(unittest.TestCase):
    def test_python_snapshots_restore_in_rust(self):
        """A Python snapshot (its fingerprint is phase 1's: the saved lines, whose header it skips) restores in
        Rust and continues with the same bits; the Rust snapshot at the same row has the same bytes."""
        rng = np.random.default_rng(7)
        for seed, s, df, res in tc.single_corpus()[:16]:
            k = int(rng.integers(1, len(df)))
            py, rs = s.live(engine="python"), s.live(engine="rust")
            quiet(py.warmup, df.iloc[:k])
            quiet(rs.warmup, df.iloc[:k])
            with self.subTest(seed=seed, k=k):
                self.assertEqual(py.state_bytes(), rs.state_bytes())
                again = load_state(s, py.state_bytes(), engine="rust")
                rest = quiet(again.warmup, df.iloc[k:])
                self.assertTrue(same(tc.matrix(rest), tc.matrix(res)[k:]))

    def test_a_phase_1_snapshot_restores(self):
        """``tests/golden/snapshots/capacity_phase1.weir-state`` was written by design 0021's phase 1 (main before
        LUC-108, Python only); both engines restore it and continue with the bars phase 1 recorded."""
        import capacity_golden_program as g
        snaps = os.path.join(HERE, "golden", "snapshots")
        with open(os.path.join(snaps, "capacity_phase1.weir-state"), "rb") as f:
            state = f.read()
        with open(os.path.join(snaps, "capacity_phase1.bars"), encoding="utf-8") as f:
            want = np.array([[_unhex(v) for v in ln.split()] for ln in f if not ln.startswith("#")])
        s, df = g.strategy(), g.frame()
        names = [n for n, _ in s.inputs]
        rows = df[names].to_dict("records")[g.SPLIT:]
        self.assertEqual(len(rows), len(want))
        # the file holds phase 1's `bar_columns`; design 0022's columns came later, empty for a broker without
        # margin or financing (LUC-106), and so did design 0036's (LUC-131)
        later = set(engine_py.MARGIN_OUTPUT_NAMES + engine_py.FINANCING_OUTPUT_NAMES
                    + engine_py.ENTRY_ORDER_OUTPUT_NAMES)
        cols = [c for c in s.bar_columns if c not in later]
        for engine in ["python", "rust"] if RUST else ["python"]:
            live = load_state(s, state, engine=engine)
            steps = [live.update(**r) for r in rows]
            got = np.array([[st.values[c] for c in cols] for st in steps])
            with self.subTest(engine=engine):
                self.assertTrue(same(got, want))
                empty = np.array([[st.values[c] for c in sorted(later)] for st in steps])
                self.assertTrue(same(empty, np.array([[orders.COLUMN_EMPTY[c] for c in sorted(later)]] * len(steps))))

    def test_a_rest_pending_across_the_split(self):
        """The `exiting` flag is in the snapshot: split on a bar where a rest is pending."""
        found = 0
        for seed, s, df, res in tc.single_corpus():
            rest = np.flatnonzero((res.bars["exit_reason"] == tc.REST).to_numpy())
            if not len(rest):
                continue
            k = int(rest[0])  # the rest was pending after bar k - 1
            live = s.live(engine="rust")
            quiet(live.warmup, df.iloc[:k])
            again = load_state(s, live.state_bytes(), engine="rust")
            with self.subTest(seed=seed):
                self.assertTrue(same(tc.matrix(quiet(again.warmup, df.iloc[k:])), tc.matrix(res)[k:]))
            found += 1
        self.assertGreater(found, 10)


@unittest.skipUnless(RUST, "the Rust engine is not built")
class Saved(unittest.TestCase):
    """IR 15 saved in Python, run by ``weir-run`` (Rust, no Python): the same bits."""

    def setUp(self):
        import test_saved
        if test_saved.weir_run_path() is None:
            self.skipTest("weir-run is not built")
        self.saved = test_saved
        self.tmp = tempfile.mkdtemp(prefix="weir-capacity-")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_one_instrument(self):
        for seed, s, df, res in tc.single_corpus()[:9]:
            path = os.path.join(self.tmp, f"{s.name}.weir-ir")
            s.save(path)
            with open(path) as f:
                self.assertTrue(f.read().startswith("weir-ir 15\n"))
            arrays, _ = s._columns(df, {})
            live, batch = self.saved.run(path, arrays), self.saved.run(path, arrays, "--backtest")
            want = quiet(s._program(None).batch, arrays)
            with self.subTest(seed=seed):
                self.assertTrue(same(live, batch))
                self.assertTrue(same(live, np.asarray(want)))

    def test_panels(self):
        parity = self.saved.PanelParity("test_random_panel_programs")
        parity.tmp = self.tmp
        for seed, s, df, res in tc.panel_corpus()[:4]:
            with self.subTest(seed=seed):
                parity.check(s, df)


@unittest.skipUnless(RUST, "the Rust engine is not built")
class FlagWord(unittest.TestCase):
    """The broker flag word (design 0022, §5.1), parsed whole by the Rust engine."""

    def setUp(self):
        self.s = tc.hand_strategy(units(10))
        self.text = self.s.ir.to_text()
        line = next(ln for ln in self.text.splitlines() if ln.startswith("broker "))
        self.tokens = line.split()

    def refused(self, text) -> str:
        from weir import engine_rust
        with self.assertRaises(RuntimeError) as e:
            engine_rust.RustProgram(self.s.ir, text)
        return str(e.exception)

    def edited(self, i, value, header=None) -> str:
        """The program with param ``i`` of its broker line (counting from the first param) set to ``value``."""
        tok = list(self.tokens)
        first = 3 + int(tok[1])  # broker, nargs, the args, nparams
        tok[first + i] = value
        line = next(ln for ln in self.text.splitlines() if ln.startswith("broker "))
        text = self.text.replace(line, " ".join(tok))
        return text.replace("weir-ir 15\n", header) if header else text

    def test_the_saved_line(self):
        self.assertEqual(self.tokens[1], "14")         # 11 args + the open reference, volume, delisting
        first = 3 + 14
        self.assertEqual(self.tokens[first - 1], "21")  # 15 + the tick pair + the flag word + 3
        self.assertEqual(self.tokens[first + 15:first + 18], ["0", "0", "1"])
        from weir import engine_rust
        self.assertEqual(engine_rust.RustProgram(self.s.ir, self.text).n_out, len(self.s.ir.outputs))

    def test_bits_this_ir_cant_have(self):
        for word, needs in (("5", "bit 2, margin (design 0022), needs IR 16"),
                            ("9", "bit 3, financing (design 0022), needs IR 16"),
                            ("3", "bit 1, split adjustment (design 0020), needs IR 18"),
                            ("17", f"bit 4, cash dividends (design 0020), needs IR {DIVIDENDS_IR_VERSION}"),
                            ("33", "bit 5, worst fill (design 0026), isn't in any IR"),
                            ("65", "bit 6, delay (design 0026), isn't in any IR"),
                            ("129", "bit 7, entry orders (design 0036), needs IR 19")):
            with self.subTest(word=word):
                self.assertIn(needs, self.refused(self.edited(17, word)))

    def test_reserved_bits_and_bad_words(self):
        self.assertIn("bit 9, trade management (design 0036), needs IR 22", self.refused(self.edited(17, "513")))
        self.assertIn("bit 10, cost series (design 0039), needs IR 23", self.refused(self.edited(17, "1025")))
        self.assertIn("bit 11, account rules (design 0037), needs IR 25", self.refused(self.edited(17, "2049")))
        self.assertIn("bit 13, funding on a part-filled exit's rest (LUC-178), needs IR 27",
                      self.refused(self.edited(17, "8193")))
        self.assertIn("needs IR 29", self.refused(self.edited(17, "16385")))  # sizing (design 0036, phase 3)
        self.assertIn("needs IR 30", self.refused(self.edited(17, "32769")))  # trade state (design 0036, phase 4)
        self.assertIn("reserved bits (0x20000)", self.refused(self.edited(17, "131073")))
        self.assertIn("bit 8, percent costs (design 0039), needs IR 21", self.refused(self.edited(17, "257")))
        self.assertIn("reserved bits", self.refused(self.edited(17, str(1 + (1 << 52)))))
        for bad in ("0", "-1", "1.5", "9007199254740992", "inf", "nan", "x"):
            with self.subTest(word=bad):
                self.assertIn("flag word", self.refused(self.edited(17, bad)))

    def test_capacity_needs_ir_15(self):
        self.assertIn("needs IR 15 or later (this file is IR 14)", self.refused(self.edited(17, "1", "weir-ir 14\n")))

    def test_counts_and_params(self):
        tok = list(self.tokens)
        first = 3 + 14
        short = " ".join(tok[:first - 1] + ["20"] + tok[first:first + 20])
        line = next(ln for ln in self.text.splitlines() if ln.startswith("broker "))
        self.assertIn("has 21 params, not 20", self.refused(self.text.replace(line, short)))
        for i, bad, what in ((18, "0.0", "max participation"), (18, "1.5", "max participation"),
                             (18, "nan", "max participation"), (19, "-0.1", "impact coefficient"),
                             (19, "inf", "impact coefficient"), (20, "2.0", "open reference"),
                             (15, "1", "positive tick components")):
            with self.subTest(param=i, value=bad):
                self.assertIn(what, self.refused(self.edited(i, bad)))


def _unhex(v: str) -> float:
    return float(np.uint64(int(v, 16)).view(np.float64))


class Goldens(unittest.TestCase):
    """``tests/golden/v15_capacity*`` (IR 15) were written once from ``capacity_golden_program`` by the Python
    engine: its programs and data still match them, and they hold what §6 asks of the goldens. (``cargo test``
    checks that Rust reproduces them, and that Rust's planted bugs are caught by them.)"""

    def lines(self, name):
        with open(os.path.join(HERE, "golden", name), encoding="utf-8") as f:
            return [ln for ln in f if not ln.startswith("#")]

    def strip(self, text):
        return [ln for ln in text.splitlines() if not ln.startswith(("#", "writer "))]

    def test_one_instrument(self):
        import capacity_golden_program as g
        s, cols = g.columns()
        with open(os.path.join(HERE, "golden", "v15_capacity.weir-ir"), encoding="utf-8") as f:
            self.assertEqual(self.strip(f.read()), self.strip(s.saved_ir()))
        out = np.asarray(quiet(s._program(None).batch, cols))
        golden = self.lines("v15_capacity.golden")
        self.assertEqual(len(golden), g.ROWS)
        for i, line in enumerate(golden):
            ins, outs = line.split("->")
            self.assertTrue(same(np.array([_unhex(v) for v in ins.split()]), np.array([c[i] for c in cols])), i)
            self.assertTrue(same(np.array([_unhex(v) for v in outs.split()]), out[:, i]), i)
        res = quiet(s.backtest, g.frame(), engine="python")
        c = tc.corpus_counts([res])
        self.assertGreaterEqual(c["capped entries"], 20)
        self.assertGreaterEqual(c["partial reversals"], 3)
        self.assertGreaterEqual(c["rest then close"], 1)
        self.assertGreaterEqual(c["starved"], 5)
        self.assertGreaterEqual(res.trades["exit_fills"].max(), 4)  # a rest over three bars and more
        v = g.frame()["volume"].to_numpy()
        self.assertTrue(np.isnan(v).any() and (v == 0).any() and (v < 0).any() and np.isinf(v).any())

    def test_panel(self):
        import capacity_golden_program as g
        s, grids, presence = g.panel_columns()
        with open(os.path.join(HERE, "golden", "v15_capacity_panel.weir-ir"), encoding="utf-8") as f:
            self.assertEqual(self.strip(f.read()), self.strip(s.saved_ir()))
        cube = np.asarray(quiet(s._program(None).batch_panel, grids, presence))
        golden = self.lines("v15_capacity_panel.panel-golden")
        self.assertEqual(golden[0].split(), ["lanes", str(g.LANES), "rows", str(presence.shape[0])])
        self.assertEqual(len(golden) - 1, int(presence.sum()))
        for line in golden[1:]:
            at, rest = line.split(":")
            r, lane = map(int, at.split())
            ins, outs = rest.split("->")
            self.assertTrue(same(np.array([_unhex(x) for x in ins.split()]), np.array([c[r, lane] for c in grids])))
            self.assertTrue(same(np.array([_unhex(x) for x in outs.split()]), cube[:, r, lane]))
        res = quiet(s.backtest, g.panel_frame(), engine="python")
        self.assertGreaterEqual(res.capacity["over_cap"], 2)        # delistings forced over the cap
        self.assertGreaterEqual(res.capacity["carried"], 10)
        self.assertGreaterEqual(int((presence.argmax(axis=0) > 0).sum()), 2)        # lanes listing late
        self.assertGreaterEqual(int((presence[::-1].argmax(axis=0) > 0).sum()), 3)  # and delisting early


@unittest.skipUnless(RUST, "the Rust engine is not built")
class Warnings(unittest.TestCase):
    def test_capacity_warnings_on_rust(self):
        """W0912 (starved) once, and ``res.capacity`` the same as Python's."""
        s = tc.hand_strategy(units(10))
        df = tc.hand_frame([tc.bar(10.0, v=0.0, sig=1.0), tc.bar(10.0, v=0.0, sig=1.0), tc.bar(10.0, v=0.0)])
        for engine in ("rust", "python"):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                res = s.backtest(df, engine=engine)
            self.assertEqual(sum("W0912" in str(x.message) for x in w), 1)
            self.assertEqual(res.capacity["starved"], 2)
        with self.assertRaises(ValueError):
            tc.hand_strategy(units(10), open_from="fill_bar").live(engine="rust")
        self.assertTrue(orders.FILL_BAR_CODE)


class InfinitePosition(unittest.TestCase):
    """A notional size at a price that underflows (1e-320) bought an infinite position, whose full close had to
    leave the broker flat (``inf + -inf`` must not become a NaN position; LUC-104 had made the Python broker keep
    a NaN position there, unlike the broker before it and Rust). Since LUC-111 that size is NaN, no entry: the
    position stays 0 (never NaN), and the next trade opens and closes flat, with and without ``capacity=``, on
    both engines."""

    def strategies(self):
        from weir import Ratio, Volume, notional

        def rules(open: weir.Price, high: weir.Price, low: weir.Price, close: weir.Price, volume: Volume,
                  sig: Ratio) -> weir.Orders:
            return weir.Orders(entry=sig, exit=close > 0.0)

        plain = Strategy(rules, "inf_plain", size=notional(1_000.0), capital=1e6)
        capped = Strategy(rules, "inf_capped", size=notional(1_000.0), capital=1e6,
                          capacity=Capacity(None, impact=0.0))
        return plain, capped

    def test_a_full_close_is_flat(self):
        px = np.array([1.0, 1e-320, 1e-320, 1.0, 1.0, 1.0])
        df = tc.hand_frame([tc.bar(p, v=np.inf, sig=1.0 if i in (0, 2) else 0.0) for i, p in enumerate(px)])
        engines = ["python", "rust"] if RUST else ["python"]
        for s in self.strategies():
            got = {}
            for engine in engines:
                b = quiet(s.backtest, df[[n for n, _ in s.inputs]], engine=engine).bars
                with self.subTest(strategy=s.name, engine=engine):
                    self.assertTrue(np.isnan(b["entry_price"].iloc[1]))  # no entry at 1e-320 (LUC-111)
                    self.assertEqual(b["position"].iloc[1], 0.0)
                    self.assertEqual(b["position"].iloc[2], 0.0)
                    self.assertEqual(b["position"].iloc[3], 1_000.0)    # the next trade, at 1
                    self.assertEqual(b["position"].iloc[4], 0.0)        # closed flat
                    self.assertEqual(b["exit_reason"].iloc[4], tc.EXIT)
                got[engine] = b.to_numpy()
            if RUST:
                with self.subTest(strategy=s.name, check="rust == python"):
                    self.assertTrue(same(got["rust"], got["python"]))

    def test_an_infinite_position_closes_flat(self):
        """LUC-104's guard: ``units(inf)`` still buys an infinite position, and its full close leaves the broker
        exactly flat (``inf + -inf`` must not become a NaN position), with and without ``capacity=``, on both
        engines, Rust == Python."""
        from weir import Ratio, Volume, units

        def rules(open: weir.Price, high: weir.Price, low: weir.Price, close: weir.Price, volume: Volume,
                  sig: Ratio) -> weir.Orders:
            return weir.Orders(entry=sig, exit=close > 0.0)

        strategies = (Strategy(rules, "inf_units", size=units(np.inf), capital=1e6),
                      Strategy(rules, "inf_units_capped", size=units(np.inf), capital=1e6,
                               capacity=Capacity(None, impact=0.0)))
        df = tc.hand_frame([tc.bar(1.0, v=np.inf, sig=1.0 if i in (0, 2) else 0.0) for i in range(6)])
        engines = ["python", "rust"] if RUST else ["python"]
        for s in strategies:
            got = {}
            for engine in engines:
                b = quiet(s.backtest, df[[n for n, _ in s.inputs]], engine=engine).bars
                with self.subTest(strategy=s.name, engine=engine):
                    self.assertEqual(b["position"].iloc[1], np.inf)   # bought at the open of bar 1
                    self.assertEqual(b["position"].iloc[2], 0.0)      # closed at the next open: flat, not NaN
                    self.assertEqual(b["exit_reason"].iloc[2], tc.EXIT)
                    self.assertEqual(b["position"].iloc[3], np.inf)   # the next trade
                    self.assertEqual(b["position"].iloc[4], 0.0)      # closes flat too
                got[engine] = b.to_numpy()
            if RUST:
                with self.subTest(strategy=s.name, check="rust == python"):
                    self.assertTrue(same(got["rust"], got["python"]))


class TinyVolumes(unittest.TestCase):
    """A delisting close (forced) on a volume so small that ``u / W`` overflows takes D3's participation floor
    of 1, as volume 0 does; ``k = 0`` is no impact at all (never ``0 * inf``); a very large finite participation
    (W = 1e-300) is taken literally. The same bits on both engines."""

    def test_forced_fills(self):
        import pandas as pd
        engines = ["python", "rust"] if RUST else ["python"]
        times = pd.date_range("2024-01-01", periods=4, freq="1min", tz="UTC")
        for w in (5e-324, 1e-300, 0.0):
            for k in (0.0, 0.02):
                s = tc.hand_strategy(units(1000), k=k, sleeves=2)
                fa = tc.hand_frame([tc.bar(10.0, v=np.inf, sig=1.0), tc.bar(10.0, v=np.inf), tc.bar(10.0, v=w)])
                fb = tc.hand_frame([tc.bar(20.0, v=np.inf)] * 4)
                fa.index, fb.index = times[:3], times
                df = pd.concat([fa.assign(inst="A"), fb.assign(inst="B")]).set_index("inst", append=True).sort_index()
                part = 1000.0 / w if w > 0.0 and math.isfinite(1000.0 / w) else 1.0
                px = 10.0 + -1.0 * (0.0 + (0.0 if k == 0.0 else 10.0 * (k * math.sqrt(part))))
                got = {}
                for engine in engines:
                    b = quiet(s.backtest, df, engine=engine)["A"].bars
                    with self.subTest(w=w, k=k, engine=engine):
                        self.assertEqual(b["position"].iloc[2], 0.0)
                        self.assertEqual(b["exit_qty"].iloc[2], -1000.0)
                        self.assertEqual(b["exit_price"].iloc[2], px)
                        self.assertTrue(math.isfinite(b["cash"].iloc[2]))
                    got[engine] = b.to_numpy()
                if RUST:
                    with self.subTest(w=w, k=k, check="rust == python"):
                        self.assertTrue(same(got["rust"], got["python"]))


if __name__ == "__main__":
    unittest.main()
