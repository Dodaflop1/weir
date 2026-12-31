"""Design 0022, phase 2: margin, liquidation and financing in the Rust engine (IR 16).

Phase 1's Python broker is the oracle (``tests/test_margin.py``). Here:

- Rust == Python, bit for bit, on every broker column and on the trade lists
  and ``res.margin``, over phase 1's whole random corpus (single instruments,
  a quarter on a tick grid, panels with sleeves and delistings, with and
  without capacity), and on more strategies on a cent grid.
- Phase 1's checks run again with every backtest and live run on Rust
  (``on_rust``): §8.1's hand cases and the review's, batch == live (Rust's
  stream, its live panel, ``backtest(live.log)`` and the Assembler with late
  ticks), the row schedule, snapshots split at random bars, right after a
  liquidation and mid-trade with financing accrued (taken in Rust, restored in
  Python), causality, the replay of the live intents, each sleeve alone, and a
  sweep.
- Snapshots cross engines both ways with the same bytes, and phase 1's
  snapshot (``tests/golden/snapshots/margin_phase1.weir-state``, Python only)
  restores in both and continues with phase 1's bits.
- Saved programs: ``save()`` writes IR 16, which ``weir-run`` (Rust with no
  Python) runs on one instrument and on a panel, with the same bits.
- The flag word's margin and financing bits are refused below IR 16, and
  their params are checked as §5.2 says.
- The IR 16 goldens still describe ``margin_golden_program`` and hold §8.1's
  cases.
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

import test_margin as tm  # noqa: E402
from test_guarantees import same  # noqa: E402
import weir  # noqa: E402
from weir import WeirWarning, WrongProgramError, engine_py, load_state  # noqa: E402
from weir.compiler import DIVIDENDS_IR_VERSION  # noqa: E402
from weir.orders import Strategy  # noqa: E402

RUST = weir.engine() == "rust"
quiet = tm.quiet
LIQ = tm.LIQ


def _rust(fn):
    def run(self, *args, **kwargs):
        kwargs["engine"] = "rust"
        return fn(self, *args, **kwargs)
    return run


def on_rust(case: unittest.TestCase) -> None:
    """Run every ``Strategy.backtest`` and ``Strategy.live`` of ``case`` on the Rust engine, whatever engine the
    test asks for. Phase 1's corpus is built first, on Python, so the checks compare Rust with Python's results."""
    tm.single_corpus()
    tm.panel_corpus()
    for name in ("backtest", "live"):
        patcher = mock.patch.object(Strategy, name, _rust(getattr(Strategy, name)))
        patcher.start()
        case.addCleanup(patcher.stop)


@unittest.skipUnless(RUST, "the Rust engine is not built")
class RustEqualsPython(unittest.TestCase):
    def check(self, cases):
        n = 0
        for sp, s, df, res in cases:
            r = quiet(s.backtest, df, engine="rust")
            with self.subTest(seed=sp["seed"]):
                self.assertIn("weir.engine_rust", s._programs)
                self.assertEqual(list(r.bars.columns), list(res.bars.columns))
                self.assertTrue(same(r.bars.to_numpy(), res.bars.to_numpy()))
                self.assertTrue(r.trades.equals(res.trades))
                self.assertEqual(r.margin, res.margin)
            n += int(((res.bars["exit_reason"] == LIQ) | (res.bars["exit2_reason"] == LIQ)).sum())
        return n

    def test_single_instruments(self):
        self.assertGreater(self.check(tm.single_corpus()), 200)  # liquidations compared

    def test_panels_with_sleeves(self):
        self.assertGreater(self.check(tm.panel_corpus()), 50)

    def test_with_and_without_capacity(self):
        cases = tm.single_corpus() + tm.panel_corpus()
        self.assertGreaterEqual(sum(sp["capacity"] is not None for sp, *_ in cases), 10)
        self.assertGreaterEqual(sum(sp["tick"] is not None for sp, *_ in cases), 10)

    def test_a_cent_grid(self):
        """Rust == Python on 60 more strategies on a 0.01 grid, which isn't exact in binary: levels land a few
        ulps off a whole tick count there, so 0002's snap and the rounding against the trader decide them."""
        levels = 0
        for seed in range(500, 560):
            sp = dict(tm.draw(seed), tick=0.01, capacity=None)
            s, df = tm.build(sp), tm.single_data(sp)
            a, b = quiet(s.backtest, df, engine="python"), quiet(s.backtest, df, engine="rust")
            with self.subTest(seed=seed):
                self.assertTrue(same(a.bars.to_numpy(), b.bars.to_numpy()))
            levels += int(a.bars["liq_price"].notna().sum())
        self.assertGreater(levels, 3000)

    def test_auto_picks_rust(self):
        sp, s, df, res = tm.single_corpus()[1]
        fresh = tm.build(sp)
        quiet(fresh.backtest, df)
        self.assertEqual(set(fresh._programs), {"weir.engine_rust"})
        self.assertIsNotNone(weir.compiler._engine("auto", fresh.ir))

    def test_sweeps(self):
        """A sweep of margin programs on Rust (process workers started by spawn) equals each setting's own
        backtest on Python."""
        sp, s, df, res = tm.single_corpus()[0]
        sw = quiet(weir.sweep, tm.sweep_make, df, grid={"capital": [10_000.0, 20_000.0]}, engine="rust", workers=2,
                   start_method="spawn", freq=None)
        for i, row in enumerate(sw.settings):
            want = quiet(tm.sweep_make(**row).backtest, df, engine="python").equity.to_numpy()
            with self.subTest(row=i):
                self.assertTrue(same(sw.curve(i).to_numpy(), want))


@unittest.skipUnless(RUST, "the Rust engine is not built")
class RustHand(tm.Hand):
    """§8.1's hand cases and phase 1's review cases, on Rust."""

    def setUp(self):
        on_rust(self)


@unittest.skipUnless(RUST, "the Rust engine is not built")
class RustGuarantees(tm.Guarantees):
    """Batch == live, the live panel and its log, the Assembler with late ticks, the row schedule, snapshots
    (taken in Rust, restored in Python), causality, the replay, each sleeve alone and a sweep, on Rust."""

    def setUp(self):
        on_rust(self)


@unittest.skipUnless(RUST, "the Rust engine is not built")
class RustInvariants(unittest.TestCase):
    """§3.6's invariants on Rust's own runs of the corpus (equal to Python's, so this is belt and braces), and
    Σ funding of a long and a short of the same notional is 0."""

    def setUp(self):
        on_rust(self)

    def test_invariants(self):
        for sp, s, df, _ in tm.single_corpus()[:30]:
            res = quiet(s.backtest, df, engine="python")  # patched: Rust
            with self.subTest(seed=sp["seed"]):
                self.assertEqual(tm.invariant_failures(sp, s, res, df), [])

    test_a_long_and_a_short_pay_opposite_funding = tm.Corpus.test_a_long_and_a_short_pay_opposite_funding


@unittest.skipUnless(RUST, "the Rust engine is not built")
class Snapshots(unittest.TestCase):
    def test_both_engines_write_the_same_bytes_and_restore_each_other(self):
        """At a random bar, a right-after-liquidation bar and a mid-trade bar with financing accrued: the
        Python and Rust snapshots are the same bytes, and each restores in the other engine and continues with
        the same bits."""
        rng = np.random.default_rng(11)
        splits = 0
        for sp, s, df, res in tm.single_corpus()[:24]:
            b = res.bars
            liq = np.flatnonzero(((b["exit_reason"] == LIQ) | (b["exit2_reason"] == LIQ)).to_numpy())
            held = np.flatnonzero((b["position"] != 0).to_numpy() & (b["funding"] != 0).to_numpy())
            ks = {int(rng.integers(1, len(df)))}
            ks |= {int(x) + 1 for x in (liq[:1].tolist() + held[len(held) // 2:][:1].tolist()) if x + 1 < len(df)}
            for k in sorted(ks):
                py, rs = s.live(engine="python"), s.live(engine="rust")
                quiet(py.warmup, df.iloc[:k])
                quiet(rs.warmup, df.iloc[:k])
                with self.subTest(seed=sp["seed"], k=k):
                    self.assertEqual(py.state_bytes(), rs.state_bytes())
                    for frm, to in (("python", "rust"), ("rust", "python")):
                        state = (py if frm == "python" else rs).state_bytes()
                        again = load_state(s, state, engine=to)
                        rest = quiet(again.warmup, df.iloc[k:])
                        self.assertTrue(same(tm.matrix(rest), tm.matrix(res)[k:]), f"{frm} -> {to}")
                splits += 1
        self.assertGreater(splits, 50)

    def test_a_phase_1_snapshot_restores(self):
        """``tests/golden/snapshots/margin_phase1.weir-state`` was written by design 0022's phase 1 (main before
        LUC-110, Python only); both engines restore it and continue with the bars phase 1 recorded."""
        import margin_golden_program as g
        snaps = os.path.join(HERE, "golden", "snapshots")
        with open(os.path.join(snaps, "margin_phase1.weir-state"), "rb") as f:
            state = f.read()
        with open(os.path.join(snaps, "margin_phase1.bars"), encoding="utf-8") as f:
            want = np.array([[_unhex(v) for v in ln.split()] for ln in f if not ln.startswith("#")])
        s, df = g.strategy(), g.frame()
        df = df.assign(_t=df.index)
        rows = df[[n for n, _ in s.inputs]].to_dict("records")[g.SPLIT:]
        self.assertEqual(len(rows), len(want))
        # the file holds phase 1's `bar_columns`; design 0036's came later, empty for a broker without them
        cols = [c for c in s.bar_columns if c not in engine_py.ENTRY_ORDER_OUTPUT_NAMES]
        for engine in ["python", "rust"]:
            live = load_state(s, state, engine=engine)
            got = np.array([[st.values[c] for c in cols] for st in (live.update(**r) for r in rows)])
            with self.subTest(engine=engine):
                self.assertTrue(same(got, want))

    def test_a_snapshot_of_a_program_without_margin_is_refused(self):
        """The fingerprint covers the margin block: a margin program's snapshot can't restore into the same
        strategy without margin, on either engine."""
        sp, s, df, res = tm.single_corpus()[2]
        self.assertIsNotNone(sp["margin"])
        live = s.live(engine="rust")
        quiet(live.warmup, df.iloc[:20])
        plain = tm.build(dict(sp, margin=None, im=False, mm=False))
        for engine in ("python", "rust"):
            with self.subTest(engine=engine), self.assertRaises(WrongProgramError):
                load_state(plain, live.state_bytes(), engine=engine)


@unittest.skipUnless(RUST, "the Rust engine is not built")
class Saved(unittest.TestCase):
    """IR 16 saved in Python, run by ``weir-run`` (Rust, no Python): the same bits."""

    def setUp(self):
        import test_saved
        if test_saved.weir_run_path() is None:
            self.skipTest("weir-run is not built")
        self.saved = test_saved
        self.tmp = tempfile.mkdtemp(prefix="weir-margin-")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_one_instrument(self):
        for sp, s, df, res in tm.single_corpus()[:12]:
            path = os.path.join(self.tmp, f"{s.name}.weir-ir")
            s.save(path)
            with open(path) as f:
                self.assertTrue(f.read().startswith("weir-ir 16\n"))
            arrays, _ = s._columns(df, {})
            live, batch = self.saved.run(path, arrays), self.saved.run(path, arrays, "--backtest")
            want = quiet(s._program(None).batch, arrays)
            with self.subTest(seed=sp["seed"]):
                self.assertTrue(same(live, batch))
                self.assertTrue(same(live, np.asarray(want)))

    def test_panels(self):
        parity = self.saved.PanelParity("test_random_panel_programs")
        parity.tmp = self.tmp
        for sp, s, df, res in tm.panel_corpus()[:5]:
            with self.subTest(seed=sp["seed"]):
                parity.check(s, df)


@unittest.skipUnless(RUST, "the Rust engine is not built")
class FlagWord(unittest.TestCase):
    """The broker flag word's margin and financing bits (design 0022, §5.1), parsed whole by the Rust engine:
    every count from the word, the params checked as §5.2 says."""

    def setUp(self):
        self.s = tm.hand([tm.bar(100), tm.bar(100)], margin=tm.M(0.5, 0.1, 1.0, maintenance_short=0.2),
                         borrow_pct=5.0, funding_pct=0.01, funding_every="8h", bar="1h")[0]
        self.text = self.s.ir.to_text()
        self.line = next(ln for ln in self.text.splitlines() if ln.startswith("broker "))
        self.tokens = self.line.split()
        self.first = 3 + int(self.tokens[1])  # broker, nargs, the args, nparams

    def refused(self, text) -> str:
        from weir import engine_rust
        with self.assertRaises(RuntimeError) as e:
            engine_rust.RustProgram(self.s.ir, text)
        return str(e.exception)

    def edited(self, i, value, header=None) -> str:
        """The program with param ``i`` of its broker line (counting from the first param) set to ``value``."""
        tok = list(self.tokens)
        tok[self.first + i] = value
        text = self.text.replace(self.line, " ".join(tok))
        return text.replace("weir-ir 16\n", header) if header else text

    def test_the_saved_line(self):
        self.assertTrue(self.text.startswith("weir-ir 16\n"))
        self.assertEqual(self.tokens[1], "16")                       # 11 args + margin's 2 + financing's 3
        self.assertEqual(self.tokens[self.first - 1], "29")          # 15 + the tick pair + the word + 6 + 5
        self.assertEqual(self.tokens[self.first + 15:self.first + 18], ["0", "0", "12"])
        from weir import engine_rust
        self.assertEqual(engine_rust.RustProgram(self.s.ir, self.text).n_out, len(self.s.ir.outputs))

    def test_margin_and_financing_need_ir_16(self):
        for word, what in (("12", "bit 2, margin (design 0022), needs IR 16 or later (this file is IR 15)"),
                           ("8", "bit 3, financing (design 0022), needs IR 16 or later (this file is IR 15)")):
            with self.subTest(word=word):
                self.assertIn(what, self.refused(self.edited(17, word, "weir-ir 15\n")))

    def test_bits_this_engine_doesnt_run(self):
        for word, needs in (("14", "bit 1, split adjustment (design 0020), needs IR 18"),
                            ("28", f"bit 4, cash dividends (design 0020), needs IR {DIVIDENDS_IR_VERSION}"),
                            ("44", "bit 5, worst fill (design 0026), isn't in any IR"),
                            ("76", "bit 6, delay (design 0026), isn't in any IR"),
                            ("140", "bit 7, entry orders (design 0036), needs IR 19"),
                            ("268", "bit 8, percent costs (design 0039), needs IR 21"),
                            ("524", "bit 9, trade management (design 0036), needs IR 22"),
                            ("1036", "bit 10, cost series (design 0039), needs IR 23")):
            with self.subTest(word=word):
                self.assertIn(needs, self.refused(self.edited(17, word)))
        self.assertIn("bit 11, account rules (design 0037), needs IR 25", self.refused(self.edited(17, "2060")))
        self.assertIn("bit 13, funding on a part-filled exit's rest (LUC-178), needs IR 27",
                      self.refused(self.edited(17, "8204")))
        self.assertIn("needs IR 29", self.refused(self.edited(17, "16396")))  # sizing (design 0036, phase 3)
        self.assertIn("reserved bits (0x20000)", self.refused(self.edited(17, "131084")))

    def test_counts_follow_the_word(self):
        # the word says margin and financing (11 more params): margin alone would need 6, so the line is wrong
        self.assertIn("has 24 params, not 29", self.refused(self.edited(17, "4")))
        self.assertIn("has 23 params, not 29", self.refused(self.edited(17, "8")))
        # capacity too: 3 more params the line doesn't have
        self.assertIn("has 32 params, not 29", self.refused(self.edited(17, "13")))

    def test_params_are_checked(self):
        m, f = 18, 24  # the first margin and financing params
        for i, bad, what in ((m, "0.0", "initial margin"), (m, "nan", "initial margin"), (m, "inf", "initial margin"),
                             (m + 1, "0.6", "maintenance margin above"), (m + 1, "1.0", "maintenance margin"),
                             (m + 1, "-0.1", "maintenance margin"), (m + 2, "0.0", "initial margin for shorts"),
                             (m + 3, "0.9", "maintenance margin above"), (m + 4, "-0.01", "liquidation fee"),
                             (m + 4, "nan", "liquidation fee"), (m + 5, "0.5", "deficit rule"),
                             (m + 5, "2.0", "deficit rule"), (f, "-0.05", "borrow rate"), (f + 1, "nan", "carry rate"),
                             (f + 2, "inf", "funding rate"), (f + 3, "0.0", "positive funding interval"),
                             (f + 3, "1.5", "funding interval"), (f + 4, "0.0", "positive funding interval"),
                             (f + 4, "-1.0", "bar length"), (f + 4, "9007199254740992", "bar length")):
            with self.subTest(param=i, value=bad):
                self.assertIn(what, self.refused(self.edited(i, bad)))
        from weir import engine_rust
        for i, ok in ((m + 2, "nan"), (m + 5, "1.0"), (f + 2, "-0.0003"), (f, "4.0")):
            with self.subTest(param=i, value=ok):
                engine_rust.RustProgram(self.s.ir, self.edited(i, ok))


def _unhex(v: str) -> float:
    return float(np.uint64(int(v, 16)).view(np.float64))


class Goldens(unittest.TestCase):
    """``tests/golden/v16_margin*`` (IR 16) were written once from ``margin_golden_program`` by the Python
    engine: its programs and data still match them, and they hold §8.1's cases. (``cargo test`` checks that
    Rust reproduces them, split by snapshots too, and that Rust's planted bugs are caught by them.)"""

    def lines(self, name):
        with open(os.path.join(HERE, "golden", name), encoding="utf-8") as f:
            return [ln for ln in f if not ln.startswith("#")]

    def strip(self, text):
        return [ln for ln in text.splitlines() if not ln.startswith(("#", "writer "))]

    def counts(self, res):
        b = res.bars
        liq1, liq2 = b["exit_reason"] == LIQ, b["exit2_reason"] == LIQ
        return {"liquidations": int(liq1.sum() + liq2.sum()), "after reversals": int(liq2.sum()),
                "on fill bars": int(((liq1 | liq2) & b["entry_price"].notna()).sum()),
                "past bankruptcy": int(((liq1 | liq2) & ((b["cash"] < 0) | (b["forgiven"] > 0))).sum()),
                "capped": int((b["margin_capped"] != 0).sum()), "clamped": int((b["margin_clamped"] != 0).sum()),
                "refused": int((b["borrow_refused"] != 0).sum()), "forgiven": int((b["forgiven"] > 0).sum()),
                "funding bars": int((b["funding"].diff().fillna(0) != 0).sum()),
                "borrow bars": int((b["borrow"].diff().fillna(0) != 0).sum()),
                "carry bars": int((b["carry"].diff().fillna(0) != 0).sum())}

    def test_one_instrument(self):
        import margin_golden_program as g
        s, cols = g.columns()
        with open(os.path.join(HERE, "golden", "v16_margin.weir-ir"), encoding="utf-8") as f:
            self.assertEqual(self.strip(f.read()), self.strip(s.saved_ir()))
        out = np.asarray(quiet(s._program(None).batch, cols))
        golden = self.lines("v16_margin.golden")
        self.assertEqual(len(golden), g.ROWS)
        for i, line in enumerate(golden):
            ins, outs = line.split("->")
            self.assertTrue(same(np.array([_unhex(v) for v in ins.split()]), np.array([c[i] for c in cols])), i)
            self.assertTrue(same(np.array([_unhex(v) for v in outs.split()]), out[:, i]), i)
        res = quiet(s.backtest, g.frame(), engine="python")
        c = self.counts(res)
        self.assertGreaterEqual(c["liquidations"], 10)
        for k in ("on fill bars", "past bankruptcy"):
            self.assertGreaterEqual(c[k], 1, k)
        for k in ("capped", "clamped"):
            self.assertGreaterEqual(c[k], 20, k)
        self.assertGreaterEqual(c["refused"], 3)
        for k in ("funding bars", "borrow bars", "carry bars"):
            self.assertGreaterEqual(c[k], 20, k)
        self.assertGreaterEqual(int(g.frame()["open"].isna().sum()), 3)  # bars without prices
        self.assertGreaterEqual(int((res.trades["reason"] == "stop").sum()), 1)
        self.assertGreaterEqual(int((res.trades["reason"] == "close").sum()), 5)

    def test_panel(self):
        import margin_golden_program as g
        from before_ir27 import before_ir27
        with before_ir27():  # IR 16, as it was saved (LUC-178)
            s, grids, presence = g.panel_columns()
        with open(os.path.join(HERE, "golden", "v16_margin_panel.weir-ir"), encoding="utf-8") as f:
            self.assertEqual(self.strip(f.read()), self.strip(s.saved_ir()))
        cube = np.asarray(quiet(s._program(None).batch_panel, grids, presence))
        golden = self.lines("v16_margin_panel.panel-golden")
        self.assertEqual(golden[0].split(), ["lanes", str(g.LANES), "rows", str(presence.shape[0])])
        self.assertEqual(len(golden) - 1, int(presence.sum()))
        for line in golden[1:]:
            at, rest = line.split(":")
            r, lane = map(int, at.split())
            ins, outs = rest.split("->")
            self.assertTrue(same(np.array([_unhex(x) for x in ins.split()]), np.array([c[r, lane] for c in grids])))
            self.assertTrue(same(np.array([_unhex(x) for x in outs.split()]), cube[:, r, lane]))
        res = quiet(s.backtest, g.panel_frame(), engine="python")
        c = self.counts(res)
        self.assertGreaterEqual(c["liquidations"], 20)
        for k in ("after reversals", "on fill bars", "forgiven"):
            self.assertGreaterEqual(c[k], 1, k)
        self.assertGreaterEqual(res.capacity["over_cap"], 2)  # liquidations forced over the cap
        self.assertGreaterEqual(int((presence.argmax(axis=0) > 0).sum()), 1)        # a lane listing late
        self.assertGreaterEqual(int((presence[::-1].argmax(axis=0) > 0).sum()), 3)  # and delisting early


@unittest.skipUnless(RUST, "the Rust engine is not built")
class Warnings(unittest.TestCase):
    def test_margin_warnings_on_rust(self):
        """W0914 (an entry cut) and W0916 (a clamped series value) once each, and ``res.margin`` the same as
        Python's."""
        rows = [tm.bar(100, sig=1, im_=-1.0), tm.bar(100), tm.bar(100)]
        got = {}
        for engine in ("rust", "python"):
            s, df, _ = tm.hand(rows, size=weir.percent_of_equity(300), margin=tm.M(0.5, 0.1))
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                res = s.backtest(df, engine=engine)
            msgs = [str(x.message) for x in w if issubclass(x.category, WeirWarning)]
            with self.subTest(engine=engine):
                self.assertEqual(sum("W0914" in m for m in msgs), 1)
                self.assertEqual(sum("W0916" in m for m in msgs), 1)
            got[engine] = res.margin
        self.assertEqual(got["rust"], got["python"])
        self.assertEqual(got["rust"]["capped"], 1)


class Bounds(unittest.TestCase):
    """No input panics the broker: extreme prices, rates and series on both engines give the same bits."""

    @unittest.skipUnless(RUST, "the Rust engine is not built")
    def test_extremes(self):
        big, tiny = 1e300, 5e-324
        rows = [tm.bar(100, sig=-1, im_=tiny, mm_=big, brw_=big, fund_=big), tm.bar(big, big, tiny, 1.0, sig=1),
                tm.bar(tiny, big, tiny, tiny, im_=math.nan, fund_=-big), tm.bar(1.0, 2.0, 0.5, 1.5, sig=-1),
                tm.bar(math.inf, math.inf, 1.0, 1.0), tm.bar(1.0, brw_=math.nan, fund_=math.nan), tm.bar(1.0)]
        for margin in (tm.M(1e-9, 0.0, 0.0), tm.M(3.0, 0.999, 50.0, deficit="forgive")):
            s, df, _ = tm.hand(rows, size=weir.percent_of_equity(1e6), margin=margin, borrow_pct=1e6, cash_pct=1e6,
                               funding_pct=1e3, funding_every="1D", bar="1D")
            a, b = quiet(s.backtest, df, engine="python"), quiet(s.backtest, df, engine="rust")
            with self.subTest(margin=margin):
                self.assertTrue(same(a.bars.to_numpy(), b.bars.to_numpy()))


if __name__ == "__main__":
    unittest.main()
