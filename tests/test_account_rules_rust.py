"""Design 0037, phase 2: account rules in the Rust engine and the saved format (IR 25).

- Compatibility: programs without ``account_rules=`` keep their IR version, text, fingerprint, outputs, trades and
  snapshots on both engines, every ``weir explain`` entry is unchanged, and strategies with account rules compute
  on Rust what they computed on Python on main (``account_rules_rust_compat.py``, a fixture written on main before
  this phase).
- Rust == Python, bit for bit, on every output and the trade table: phase 1's corpus (160 random runs biased so that
  every rule fires), its strategies using every feature of the parallel designs, and the goldens' programs.
- §8.1's hand cases on the Python engine too (phase 1's module runs them on the engine ``auto`` picks, Rust).
- Snapshots: the same bytes from both engines at random bars (mid-day, with a trailing peak, right after a breach),
  each restored in the other engine and continued bit for bit; batch == live on both.
- The saved file: IR 25, the calendar table and, for ``flat_by="HH:MM"``, the ``flatby`` table of D13 (the flat-by
  instants, so that the engine does no time-zone arithmetic), which Rust checks as it loads.
- The goldens ``tests/golden/v25_account_*`` (written once by the Python engine): their programs and data still
  match them, and they hold what §8 asks (``cargo test`` checks that Rust reproduces them, split by snapshots too,
  and that Rust's planted bugs are each caught by them).
- A row outside the rules' calendar table: the same error from both engines, in a backtest and live.
"""

import json
import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

from test_guarantees import same  # noqa: E402
import weir  # noqa: E402
from weir import WeirWarning, engine_py, load_state  # noqa: E402

import test_account_rules as P  # noqa: E402
from test_account_rules import corpus, live_rows, matrix, quiet, wide  # noqa: E402

E = engine_py
RUST = weir.engine() == "rust"


def _trades(res):
    t = res.trades
    return t.select_dtypes("number").to_numpy(dtype=float), [str(x) for x in t["reason"]]


@unittest.skipUnless(RUST, "the Rust engine is not built")
class Compatibility(unittest.TestCase):
    def test_the_fixture_written_on_main(self):
        """Programs without account rules and every explain entry are unchanged; strategies with account rules
        give, on Rust (``engine="auto"``) and on Python, the bits Python gave on main."""
        import account_rules_rust_compat as compat
        with open(os.path.join(HERE, "fixtures", "account_rules_rust_compat.json")) as f:
            before = json.load(f)
        # fresh_compat's calendar draws depend on whether exchange_calendars is installed: the fixture holds both
        # sets (p1_signal_cal_xc*, p1_signal_cal_noxc*), each recorded on main, and the environment's is compared
        import test_calendars
        other = "p1_signal_cal_noxc" if test_calendars.xc is not None else "p1_signal_cal_xc"
        before = {k: v for k, v in before.items() if not k.startswith(other)}
        now = json.loads(json.dumps(compat.digests(), default=lambda v: None if v != v else v))
        # design 0020's phase 3 (#171), merged since, adds W0219's explanation (a split pushed twice)
        new = {"explain_W0219"}
        # design 0038's phases 1 (#172) and 2, merged since, add their codes' explanations (futures chains and rolls)
        new |= {f"explain_W0{c}" for c in (240, 241, 242, 964, 965, 966, 967, 968, 969)}
        new.add("explain_W0977")  # design 0030's phase 2, merged since: a score's interval assumes independence
        new |= {"explain_" + c for c in ("W0108", "W0109", "W0110", "W0978", "W0979", "W0981", "W0982")}  # design 0030: training sets
        new |= {f"explain_W0{c}" for c in (226, 227, 228, 229, 921, 922)}  # design 0024: cross-sectional research
        new |= {"explain_W0923", "explain_W0924"}  # design 0026's fragility report (phase 1)
        new.add("explain_W0243")  # design 0038's phase 3: a chain that disagrees with the program's table
        new.add("explain_W0980")  # LUC-165: an old exchange_calendars closes the CME day late
        new.add("explain_W0948")  # LUC-179: a paper run's bars that never came
        new |= {"explain_W0945", "explain_W0946"}  # design 0031: real fills against the model's
        new |= {f"explain_W0{c}" for c in (925, 926, 927, 928, 929)}  # design 0027's dataset ledger
        new |= {f"explain_{c}" for c in ("W0233", "W0952", "W0953", "W0954")}  # design 0036's phase 3: sizing
        new |= {f"explain_{c}" for c in ("W0230", "W0231")}  # design 0036's phase 4: trade state
        new |= {f"explain_{c}" for c in ("W0956",)}  # design 0036's phase 5: scaling
        new |= {f"explain_{c}" for c in ("W0949", "W0957")}  # design 0036, §18: a trade without its stop, a dead entry
        new.add("explain_W0947")  # design 0034, phase 3: a run that was halted
        new.add("explain_W0985")  # design 0034, phase 3: a position without its stop
        new.add("explain_W0986")  # design 0034, phase 3: the broker's position isn't the record's
        new |= {"explain_W0917", "explain_W0919"}  # the documentation check before 0.9.0: two live warnings had no explanation
        new |= {f"explain_W0{c}" for c in (937, 938, 939, 983, 984)}  # how a table is laid out
        new |= {"explain_W0935", "explain_W0936"}  # design 0028's calendar checks (phase 2)
        self.assertEqual(sorted(set(now) ^ set(before)), sorted(new))
        now = {k: v for k, v in now.items() if k not in new}
        # and rewords W0217's (its warning now covers rolls only: the broker rescales across splits)
        changed = sorted(k for k in before if now[k] != before[k])
        # LUC-150, merged since: W0220's and W0221's explanations name where `restated=` really is
        # design 0020's phase 5, merged since: W0214 to W0216 say what a back-adjusted price may do
        # W0232, W0405: design 0036's phase 5 adds a paragraph to each: test_scaling checks the rest
        # the documentation check before 0.9.0 corrects these explanations; W0209 says when a Category must hold codes
        # W0913 names liquidations too (0022 §13); W0903: a tick the live panel already had; W0930 to W0933, the data
        # checks', say that a signal skips them
        reworded = {f"explain_W{c:04}" for c in (105, 209, 212, 214, 215, 216, 301, 401, 402, 501, 934, 903, 913, 930, 931, 932, 933)}
        self.assertEqual(changed, sorted({"explain_W0217", "explain_W0220", "explain_W0221", "explain_W0232", "explain_W0405"} | reworded))
        before = {k: v for k, v in before.items() if k not in changed}
        for k, d in before.items():
            with self.subTest(k=k):
                self.assertEqual(now[k], d)
        for engine in ("python", "rust"):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                got = compat.account_digests(engine)
            for k, d in got.items():
                with self.subTest(engine=engine, k=k):
                    self.assertEqual(d, {f: before[k][f] for f in d})


@unittest.skipUnless(RUST, "the Rust engine is not built")
class RustEqualsPython(unittest.TestCase):
    def check(self, s, df, what):
        a = quiet(s.backtest, df, engine="python")
        b = quiet(s.backtest, df, engine="rust")
        cols = list(s.output_names)
        self.assertTrue(same(a.bars[cols].to_numpy(dtype=float), b.bars[cols].to_numpy(dtype=float)), what)
        (ta, ra), (tb, rb) = _trades(a), _trades(b)
        self.assertTrue(same(ta, tb), what)
        self.assertEqual(ra, rb, what)
        self.assertEqual(str(a.evaluation), str(b.evaluation), what)

    def test_the_corpus(self):
        """Phase 1's corpus: 120 general runs and 40 biased to tight intraday trails on wide bars, over 24/7, CME
        and NYSE-like calendars, on and off tick grids, with gaps, rows without prices and jumps."""
        for sp, s, df, _ in corpus():
            with self.subTest(seed=sp["seed"]):
                self.check(s, df, sp["seed"])

    def test_every_feature(self):
        """Phase 1's strategies with stop and stop-limit entries, fill-bar brackets, trails, breakevens, percent
        costs, a cost series and a timetable (bits 10 and 11 together), margin, financing, market-on-close and
        "reverse", with rules that bind and rules that never do."""
        for seed in range(P.N_WIDE):
            for tight in (True, False):
                s, df = wide(seed, tight)
                with self.subTest(seed=seed, tight=tight):
                    self.check(s, df, (seed, tight))

    def test_the_goldens_programs(self):
        import account_rules_golden_program as g
        for name in g.GOLDENS:
            s, df, _ = g.columns(name)
            with self.subTest(name=name):
                self.check(s, df, name)


class HandOnPython(P.Hand):
    """§8.1's hand cases on the Python engine (phase 1's module runs them on Rust where it is built)."""

    def setUp(self):
        patch = P.python_only()
        patch.start()
        self.addCleanup(patch.stop)


class MoreHandOnPython(P.MoreHand):
    def setUp(self):
        patch = P.python_only()
        patch.start()
        self.addCleanup(patch.stop)


@unittest.skipUnless(RUST, "the Rust engine is not built")
class Snapshots(unittest.TestCase):
    def test_the_same_bytes_from_both_engines_restored_in_the_other(self):
        """Live on each engine to a random bar (and to bars right after a breach, and mid-day with a position
        open): the same snapshot bytes, each restored in the other engine and continued to the end with the
        backtest's bits; and batch == live on both engines."""
        rng = np.random.default_rng(37)
        runs = [c for c in corpus() if c[0]["seed"] % 4 == 0]
        for sp, s, df, res in runs:
            full = matrix(res)
            b = res.bars
            hits = np.flatnonzero(b["eval_event"].to_numpy() > 0)
            held = np.flatnonzero((b["position"].to_numpy() != 0) & (b["eval_state"].to_numpy() == E.S_ACTIVE))
            cuts = [int(rng.integers(1, len(df)))]
            cuts += [int(hits[0]) + 1] if len(hits) and hits[0] + 1 < len(df) else []
            cuts += [int(held[len(held) // 2]) + 1] if len(held) and held[len(held) // 2] + 1 < len(df) else []
            rows = live_rows(s, df)
            for k in cuts:
                snaps = {}
                for engine in ("python", "rust"):
                    live = s.live(engine=engine)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", WeirWarning)
                        steps = [live.update(**r) for r in rows[:k]]
                    got = np.array([[st.values[c] for c in s.bar_columns] for st in steps], dtype=float)
                    with self.subTest(seed=sp["seed"], k=k, engine=engine):
                        self.assertTrue(same(got, full[:k]))
                    snaps[engine] = live.state_bytes()
                with self.subTest(seed=sp["seed"], k=k):
                    self.assertEqual(snaps["python"], snaps["rust"])
                for saved, engine in (("python", "rust"), ("rust", "python")):
                    restored = load_state(s, snaps[saved], engine=engine)
                    rest = quiet(restored.warmup, df.iloc[k:])
                    with self.subTest(seed=sp["seed"], k=k, saved=saved, engine=engine):
                        self.assertTrue(same(matrix(rest), full[k:]))


class SavedFile(unittest.TestCase):
    def golden(self, name):
        import account_rules_golden_program as g
        return g.columns(name)

    def test_ir_25_with_the_calendar_and_flat_by_tables(self):
        """``save()`` and ``to_text()`` write IR 25; the calendar table the rules read, and for
        ``flat_by="HH:MM"`` a ``flatby`` table of that calendar and time whose entries give each session's flat-by
        instant as the Python broker computes it."""
        from weir import calendars
        s, _, _ = self.golden("v25_account_rules")
        text = s.saved_ir()
        self.assertTrue(text.startswith("weir-ir 25\n"))
        self.assertTrue(s.ir.to_text().startswith("weir-ir 25\n"))
        lines = text.splitlines()
        head = next(ln for ln in lines if ln.startswith("flatby "))
        self.assertEqual(head.split()[:4], ["flatby", "0", "0", str(14 * 3_600_000_000 + 45 * 60_000_000)])
        table = calendars.table("1D", s.account_rules.calendar)
        entries = calendars.flat_entries(table, 14 * 3_600_000_000 + 45 * 60_000_000)
        self.assertEqual(int(head.split()[4]), len(entries))
        self.assertEqual(entries[0][0], int(table.bounds()[0]))
        # the early close (12:15) flattens at its close; other sessions 75 minutes before theirs
        self.assertEqual(sorted({b for _, b in entries}), [0, 75 * 60_000_000])
        z = calendars.zone(table.calendar.tz)
        starts, ends, _ = table.arrays()
        for a, e in zip(starts, ends):
            before = next(b for f, b in reversed(entries) if f <= a)
            want = float(min(float(calendars.next_local_time(a, 14 * 3_600_000_000 + 45 * 60_000_000, z)), e))
            self.assertEqual(e - before, want)
        for name in ("v25_account_eod", "v25_account_worst", "v25_account_cases"):
            s, _, _ = self.golden(name)
            self.assertFalse(any(ln.startswith("flatby ") for ln in s.saved_ir().splitlines()), name)

    @unittest.skipUnless(RUST, "the Rust engine is not built")
    def test_rust_checks_the_file(self):
        """A broken flat-by table, a broker naming a table or a flat-by time the file doesn't have, a bad account
        param, an account block in an IR 24 file, or a clock that isn't a timestamp input: refused at load."""
        from weir import engine_rust as er
        s, _, _ = self.golden("v25_account_rules")
        text = s.saved_ir()
        er.RustProgram(s.ir, text)
        lines = text.splitlines()
        i = next(j for j, ln in enumerate(lines) if ln.startswith("flatby "))
        j = next(k for k, ln in enumerate(lines) if ln.startswith("broker "))
        broker = lines[j].split()

        def refused(new_lines, why):
            with self.subTest(why=why), self.assertRaises(RuntimeError) as cm:
                er.RustProgram(s.ir, "\n".join(new_lines) + "\n")
            return str(cm.exception)

        head = lines[i].split()
        bad = list(lines)
        bad[i + 1] = "from 0 0"
        self.assertIn("flat-by", refused(bad, "a first entry before the table"))
        bad = list(lines)
        bad[i] = " ".join(head[:3] + [str(int(head[3]) + 60_000_000)] + head[4:])
        self.assertIn("no flat-by table", refused(bad, "another time of day"))
        bad = list(lines)
        bad[i] = " ".join(head[:2] + ["3"] + head[3:])
        self.assertIn("calendar 3 is not declared", refused(bad, "no such calendar"))
        bad = list(lines)
        bad[i + 2] = bad[i + 1]
        refused(bad, "entries out of order")
        n_params = int(broker[2 + int(broker[1])])
        at = 3 + int(broker[1]) + n_params - 18  # the account block's first param
        for k, v, why in ((at + 8, "3.0", "trail 3"), (at + 9, "1.0", "a lock below capital - dd"),
                          (at + 17, "0.0", "bar 0"), (at + 1, "5.0", "calendar 5")):
            bad = list(lines)
            tok = list(broker)
            tok[k] = v
            bad[j] = " ".join(tok)
            refused(bad, why)
        bad = list(lines)
        bad[0] = "weir-ir 24"
        self.assertIn("IR 25", refused(bad, "IR 24"))

    @unittest.skipUnless(RUST, "the Rust engine is not built")
    def test_the_saved_file_runs_in_rust_as_in_python(self):
        """The saved file, loaded as Rust loads it, gives Python's bits and the same fingerprint."""
        from weir import engine_rust as er
        for name in ("v25_account_rules", "v25_account_eod"):
            s, _, cols = self.golden(name)
            prog = er.RustProgram(s.ir, s.saved_ir())
            py = s._program(None)
            with self.subTest(name=name):
                self.assertEqual(prog.fingerprint, py.fingerprint)
                self.assertTrue(same(np.asarray(prog.batch(cols)), np.asarray(quiet(py.batch, cols))))


class Goldens(unittest.TestCase):
    """``tests/golden/v25_account_*`` (IR 25) were written once from ``account_rules_golden_program`` by the Python
    engine: its programs and data still match them, and they hold what §8 asks."""

    def lines(self, name):
        with open(os.path.join(HERE, "golden", name), encoding="utf-8") as f:
            return [ln for ln in f if not ln.startswith("#")]

    def strip(self, text):
        return [ln for ln in text.splitlines() if not ln.startswith(("#", "writer "))]

    def test_the_files_describe_the_programs(self):
        import account_rules_golden_program as g
        from test_margin_rust import _unhex
        for name in g.GOLDENS:
            s, df, cols = g.columns(name)
            with open(os.path.join(HERE, "golden", f"{name}.weir-ir"), encoding="utf-8") as f:
                self.assertEqual(self.strip(f.read()), self.strip(s.saved_ir()), name)
            out = np.asarray(quiet(s._program(None).batch, cols))
            golden = self.lines(f"{name}.golden")
            self.assertEqual(len(golden), len(df), name)
            for i, line in enumerate(golden):
                ins, outs = line.split("->")
                self.assertTrue(same(np.array([_unhex(v) for v in ins.split()]), np.array([c[i] for c in cols])),
                                (name, i))
                self.assertTrue(same(np.array([_unhex(v) for v in outs.split()]), out[:, i]), (name, i))

    def test_they_hold_what_section_8_asks(self):
        """Every rule fires somewhere in them: daily pauses, failures, a pass that stops and one that continues,
        account and flat-by flattens (one after a gap), cut and refused entries, ambiguous bars of both kinds,
        a breach on a reversal's closing leg, a borrow breach flattened after the day roll, the lock binding, and
        days closed late."""
        import account_rules_golden_program as g
        b = {name: quiet(g.columns(name)[0].backtest, g.columns(name)[1], engine="python").bars for name in g.GOLDENS}
        allb = pd.concat(b.values())
        ev, reason = allb["eval_event"], allb["exit_reason"]
        self.assertGreaterEqual(int((ev == E.EV_DAILY).sum()), 10)
        self.assertGreaterEqual(int((ev == E.EV_DRAWDOWN).sum()), 2)
        self.assertGreaterEqual(int((ev == E.EV_PASS).sum()), 2)
        self.assertIn(E.S_PASSED, set(b["v25_account_eod"]["eval_state"]))
        self.assertGreaterEqual(int((reason == E.ACCOUNT_EXIT).sum()), 10)
        self.assertGreaterEqual(int((reason == E.FLAT_TIME).sum()), 5)
        self.assertGreaterEqual(int(allb["flat_gap"].sum()), 1)
        self.assertGreaterEqual(int(allb["rule_cut"].sum()), 20)
        self.assertGreaterEqual(int(allb["rule_refused"].sum()), 50)
        self.assertGreaterEqual(int((allb["rule_ambiguous"] == 1).sum()), 2)
        self.assertGreaterEqual(int((allb["rule_ambiguous"] == 2).sum()), 2)
        c = b["v25_account_cases"]
        self.assertTrue(((c["exit_reason"] == E.REVERSE) & (c["eval_event"] == E.EV_DAILY)
                         & (c["position"] == 0.0)).any())        # the reversal's new leg not opened
        self.assertTrue(((c["exit_reason"] == E.ACCOUNT_EXIT) & (c["eval_day"] == 4.0)).any())
        self.assertTrue((c["dd_threshold"] == 50_000.0).any() and (c["equity"] > 52_000.0).any())


@unittest.skipUnless(RUST, "the Rust engine is not built")
class Range(unittest.TestCase):
    def test_warm_up_rows_before_the_calendar(self):
        """Rows before ``start=`` look up no day, so they may lie before the calendar (phase 1's behaviour): both
        engines run them, give the same bits in a backtest and live, and still refuse a row at or after the start
        outside the calendar."""
        import account_rules_golden_program as g
        s, df = g.eod_strategy(), g.eod_frame()     # start="2024-03-06 12:00", a calendar over 2024 and 2025
        warm = df.iloc[:60].copy()
        warm.index = warm.index - pd.Timedelta(days=1_000)  # 2021
        data = pd.concat([warm, df])
        res = {e: quiet(s.backtest, data, engine=e) for e in ("python", "rust")}
        self.assertTrue(same(matrix(res["python"]), matrix(res["rust"])))
        self.assertEqual(str(res["python"].evaluation), str(res["rust"].evaluation))
        self.assertTrue((res["rust"].bars["eval_state"].iloc[:60] == E.S_WAIT).all())
        for engine in ("python", "rust"):
            live = s.live(engine=engine)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", WeirWarning)
                steps = [live.update(**r) for r in live_rows(s, data)]
            got = np.array([[st.values[c] for c in s.bar_columns] for st in steps], dtype=float)
            with self.subTest(engine=engine):
                self.assertTrue(same(got, matrix(res["rust"])))
        late = data.copy()
        late.index = late.index.where(np.arange(len(late)) != len(late) - 1, late.index[-1] + pd.Timedelta(days=700))
        msgs = []
        for engine in ("python", "rust"):
            with self.assertRaises(ValueError) as cm:
                quiet(s.backtest, late, engine=engine)
            msgs.append(str(cm.exception))
        self.assertEqual(msgs[0], msgs[1])
        self.assertIn("the account rules read", msgs[0])

    def test_a_row_outside_the_calendar(self):
        """The same ``ValueError`` from both engines, before anything runs, in a backtest and live."""
        import account_rules_golden_program as g
        s, df = g.eod_strategy(), g.eod_frame()
        late = df.copy()
        late.index = late.index + pd.Timedelta(days=700)
        msgs = {}
        for engine in ("python", "rust"):
            with self.assertRaises(ValueError) as cm:
                quiet(s.backtest, late, engine=engine)
            msgs[engine] = str(cm.exception)
            live = s.live(engine=engine)
            with self.assertRaises(ValueError) as cm:
                live.update(**live_rows(s, late)[0])
            msgs[engine + " live"] = str(cm.exception)
        self.assertEqual(msgs["python"], msgs["rust"])
        self.assertEqual(msgs["python live"], msgs["rust live"])
        self.assertIn("the account rules read", msgs["python"])


if __name__ == "__main__":
    unittest.main()
