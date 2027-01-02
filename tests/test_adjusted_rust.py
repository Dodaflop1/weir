"""Adjusted prices, design 0020 phase 2 (LUC-142): the adjust kernel in the Rust engine and saved programs (IR 18).

- Compatibility: programs that don't adjust keep their IR version, text,
  fingerprint, outputs, trades, snapshots, errors and explanations on both
  engines, and adjusting programs compute what main's Python engine computed,
  now in Rust (``adjusted_rust_compat.py``, a fixture written on main before
  LUC-142).
- IR 18: an adjusting program saves as IR 18 (or the later version its other
  features need), the kernel read is the `adjust` op, and the saved file runs
  in Rust alone with the same fingerprint.
- Rust == Python, bit for bit, on random programs and random actions (splits
  from 1-for-200 to 10-for-1, dividends, rolls, actions on missing rows, two on
  one row, announced late): backtests, panels, strategies, live with actions
  on time and late, live panels, and snapshots taken with actions pending,
  restored in the other engine.
- W0217 and W0218 live on the Rust engine: the same warnings as the Python
  engine's, their memory kept in the kernel across a snapshot, in either
  engine.
- The capacity of §6.1: 8 pending actions per lane unless reserved, refused at
  the same row in a backtest and live, in both engines, changing nothing live.
- The goldens ``tests/golden/v18_adjusted*`` still describe their programs, and
  both engines reproduce them.
"""

import contextlib
import json
import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

os.environ["NO_COLOR"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import (Orders, Price, Ratio, Time, WeirWarning, adjusted, as_traded, ema, lag, load_state,  # noqa: E402
                  rolling_min, signal, strategy, stop, where)
from weir import actions as wa  # noqa: E402
from weir import snapshot as wsnap  # noqa: E402
from test_adjusted import (D, H, T0, bars, drive, panel, program, random_actions, rows, table, ts,  # noqa: E402
                           us_of)
from test_guarantees import same  # noqa: E402

RUST = weir.engine() == "rust"
N_RANDOM = int(os.environ.get("WEIR_ADJUSTED_N", "40"))


@contextlib.contextmanager
def quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        yield


def run(sig, df, acts, engine, **kw) -> np.ndarray:
    with quiet():
        return sig.backtest(df, actions=acts, engine=engine, **kw).to_numpy(dtype=np.float64)


def warned(w, code) -> list:
    return [str(x.message) for x in w if str(x.message).startswith(code)]


# =====================================================================================================================
@unittest.skipUnless(RUST, "the Rust engine isn't built")
class Compatibility(unittest.TestCase):
    def test_existing_programs_and_main_s_python_results_are_unchanged(self):
        """Every digest recorded on main before LUC-142 (``adjusted_rust_compat.py``): programs that don't adjust,
        on both engines, and adjusting programs' outputs, trades and W0217/W0218 warnings, which main ran on the
        Python engine and ``engine="auto"`` now runs in Rust."""
        import adjusted_rust_compat
        with open(os.path.join(HERE, "fixtures", "adjusted_rust_compat.json")) as f:
            before = json.load(f)
        now = json.loads(json.dumps(adjusted_rust_compat.digests(), default=lambda v: None if v != v else v))
        # design 0037's account rules (LUC-140), merged since, add their codes' explanations
        account = {f"p1_explain_W0{c}" for c in (236, 237, 238, 239, 958, 959, 960, 961, 962, 963)}
        # design 0038's futures chains and rolls (phases 1 and 2), merged since, add their codes' explanations
        account |= {f"p1_explain_W0{c}" for c in (240, 241, 242, 964, 965, 966, 967, 968, 969)}
        account.add("p1_explain_W0977")  # design 0030's phase 2, merged since: a score's interval assumes independence
        account |= {"p1_explain_" + c for c in ("W0108", "W0109", "W0110", "W0978", "W0979", "W0981", "W0982")}  # design 0030: training sets
        account |= {f"p1_explain_W0{c}" for c in (226, 227, 228, 229, 921, 922)}  # design 0024: cross-sectional research
        account.add("p1_explain_W0219")  # design 0020's phase 3, merged since: a split pushed twice
        account |= {"p1_explain_W0923", "p1_explain_W0924"}  # design 0026's fragility report (phase 1)
        account.add("p1_explain_W0243")  # design 0038's phase 3: a chain that disagrees with the program's table
        account.add("p1_explain_W0980")  # LUC-165: an old exchange_calendars closes the CME day late
        account.add("p1_explain_W0948")  # LUC-179: a paper run's bars that never came
        account |= {"p1_explain_W0945", "p1_explain_W0946"}  # design 0031: real fills against the model's
        account |= {f"p1_explain_W0{c}" for c in (925, 926, 927, 928, 929)}  # design 0027's dataset ledger
        account |= {f"p1_explain_{c}" for c in ("W0233", "W0952", "W0953", "W0954")}  # design 0036's phase 3: sizing
        account |= {f"p1_explain_{c}" for c in ("W0230", "W0231")}  # design 0036's phase 4: trade state
        account |= {f"p1_explain_{c}" for c in ("W0956",)}  # design 0036's phase 5: scaling
        account |= {f"p1_explain_{c}" for c in ("W0949", "W0957")}  # design 0036, §18: a trade without its stop, a dead entry
        account.add("p1_explain_W0947")  # design 0034, phase 3: a run that was halted
        account.add("p1_explain_W0985")  # design 0034, phase 3: a position without its stop
        account.add("p1_explain_W0986")  # design 0034, phase 3: the broker's position isn't the record's
        account |= {"p1_explain_W0917", "p1_explain_W0919"}  # the documentation check before 0.9.0: two live warnings had no explanation
        account |= {f"p1_explain_W0{c}" for c in (937, 938, 939, 983, 984)}  # how a table is laid out
        account |= {"p1_explain_W0935", "p1_explain_W0936"}  # design 0028's calendar checks (phase 2)
        self.assertEqual(sorted(set(now) ^ set(before)), sorted(account))
        now = {k: v for k, v in now.items() if k not in account}
        import calendar_fields_compat
        for k, d in before.items():  # LUC-119, merged since: a strategy with calendar fields saves as IR 24
            if k.startswith("p1_") and isinstance(d, dict):
                for f in ("saved", "version"):
                    if f in now[k] and calendar_fields_compat.newly_saved(self, k, f, d.get(f), now[k]):
                        now[k][f] = d.get(f)
        # the one explanation phase 2 rewords: W0501 no longer refuses adjusted prices; and design 0020's phase 3,
        # merged since: an adjusting strategy's broker rescales across splits (flag bit 1), so its bars and live
        # outputs change where it held a position across a split, its trades gain `split_ratio`, W0217 warns for
        # rolls only, and W0217's explanation says so (tests/broker_splits_compat.py lists them)
        p3 = {f"adj_strategy_{i}" for i in range(adjusted_rust_compat.N_STRATEGIES)}
        for k in p3:
            self.assertEqual(set(now[k]), set(before[k]))
            now[k] = before[k]
        changed = [k for k in before if now[k] != before[k]]
        # LUC-150, merged since: W0220's and W0221's explanations name where `restated=` really is
        # design 0020's phase 5: W0214 to W0216 say what a back-adjusted price may do
        # W0232, W0405: design 0036's phase 5 adds a paragraph to each: test_scaling checks the rest
        # the documentation check before 0.9.0 corrects these explanations; W0209 says when a Category must hold codes
        # W0913 names liquidations too (0022 §13); W0903: a tick the live panel already had; W0930 to W0933, the data
        # checks', say that a signal skips them
        reworded = {f"p1_explain_W{c:04}" for c in (105, 209, 212, 214, 215, 216, 301, 401, 402, 501, 934, 903, 913, 930, 931, 932, 933)}
        self.assertEqual(sorted(changed), sorted({"p1_explain_W0217", "p1_explain_W0220", "p1_explain_W0221", "p1_explain_W0232",
                                                  "p1_explain_W0405"} | reworded))
        self.assertTrue(any(k.startswith("adj_strategy") and v["warned"] != wsha("") for k, v in now.items()))


def wsha(s) -> str:
    import hashlib
    return hashlib.sha256(s.encode()).hexdigest()[:16]


# =====================================================================================================================
def mom():
    @signal
    def mom(t: Time, close: Price) -> Ratio:
        a = adjusted(close)
        return a / lag(a, 1)
    return mom


class IR18(unittest.TestCase):
    def test_saved_text_and_versions(self):
        s = mom()
        text = s.saved_ir()
        self.assertTrue(text.startswith("weir-ir 18\n"))
        self.assertIn("event 0 actions scope instrument bar 0.0 delay 0.0 period 0 revision 0 fields 4\n", text)
        self.assertIn("\nadjust 0 2 0.0 0.0\n", text)
        self.assertNotIn("\nev ", text)
        self.assertTrue(s.ir.to_text().startswith("weir-ir 18\n"))
        # dividends use `cumprod` (design 0040, IR 20): the later version wins, as with event inputs

        @signal
        def div(t: Time, close: Price) -> Ratio:
            d = adjusted(close, dividends=True)
            return d / lag(d, 1)
        self.assertTrue(div.saved_ir().startswith("weir-ir 20\n"))
        self.assertIn("\nadjust 0 2 0.0 2.0\n", div.saved_ir())

        @strategy(capital=10_000.0)
        def entry(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            a = adjusted(close)
            return Orders(entry=where(a > ema(a, 5), 1.0, 0.0), exit=a < ema(a, 10), expire=3,
                          entry_type=stop(as_traded(rolling_min(adjusted(low), 5))))
        self.assertTrue(entry.saved_ir().startswith("weir-ir 19\n"))

    @unittest.skipUnless(RUST, "the Rust engine isn't built")
    def test_the_saved_file_runs_in_rust_with_the_same_fingerprint(self):
        from weir import engine_rust
        s = mom()
        rng = np.random.default_rng(3)
        t = rows(40, rng)
        df = bars(t, rng)
        acts = random_actions(t, rng, 6)
        prog = engine_rust.RustProgram(s.ir, s.saved_ir())
        self.assertEqual(prog.fingerprint, wsnap.fingerprint(s.saved_ir()))
        self.assertEqual(prog.fingerprint, s._program(engine_rust).fingerprint)
        self.assertTrue(same(run(s, df, acts, "rust"), run(s, df, acts, "python")))

    def test_phase_1_snapshots_are_refused(self):
        """Phase 1 named a placeholder text whose node lines read the kernel as an `ev` kind: another fingerprint."""
        s = mom()
        provisional = s.saved_ir().replace("weir-ir 18", "weir-ir provisional-0020").replace(
            "adjust 0 2 0.0 0.0", "ev 0 5 0.0 6.0 -1.0 0.0 0.0")
        self.assertNotEqual(wsnap.fingerprint(provisional), wsnap.fingerprint(s.saved_ir()))


# =====================================================================================================================
def strat():
    @strategy(size=weir.percent_of_equity(50), capital=10_000.0)
    def s(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
        a = adjusted(close)
        d = adjusted(close, dividends=True)
        return Orders(entry=where(a > ema(a, 5), 1.0, 0.0), exit=d < ema(d, 10),
                      stop=as_traded(rolling_min(adjusted(low), 5)))
    return s


def ohlc(t, rng, scale=1.0):
    df = bars(t, rng, scale)
    df["open"] = df["close"].shift(1).fillna(df["close"])
    return df


@unittest.skipUnless(RUST, "the Rust engine isn't built")
class RustEqualsPython(unittest.TestCase):
    """Bit for bit, on random programs with random actions."""

    def case(self, seed):
        rng = np.random.default_rng(40_000 + seed)
        t = rows(int(rng.integers(15, 60)), rng)
        df = bars(t, rng)
        acts = random_actions(t, rng, n=int(rng.integers(1, 9)))
        return rng, df, acts, program(seed)

    def test_backtests(self):
        for seed in range(N_RANDOM):
            _, df, acts, sig = self.case(seed)
            self.assertTrue(same(run(sig, df, acts, "rust"), run(sig, df, acts, "python")), seed)

    def test_panels(self):
        for seed in range(N_RANDOM // 2):
            long, _, acts = panel(41_000 + seed)
            sig = program(seed)
            self.assertTrue(same(run(sig, long, acts, "rust"), run(sig, long, acts, "python")), seed)

    def test_strategies_with_their_warnings(self):
        s = strat()
        warned_any = 0
        for seed in range(12):
            rng = np.random.default_rng(42_000 + seed)
            t = rows(60, rng)
            df = ohlc(t, rng)
            acts = random_actions(t, rng, n=6, scale=40.0 if seed % 2 else 1.0)
            got = {}
            for engine in ("python", "rust"):
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always", WeirWarning)
                    warnings.filterwarnings("ignore", category=RuntimeWarning)
                    res = s.backtest(df, actions=acts, engine=engine)
                got[engine] = (res.bars[list(s.output_names)].to_numpy(dtype=np.float64),
                               res.trades.select_dtypes("number").to_numpy(dtype=np.float64),
                               warned(w, "W0217") + warned(w, "W0218"))
            self.assertTrue(same(got["rust"][0], got["python"][0]), seed)
            self.assertTrue(same(got["rust"][1], got["python"][1]), seed)
            self.assertEqual(got["rust"][2], got["python"][2], seed)
            warned_any += bool(got["rust"][2])
        self.assertGreater(warned_any, 2)

    def test_live_on_time_and_late(self):
        lates = 0
        for seed in range(N_RANDOM):
            _, df, acts, sig = self.case(seed)
            ev = table(acts)
            for late_p in (0.0, 0.4):
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always", WeirWarning)
                    warnings.filterwarnings("ignore", category=RuntimeWarning)
                    py, py_logs, _ = drive(sig, df, ev, np.random.default_rng(seed), late_p=late_p, engine="python")
                    rs, rs_logs, _ = drive(sig, df, ev, np.random.default_rng(seed), late_p=late_p, engine="rust")
                lates += len(warned(w, "W0917"))
                self.assertTrue(same(rs, py), (seed, late_p))
                for (pl, pe), (rl, re_) in zip(py_logs, rs_logs):
                    self.assertTrue(pl.equals(rl) and pe.equals(re_), seed)
        self.assertGreater(lates, 10)

    def test_snapshots_with_pending_actions_restore_in_the_other_engine(self):
        pending = 0
        for seed in range(N_RANDOM):
            _, df, acts, sig = self.case(seed)
            ev = table(acts)
            k = int(np.random.default_rng(seed).integers(1, len(df)))
            whole, _, _ = quiet_drive(sig, df, ev, seed, engine="python")
            for first, second in (("python", "rust"), ("rust", "python")):
                got, held, same_bytes = split_drive(sig, df, ev, seed, k, first, second)
                pending += bool(held)
                self.assertTrue(same(got, whole), (seed, first))
                self.assertTrue(same_bytes, (seed, first))
        self.assertGreater(pending, 5)

    def test_a_live_panel(self):
        for seed in range(N_RANDOM // 4):
            long, names, acts = panel(43_000 + seed)
            sig = program(seed)
            ev = table(acts)
            grid = np.unique(us_of(long.index.get_level_values(0)))
            known = np.asarray(ev["known_at"], dtype=np.float64)
            order = np.argsort(known, kind="stable")
            slot = np.searchsorted(grid, known[order], side="left")
            late = np.random.default_rng(seed).random(len(slot)) < 0.3
            slot[late] += 1
            slot = np.maximum.accumulate(np.minimum(slot, len(grid))) if len(slot) else slot
            outs = {}
            for engine in ("python", "rust"):
                with quiet():
                    live = sig.live(universe=names, clock=lambda: 1e10, engine=engine)
                    i, got = 0, []
                    for r, g in enumerate(grid):
                        if r == len(grid) // 2:
                            live = load_state(sig, live.state_bytes(), universe=names, instruments=live.instruments,
                                              t=ts(grid[r - 1]), clock=lambda: 1e10,
                                              engine="rust" if engine == "python" else "python")
                        while i < len(order) and slot[i] <= r:
                            j = int(order[i])
                            live.event("actions", ev["instrument"].iloc[j], known_at=int(known[j]),
                                       effective=ts(ev["effective"].iloc[j]), split=float(ev["split"].iloc[j]),
                                       cash=float(ev["cash"].iloc[j]), roll=float(ev["roll"].iloc[j]))
                            i += 1
                        cs = long.xs(ts(g), level=0)
                        out = live.update(ts(g), {n: {c: float(cs.loc[n, c]) for c in cs.columns} for n in cs.index})
                        got += [[float(v[k]) for k in sig.output_names] for _, v in sorted(out.items())]
                outs[engine] = np.array(got)
            self.assertTrue(same(outs["rust"], outs["python"]), seed)


def quiet_drive(sig, df, ev, seed, engine, split_at=None):
    with quiet():
        return drive(sig, df, ev, np.random.default_rng(seed), split_at=split_at, engine=engine)


def split_drive(sig, df, ev, seed, k, first, second):
    """Live on ``first`` until row ``k``, then restored from its snapshot on ``second``: the outputs, how many
    actions were pending at the snapshot, and whether both engines write the same snapshot bytes there."""
    t = us_of(df.index)
    known = np.asarray(ev["known_at"], dtype=np.float64)
    order = np.argsort(known, kind="stable")
    slot = np.searchsorted(t, known[order], side="left")
    with quiet():
        lives = {e: sig.live(clock=lambda: 1e10, engine=e) for e in ("python", "rust")}
        outs, i, held, same_bytes = [], 0, None, None
        live = lives[first]
        for r in range(len(t)):
            if r == k:
                snaps = {e: lv.state_bytes() for e, lv in lives.items()}
                same_bytes = snaps["python"] == snaps["rust"]
                held = live._stream.adjust_state().pending_count if first == "rust" else \
                    len(live._stream.sources[0].cursors[0].adjust.pending)
                live = load_state(sig, snaps[first], clock=lambda: 1e10, engine=second)
                lives = {}
            while i < len(order) and slot[i] <= r:
                j = int(order[i])
                for lv in ([live] if not lives else lives.values()):
                    lv.event("actions", known_at=int(known[j]), effective=ts(ev["effective"].iloc[j]),
                             split=float(ev["split"].iloc[j]), cash=float(ev["cash"].iloc[j]),
                             roll=float(ev["roll"].iloc[j]))
                i += 1
            row = df.iloc[r]
            vals = {c: float(row[c]) for c in df.columns}
            for lv in lives.values():
                if lv is not live:
                    lv.update(t=ts(t[r]), **vals)
            out = live.update(t=ts(t[r]), **vals)
            outs.append([float(out[n]) for n in sig.output_names])
    return np.array(outs), held, same_bytes


# =====================================================================================================================
@unittest.skipUnless(RUST, "the Rust engine isn't built")
class LiveChecksOnRust(unittest.TestCase):
    """W0217 and W0218 live on the Rust engine: the Python engine's warnings, row for row, and their memory in the
    kernel's snapshot, restored in either engine."""

    def drive(self, s, df, ev, engine, restart=None, other=None):
        known = np.asarray(ev["known_at"], dtype=np.float64)
        order = np.argsort(known, kind="stable")
        slot = np.searchsorted(us_of(df.index), known[order], side="left")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", WeirWarning)
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            live = s.live(clock=lambda: 1e18, engine=engine)
            i = 0
            for r in range(len(df)):
                if r == restart:
                    live = load_state(s, live.state_bytes(), clock=lambda: 1e18, engine=other)
                while i < len(order) and slot[i] <= r:
                    j = int(order[i])
                    live.event("actions", known_at=int(known[j]), effective=ts(ev["effective"].iloc[j]),
                               split=float(ev["split"].iloc[j]), cash=float(ev["cash"].iloc[j]),
                               roll=float(ev["roll"].iloc[j]))
                    i += 1
                row = df.iloc[r]
                live.update(t=df.index[r], **{c: float(row[c]) for c in ("open", "high", "low", "close")})
        return warned(w, "W0217") + warned(w, "W0218")

    def test_the_same_warnings_and_their_memory_across_engines(self):
        s = strat()
        seen = 0
        for seed in range(10):
            rng = np.random.default_rng(44_000 + seed)
            t = rows(50, rng)
            df = ohlc(t, rng)
            ev = table(random_actions(t, rng, n=6, scale=40.0 if seed % 2 else 1.0))
            want = self.drive(s, df, ev, "python")
            seen += bool(want)
            self.assertEqual(self.drive(s, df, ev, "rust"), want, seed)
            k = int(rng.integers(1, len(df)))
            self.assertEqual(self.drive(s, df, ev, "rust", restart=k, other="python"), want, (seed, k))
            self.assertEqual(self.drive(s, df, ev, "python", restart=k, other="rust"), want, (seed, k))
        self.assertGreater(seen, 3)

    def test_a_dividend_on_the_first_row_after_a_restore_in_rust(self):
        """The previous close comes back from the snapshot: no false W0218 on the first row after it."""
        s = strat()
        t = T0 + np.arange(8) * D + 14.5 * H
        df = pd.DataFrame({"open": 10.0, "high": 10.5, "low": 9.5, "close": 10.0},
                          index=pd.DatetimeIndex([ts(u) for u in t]))
        ev = table(pd.DataFrame({"effective": [ts(t[4])], "kind": ["dividend"], "value": [0.5],
                                 "announced": [ts(t[1])]}))
        for first, second in (("rust", "rust"), ("python", "rust"), ("rust", "python")):
            self.assertEqual(self.drive(s, df, ev, first, restart=4, other=second), [], (first, second))


# =====================================================================================================================
class Capacity(unittest.TestCase):
    """Design 0020, §6.1: 8 actions announced and not yet effective per instrument, unless reserved."""

    def setUp(self):
        self.s = mom()
        rng = np.random.default_rng(0)
        self.t = T0 + np.arange(30) * D + 14.5 * H
        self.df = bars(self.t, rng)
        self.acts = pd.DataFrame({"effective": [ts(self.t[20 + i]) for i in range(10)], "kind": ["split"] * 10,
                                  "value": [2.0] * 10, "announced": [ts(self.t[2])] * 10})

    def engines(self):
        return ["python", "rust"] if RUST else ["python"]

    def test_a_backtest_refuses_the_row(self):
        for engine in self.engines():
            with self.assertRaises(ValueError) as cm:
                run(self.s, self.df, self.acts, engine)
            self.assertIn("on row 2, more than 8 actions", str(cm.exception))
            self.assertIn("reserve_actions=", str(cm.exception))
            a = run(self.s, self.df, self.acts, engine, reserve_actions=10)
            self.assertTrue(same(a, run(self.s, self.df, self.acts, "python", reserve_actions=10)))
        with self.assertRaises(ValueError):
            run(self.s, self.df, self.acts, "python", reserve_actions=0)

    @unittest.skipUnless(RUST, "the Rust engine isn't built")
    def test_a_rust_backtest_runs_no_python_kernel(self):
        """The Rust engine computes the channels the checks read and refuses the capacity itself; the Python kernel
        steps only to word a refusal, which is then the Python engine's, word for word."""
        from unittest import mock
        from weir import engine_py
        real = engine_py.adjust_lanes
        calls = []

        def counted(*a, **k):
            calls.append(1)
            return real(*a, **k)
        s = strat()
        rng = np.random.default_rng(5)
        t = rows(60, rng)
        df = ohlc(t, rng)
        acts = random_actions(t, rng, n=6, scale=40.0)
        with mock.patch.object(engine_py, "adjust_lanes", counted):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always", WeirWarning)
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                res = s.backtest(df, actions=acts, engine="rust")
            self.assertEqual(calls, [])
            with warnings.catch_warnings(record=True) as w2:
                warnings.simplefilter("always", WeirWarning)
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                want = s.backtest(df, actions=acts, engine="python")
            self.assertEqual(warned(w, "W0217") + warned(w, "W0218"), warned(w2, "W0217") + warned(w2, "W0218"))
            self.assertTrue(same(res.bars[list(s.output_names)].to_numpy(dtype=np.float64),
                                 want.bars[list(s.output_names)].to_numpy(dtype=np.float64)))
            calls.clear()
            msgs = []
            for engine in ("rust", "python"):
                with self.assertRaises(ValueError) as cm:
                    run(self.s, self.df, self.acts, engine)
                msgs.append(str(cm.exception))
            self.assertEqual(msgs[0], msgs[1])

    def test_an_effective_time_beyond_2_53_is_refused_alike(self):
        """A datetime after 2255 converts to more than 2^53 µs: both engines refuse its push with one message."""
        msgs = []
        for engine in self.engines():
            live = self.s.live(engine=engine, clock=lambda: 1e18)
            with self.assertRaises(ValueError) as cm:
                live.event("actions", known_at=int(self.t[0]), effective=pd.Timestamp("2256-01-01", tz="UTC"),
                           split=2.0, cash=0.0, roll=1.0)
            msgs.append(str(cm.exception))
            live.update(t=ts(self.t[0]), close=10.0)  # nothing queued
        self.assertTrue(all(m == msgs[0] for m in msgs) and "at most 2^53" in msgs[0], msgs)

    def test_a_panel_names_the_instrument(self):
        a = self.acts.assign(instrument="B")
        frames = []
        for name in ("A", "B"):
            f = self.df.copy()
            f.index = pd.MultiIndex.from_arrays([f.index, [name] * len(f)], names=["t", "instrument"])
            frames.append(f)
        long = pd.concat(frames).sort_index()
        for engine in self.engines():
            with self.assertRaises(ValueError) as cm:
                run(self.s, long, a, engine)
            self.assertIn("`B`'s row", str(cm.exception))
            self.assertEqual(run(self.s, long, a, engine, reserve_actions=10).shape, (60,))

    def test_live_refuses_the_update_and_changes_nothing(self):
        ev = wa.events(self.acts)
        for engine in self.engines():
            live = self.s.live(engine=engine, clock=lambda: 1e18)
            for j in range(10):
                live.event("actions", known_at=int(ev["known_at"].iloc[j]), effective=ts(ev["effective"].iloc[j]),
                           split=2.0, cash=0.0, roll=1.0)
            live.update(t=ts(self.t[0]), close=10.0)
            live.update(t=ts(self.t[1]), close=10.0)
            before = live.state_bytes()
            with self.assertRaises(ValueError) as cm:
                live.update(t=ts(self.t[2]), close=10.0)
            self.assertIn("more than 8 actions", str(cm.exception))
            self.assertEqual(live.state_bytes(), before, engine)
            for bad in (0, -1, 2.5, True):
                with self.assertRaises(ValueError):
                    live.reserve_actions(bad)
                with self.assertRaises(ValueError):
                    live._stream.reserve_actions(0)  # the engine's own refusal, as Rust's and C's
            live.reserve_actions(10)
            live.update(t=ts(self.t[2]), close=10.0)
        with self.assertRaises(TypeError):
            @signal
            def plain(t: Time, close: Price) -> Ratio:
                return close / lag(close, 1)
            plain.live().reserve_actions(10)


# =====================================================================================================================
class Goldens(unittest.TestCase):
    """``tests/golden/v18_adjusted*`` were written once from ``adjusted_golden_program`` by the Python engine: its
    programs and data still match them, and both engines reproduce them (``cargo test`` checks Rust alone)."""

    @staticmethod
    def lines(name):
        with open(os.path.join(HERE, "golden", name), encoding="utf-8") as f:
            return [ln for ln in f if not ln.startswith("#")]

    @staticmethod
    def unhex(v):
        return np.uint64(int(v, 16)).view(np.float64)

    def test_the_files_describe_the_programs(self):
        import adjusted_golden_program as g
        strip = lambda text: [ln for ln in text.splitlines() if not ln.startswith(("#", "writer "))]  # noqa: E731
        for name in ("v18_adjusted", "v18_adjusted_panel"):
            with open(os.path.join(HERE, "golden", name + ".weir-ir"), encoding="utf-8") as f:
                self.assertEqual(strip(f.read()), strip(g.v18_adjusted.saved_ir()))
        self.assertTrue(g.v18_adjusted.saved_ir().startswith("weir-ir 18\n"))
        *_, ev = g.single()
        self.assertEqual(self.lines("v18_adjusted.events"), g.event_lines(ev))
        _, pev = g.panel()
        self.assertEqual(self.lines("v18_adjusted_panel.events"),
                         g.event_lines(pev, {n: j for j, n in enumerate(g.NAMES)}))

    def test_one_instrument(self):
        import adjusted_golden_program as g
        t, close, high, low, volume, ev = g.single()
        golden = self.lines("v18_adjusted.golden")
        self.assertEqual(len(golden), len(t))
        for engine in (["python", "rust"] if RUST else ["python"]):
            with quiet():
                out = g.v18_adjusted.backtest(t=t, close=close, high=high, low=low, volume=volume, actions=ev,
                                              engine=engine).to_numpy(dtype=np.float64)
            for i, line in enumerate(golden):
                ins, outs = line.split("->")
                self.assertTrue(same([self.unhex(v) for v in ins.split()], [t[i], close[i], high[i], low[i],
                                                                           volume[i]]), i)
                self.assertTrue(same([self.unhex(v) for v in outs.split()], out[i]), (engine, i))

    def test_panel(self):
        import adjusted_golden_program as g
        df, pev = g.panel()
        golden = self.lines("v18_adjusted_panel.panel-golden")
        grid = sorted({int(x.value // 1000) for x in df.index.get_level_values(0)})
        row_of = {u: r for r, u in enumerate(grid)}
        lanes = {n: j for j, n in enumerate(g.NAMES)}
        want = {}
        for line in golden[1:]:
            at, rest = line.split(":")
            r, lane = map(int, at.split())
            want[(r, lane)] = [self.unhex(v) for v in rest.split("->")[1].split()]
        for engine in (["python", "rust"] if RUST else ["python"]):
            with quiet():
                res = g.v18_adjusted.backtest(df, actions=pev, engine=engine)
            got = {(row_of[int(x.value // 1000)], lanes[n]): list(v)
                   for (x, n), v in zip(res.index, res.to_numpy(dtype=np.float64))}
            self.assertEqual(got.keys(), want.keys())
            self.assertTrue(all(same(got[c], want[c]) for c in want), engine)


if __name__ == "__main__":
    unittest.main()
