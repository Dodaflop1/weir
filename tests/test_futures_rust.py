"""Design 0038 phase 3: futures programs in the IR (IR 26) and on the Rust engine, live and in snapshots.

- Compatibility: everything recorded on main before this phase (``futures_rust_compat.py``): programs without
  ``futures=`` on both engines, futures signals, and futures strategies on the Python engine, whose bits the Rust
  engine (now the default) must give too. The only new entries are this phase's explanations (W0243).
- The IR: a futures program is IR 26 (``to_text()``, ``saved_ir()``), with a ``chain`` section on the program's own
  contract table (``save(path, contracts=)`` gives another); the fingerprint covers the table and the rule.
- Rust == Python, bit for bit, on random chains for every rule (the chain stage's columns, its roll schedule and
  counts, the warnings, outputs, trades and roll legs), with costs, ``roll_costs``, spreads, margin per contract,
  whole contracts, account rules and expiries.
- batch == live == ``backtest(live.log)`` on both engines; a snapshot taken at random rows (between a roll's
  decision and its fill among them) is the same bytes from either engine and restores on either.
- ``weir.sweep`` takes a futures program on a chain; W0243; the Rust stage's refusals name the contract as
  Python's do.
- The golden files ``tests/golden/v26_futures_*`` still describe their programs.

Inputs are exact across platforms: integer tick walks, ``lo + (hi - lo) * rng.random()``, no libm.
"""

import json
import math
import os
import struct
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
import weir.futures as wf  # noqa: E402
from weir import (Costs, Margin, Orders, Price, Time, WeirError, WeirWarning, adjusted, contracts, ema,  # noqa: E402
                  from_entry, signal, strategy, where, lag, Ratio)
from weir import engine_rust  # noqa: E402
from weir.account_rules import AccountRules, DailyLoss  # noqa: E402
from weir.snapshot import fingerprint  # noqa: E402

from futures_roll_compat import CME, RULES, chain  # noqa: E402
from test_futures import grid, nq, table, us  # noqa: E402
from test_futures_roll import (DECIDE, FILL, chain_table, hand_case_rows, hand_chain, long_from_entry,  # noqa: E402
                               random_chain, random_strategy)

P = Price(tick=0.25)
RUST = engine_rust.available()


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        return fn(*a, **k)


def caught(fn, *a, **k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", WeirWarning)
        out = fn(*a, **k)
    return out, [str(x.message) for x in w if issubclass(x.category, WeirWarning)]


def same(a, b) -> bool:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and bool(np.all((a.view(np.uint64) == b.view(np.uint64)) | (np.isnan(a) & np.isnan(b))))


def rows_of(ch):
    for i in range(len(ch)):
        a, b = ch.starts[i], ch.starts[i + 1]
        yield float(ch.times[i]), {ch.contracts[int(ch.k[j])]: {c: float(ch.values[c][j]) for c in wf.RAW}
                                   for j in range(a, b)}


# =====================================================================================================================
class Compatibility(unittest.TestCase):
    NEW = {"p1_explain_W0243"}  # this phase's: a chain that disagrees with the program's contract table
    NEW |= {"p1_explain_W0980"}  # LUC-165: an old exchange_calendars closes the CME day late
    NEW |= {"p1_explain_W0948"}  # LUC-179: a paper run's bars that never came
    NEW |= {"p1_explain_W0945", "p1_explain_W0946"}  # design 0031: real fills against the model's
    NEW |= {"p1_explain_W0108", "p1_explain_W0109", "p1_explain_W0110", "p1_explain_W0978", "p1_explain_W0979", "p1_explain_W0981",
            "p1_explain_W0982"}  # design 0030: training sets
    NEW |= {f"p1_explain_W0{c}" for c in (925, 926, 927, 928, 929)}  # design 0027's dataset ledger
    NEW |= {f"p1_explain_{c}" for c in ("W0233", "W0952", "W0953", "W0954")}  # design 0036's phase 3: sizing
    NEW |= {f"p1_explain_{c}" for c in ("W0230", "W0231")}  # design 0036's phase 4: trade state
    NEW |= {f"p1_explain_{c}" for c in ("W0956",)}  # design 0036's phase 5: scaling
    NEW |= {f"p1_explain_{c}" for c in ("W0949", "W0957")}  # design 0036, §18: a trade without its stop, a dead entry
    NEW |= {"p1_explain_W0947"}  # design 0034, phase 3: a run that was halted
    NEW |= {"p1_explain_W0985"}  # design 0034, phase 3: a position without its stop
    NEW |= {"p1_explain_W0986"}  # design 0034, phase 3: the broker's position isn't the record's
    NEW |= {"p1_explain_W0917", "p1_explain_W0919"}  # the documentation check before 0.9.0: two live warnings had no explanation
    NEW |= {f"p1_explain_W0{c}" for c in (937, 938, 939, 983, 984)}  # how a table is laid out
    NEW |= {"p1_explain_W0935", "p1_explain_W0936"}  # design 0028's calendar checks (phase 2)
    NEW |= {f"p1_explain_W0{c}" for c in (226, 227, 228, 229, 921, 922)}  # design 0024: cross-sectional research
    CHANGED = {"p1_explain_W0220", "p1_explain_W0221"}  # LUC-150: they name where `restated=` really is
    CHANGED.add("p1_explain_W0219")  # design 0020's phase 4, merged since: a dividend pushed twice too
    CHANGED |= {f"p1_explain_W021{c}" for c in (4, 5, 6)}  # design 0020's phase 5: back-adjusted prices
    CHANGED |= {"p1_explain_W0913"}  # W0913 names liquidations too (0022 §13)
    # the documentation check before 0.9.0 corrects these explanations
    CHANGED |= {f"p1_explain_W{c:04}" for c in (105, 212, 301, 401, 402, 501, 934, 240)}
    CHANGED |= {"p1_explain_W0903"}  # W0903: a tick the live panel already had
    CHANGED |= {"p1_explain_W0209"}  # W0209 says when a Category column must hold codes
    CHANGED |= {"p1_explain_W0977"}  # it says when `deflated_sharpe` has too few blocks
    CHANGED |= {f"p1_explain_W0{c}" for c in (930, 931, 932, 933)}  # and the data checks' say that a signal skips them
    # design 0036's phase 5 adds a paragraph to each: test_scaling checks the rest
    CHANGED |= {"p1_explain_W0232", "p1_explain_W0405"}
    CHANGED |= {"p1_explain_W0923"}  # design 0026's phases 2 and 4: the stresses it listed as not built now run

    def test_everything_recorded_before_this_phase_is_unchanged(self):
        import futures_rust_compat
        with open(os.path.join(HERE, "fixtures", "futures_rust_compat.json")) as f:
            before = json.load(f)
        now = json.loads(json.dumps(futures_rust_compat.digests(), default=lambda v: None if v != v else v))
        import test_calendars
        other = "ar_signal_cal_noxc" if test_calendars.xc is not None else "ar_signal_cal_xc"
        before = {k: v for k, v in before.items() if not k.startswith(other)}
        self.assertEqual(sorted(set(now) - set(before)), sorted(self.NEW))
        self.assertEqual(sorted(set(before) - set(now)), [])
        self.assertTrue(any(k.startswith("fs_") for k in before))
        for name in before:
            if name in self.CHANGED:
                continue
            with self.subTest(name=name):
                self.assertEqual(now[name], before[name])


# =====================================================================================================================
class TheIR(unittest.TestCase):
    def test_a_futures_program_is_ir_26_with_its_chain(self):
        s = long_from_entry()
        text = s.ir.to_text()
        self.assertTrue(text.startswith("weir-ir 26\n"))
        self.assertTrue(s.saved_ir().startswith("weir-ir 26\n"))
        lines = text.splitlines()
        head = next(line for line in lines if line.startswith("chain "))
        kind, bar, _, confirm, exit_before, published, p, q, n = map(int, head.split()[1:])
        self.assertEqual((kind, bar, confirm, exit_before, published, p, q), (0, 3_600_000_000, 1, 1,
                                                                             8 * 3_600_000_000 + 30 * 60_000_000, 1, 4))
        contracts_ = [line.split() for line in lines if line.startswith("contract ")]
        self.assertEqual(len(contracts_), n)
        # the program's own table: the spec's listing over its calendar's range (the test calendar's 2024-2029)
        self.assertEqual(contracts_[0][2], "NQH24")
        stage = wf.ChainStage(s.futures, *wf.table_arrays(wf.program_table(s.futures)))
        k = [c[2] for c in contracts_].index("NQZ26")
        self.assertEqual(int(contracts_[k][5]), stage.cutoff(k))
        self.assertEqual(int(contracts_[k][6]), stage.roll_instant(k))
        self.assertEqual(int(contracts_[k][6]), us("2026-12-10 08:30"))  # §3.3: Z26's roll instant
        # the broker's roll block: bit 12 of its flag word
        tok = next(line for line in lines if line.startswith("broker ")).split()
        params = tok[3 + int(tok[1]):]
        self.assertTrue(int(float(params[17])) & 4096)

    def test_the_table_is_part_of_the_program(self):
        s = long_from_entry()
        a = s.saved_ir()
        b = s.saved_ir(contracts=table())
        self.assertNotEqual(fingerprint(a), fingerprint(b))
        self.assertEqual(s.saved_ir(contracts=table()), b)
        other = long_from_entry(roll_costs=Costs(commission_per_unit=1.0))
        self.assertNotEqual(fingerprint(other.saved_ir(contracts=table())), fingerprint(b))
        with self.assertRaisesRegex(ValueError, "MNQ's"):
            s.saved_ir(contracts=table(spec=wf.MNQ))

    def test_programs_without_futures_keep_their_versions(self):
        @signal
        def plain(close: Price) -> Ratio:
            return close / lag(close, 1)
        self.assertTrue(plain.ir.to_text().startswith("weir-ir 4\n"))
        self.assertTrue(plain.saved_ir().startswith("weir-ir 7\n"))


# =====================================================================================================================
@unittest.skipUnless(RUST, "the Rust engine isn't built")
class RustEqualsPython(unittest.TestCase):
    def assert_same_result(self, a, b):
        self.assertTrue(same(a.bars.to_numpy(), b.bars.to_numpy()))
        pd.testing.assert_frame_equal(a.trades, b.trades)
        for r, s in ((a.futures, b.futures),):
            self.assertTrue(same(r.frame.to_numpy(), s.frame.to_numpy()))
            pd.testing.assert_frame_equal(r.rolls, s.rolls)
            pd.testing.assert_frame_equal(r.actions, s.actions)
            pd.testing.assert_frame_equal(r.fills, s.fills)
            self.assertEqual((r.forced, r.deferred, r.carried, r.first_forced, r.first_deferred, r.first_carried,
                              r.zero_size, r.expired),
                             (s.forced, s.deferred, s.carried, s.first_forced, s.first_deferred, s.first_carried,
                              s.zero_size, s.expired))

    def test_random_strategies_on_random_chains(self):
        variants = [{}, {"roll_costs": Costs(commission_per_unit=1.0, slippage_ticks=2), "roll_fill": "spread"},
                    {"margin": Margin.per_contract(initial=20_000, maintenance=18_000), "capital": 200_000},
                    {"account_rules": AccountRules(calendar=CME, daily_loss=DailyLoss(3_000)), "bar": "1h"}]
        for seed in range(8):
            with self.subTest(seed=seed):
                ch = random_chain(200 + seed)
                s = random_strategy(seed, **variants[seed % len(variants)])
                (a, wa), (b, wb) = (caught(s.backtest, ch, engine=e) for e in ("python", "rust"))
                self.assert_same_result(a, b)
                self.assertEqual(wa, wb)

    def test_every_rule_and_the_signals(self):
        for name, rule in RULES.items():
            ch = chain(71_000 + len(name), 900, oi=name == "oi")
            fut = wf.Futures(wf.NQ, roll=rule, bar="1h", calendar=CME)

            @signal(futures=fut)
            def ret(t: Time, close: P) -> Ratio:
                return adjusted(close) / lag(adjusted(close), 1)
            with self.subTest(rule=name):
                (a, wa), (b, wb) = (caught(ret.backtest, ch, engine=e) for e in ("python", "rust"))
                self.assertTrue(same(a, b))
                self.assertEqual(wa, wb)
                ra, rb = wf.run(fut, ch), wf.run_rust(fut, ch, ret)
                self.assertTrue(same(ra.frame.to_numpy(), rb.frame.to_numpy()))
                pd.testing.assert_frame_equal(ra.rolls, rb.rolls)

    def test_a_roll_with_no_factor_and_an_expiry(self):
        rows = hand_case_rows()
        rows[DECIDE] = {"NQZ26": (20800, 21000, 20800, 21000)}   # no next close: the roll waits (W0966)
        ch = hand_chain(rows)
        s = long_from_entry()
        self.assert_same_result(*(quiet(s.backtest, ch, engine=e) for e in ("python", "rust")))
        ch = random_chain(5, names_n=2)
        s = random_strategy(5)
        tb = wf.NQ.listing("2026-09", "2026-12", calendar=CME)
        df = pd.DataFrame({"t": pd.to_datetime(ch.t.astype(np.int64), unit="us", utc=True),
                           "contract": [ch.contracts[k] for k in ch.k], **{c: ch.values[c] for c in wf.RAW}})
        short = wf.Chain(df[df["contract"].isin(list(tb["contract"]))].reset_index(drop=True), tb)
        self.assert_same_result(*(quiet(s.backtest, short, engine=e) for e in ("python", "rust")))

    def test_daily_bars(self):
        ch = chain(81_000, 700, bar_us=23 * 3_600_000_000)
        fut = wf.Futures(wf.NQ, roll=wf.Roll.before_expiry(), bar="1D", calendar=CME)

        @strategy(futures=fut, size=contracts(1), capital=500_000, bar="1D")
        def d(t: Time, open: P, high: P, low: P, close: P) -> Orders:
            a = adjusted(close)
            return Orders(entry=where(a > ema(a, 3), 1.0, -1.0), when_in_position="reverse")
        self.assert_same_result(*(quiet(d.backtest, ch, engine=e) for e in ("python", "rust")))

    def test_the_rust_stages_refusals_name_the_contract(self):
        df = pd.DataFrame({"t": [pd.Timestamp("2026-12-07 15:00", tz="UTC")], "contract": ["NQH27"], "open": [1.0],
                           "high": [1.0], "low": [1.0], "close": [1.0], "volume": [1.0]})
        ch = wf.Chain(df, table())
        with self.assertRaisesRegex(ValueError, "no bars of NQZ26"):
            quiet(long_from_entry().backtest, ch, engine="rust")


# =====================================================================================================================
class LiveAndSnapshots(unittest.TestCase):
    ENGINES = ("python", "rust") if RUST else ("python",)

    def test_batch_live_replay_and_snapshots(self):
        rng = np.random.default_rng(38)
        for seed in range(4):
            ch = random_chain(300 + seed)
            kw = {} if seed % 2 == 0 else {"roll_costs": Costs(commission_per_unit=1.0, slippage_ticks=1),
                                            "roll_fill": "spread"}
            s = random_strategy(seed, **kw)
            res = quiet(s.backtest, ch, engine="python")
            cols = list(res.bars.columns)
            rolls = res.futures.rolls
            # the snapshot rows: random, and between a roll's decision and its fill
            cuts = {int(rng.integers(5, len(ch) - 5))}
            if len(rolls):
                t0 = res.bars.index[int(rolls["decided_row"].iloc[0])]
                cuts.add(int(np.searchsorted(ch.times, t0.value // 1000)) + 1)
            states = {}
            for eng in self.ENGINES:
                with self.subTest(seed=seed, engine=eng):
                    lv = s.live(contracts=chain_table(ch), engine=eng)
                    steps, logs = [], []
                    for i, (t, bars) in enumerate(rows_of(ch)):
                        if i in cuts:
                            logs.append(lv.log)   # a restored live object's log starts empty
                            st = lv.state_bytes()
                            states[(eng, i)] = st
                            back = "rust" if eng == "python" and RUST else "python"
                            lv = quiet(weir.load_state, s, st, engine=back, contracts=chain_table(ch))
                        steps.append(quiet(lv.update, t, bars=bars))
                    vals = pd.DataFrame([x.values for x in steps if x is not None])
                    self.assertTrue(same(vals[cols].to_numpy(), res.bars[cols].to_numpy()))
                    log = pd.concat(logs + [lv.log])
                    log.attrs = dict(lv.log.attrs)
                    rep = quiet(s.backtest, log, engine=eng)
                    self.assertTrue(same(rep.bars[cols].to_numpy(), res.bars[cols].to_numpy()))
            if RUST:
                for i in cuts:
                    self.assertEqual(states[("python", i)], states[("rust", i)])

    def test_a_snapshot_between_decision_and_fill_keeps_the_roll_pending(self):
        ch = hand_chain(hand_case_rows())
        s = long_from_entry()
        for eng in self.ENGINES:
            lv = s.live(contracts=table(), engine=eng)
            rows = list(rows_of(ch))
            for t, bars in rows[:DECIDE + 1]:
                quiet(lv.update, t, bars=bars)
            self.assertEqual(lv.roll["from"], "NQZ26")
            back = quiet(weir.load_state, s, lv.state_bytes(), engine=eng, contracts=table())
            self.assertEqual(back.roll["to"], "NQH27")
            step = quiet(back.update, rows[FILL][0], bars=rows[FILL][1])
            self.assertEqual(step.values["roll_old_price"], 21000.0)
            self.assertEqual(step.contract, "NQH27")

    def good_friday(self, monday_z27):
        """A daily chain from 22 March to 2 April 2027, M27 held and U27 next, and an NQZ27 bar on Good Friday (26
        March, which CME's calendar has no session for) in a row of its own; with ``monday_z27``, a valid NQZ27 bar
        on Monday 29 March too. Returns the program, the table, the rows and Good Friday's row."""
        from test_futures import grid
        fut = nq(bar="1D")

        @strategy(futures=fut, size=contracts(1), capital=100_000, bar="1D")
        def hold(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=1.0)
        tb = table("2027-06", "2027-12")
        times = [int(t) for t in grid("2027-03-22 00:00", "2027-04-02 00:00", wf._bar_us("1D"))]
        friday, monday = us("2027-03-25 17:00"), us("2027-03-28 17:00")
        self.assertNotIn(friday, times)
        self.assertIn(monday, times)

        def bar(p):
            return {"open": p, "high": p + 1.0, "low": p - 1.0, "close": p, "volume": 100.0}
        rows = []
        for i, t in enumerate(sorted(times + [friday])):
            b = {} if t == friday else {"NQM27": bar(20_000.0 + i), "NQU27": bar(20_100.0 + i)}
            if t == friday or (monday_z27 and t == monday):
                b["NQZ27"] = bar(20_200.0 + i)
            rows.append((float(t), b))
        return hold, tb, rows, float(friday)

    def test_a_first_bar_between_sessions_is_refused_live_as_in_a_backtest(self):
        """Audit 0.8.0: a backtest refuses a contract's first daily bar between two sessions; live refuses it too,
        at its row and with the backtest's message, even when neither the held nor the next contract has a bar in
        the row. The refused row changes nothing, so the recorded chain replays as a backtest."""
        for monday_z27 in (False, True):
            hold, tb, rows, friday = self.good_friday(monday_z27)
            whole = pd.DataFrame([{"t": pd.Timestamp(int(t), unit="us", tz="UTC"), "contract": c, **v}
                                  for t, b in rows for c, v in b.items()])
            with self.assertRaises(ValueError) as batch:
                quiet(hold.backtest, wf.Chain(whole, tb), engine="python")
            self.assertRegex(str(batch.exception), r"^chain bars of NQZ27: the daily bar at 2027-03-25 "
                                                   r"22:00:00\+00:00 .* starts between two sessions")
            results = {}
            for eng in self.ENGINES:
                with self.subTest(monday_z27=monday_z27, engine=eng):
                    lv = hold.live(contracts=tb, engine=eng)
                    steps = []
                    for t, b in rows:
                        if t == friday:
                            with self.assertRaises(ValueError) as live:
                                quiet(lv.update, t, bars=b)
                            self.assertEqual(str(live.exception), str(batch.exception))
                            continue
                        steps.append(quiet(lv.update, t, bars=b))   # Monday's row too, the held contract included
                    self.assertEqual(len(steps), len(rows) - 1)
                    self.assertNotIn(friday, lv.chain.t.tolist())   # the refused row left nothing behind
                    res = quiet(hold.backtest, lv.chain, engine=eng)
                    rep = quiet(hold.backtest, lv.log, engine=eng)
                    cols = list(res.bars.columns)
                    vals = pd.DataFrame([x.values for x in steps if x is not None])
                    self.assertTrue(same(vals[cols].to_numpy(), res.bars[cols].to_numpy()))
                    self.assertTrue(same(rep.bars[cols].to_numpy(), res.bars[cols].to_numpy()))
                    results[eng] = res.bars[cols].to_numpy()
            if len(results) == 2:
                self.assertTrue(same(results["python"], results["rust"]))

    def test_the_rust_stream_refuses_a_first_bar_between_sessions_itself(self):
        """The Rust stream's own check (for C ABI callers, who don't go through `LiveChain`): the Good Friday row
        straight to `Stream::update_chain` is refused, and the stream is unchanged."""
        if not RUST:
            self.skipTest("the Rust engine isn't built")
        hold, tb, rows, friday = self.good_friday(monday_z27=True)
        lv = hold.live(contracts=tb, engine="rust")
        stream = lv._inner._stream
        index = {c: i for i, c in enumerate(tb["contract"])}
        def order(b):
            return sorted((index[c], tuple(v[f] for f in wf.RAW)) for c, v in b.items())
        for t, b in rows:
            if t == friday:
                before = repr(stream.chain_state())   # repr: the row holds NaN
                with self.assertRaisesRegex(Exception, "starts between two sessions of the chain's calendar"):
                    stream.update_chain(t, order(b))
                self.assertEqual(repr(stream.chain_state()), before)
                continue
            stream.update_chain(t, order(b))

    def test_another_table_is_another_program(self):
        s = long_from_entry()
        lv = s.live(contracts=table())
        st = lv.state_bytes()
        with self.assertRaises(weir.snapshot.WrongProgramError):
            weir.load_state(s, st, contracts=table("2026-06", "2027-12"))

    def test_signals_live_on_rust(self):
        if not RUST:
            self.skipTest("the Rust engine isn't built")

        @signal(futures=nq())
        def ret(t: Time, close: P) -> Ratio:
            return adjusted(close) / lag(adjusted(close), 1)
        ch = random_chain(17)
        batch = quiet(ret.backtest, ch, engine="python")
        lv = ret.live(contracts=chain_table(ch), engine="rust")
        got = [quiet(lv.update, t, bars=b) for t, b in rows_of(ch)]
        self.assertTrue(same([g for g in got if g is not None], batch))

    def test_w0243(self):
        lv = long_from_entry().live(contracts=table("2026-09", "2026-12"))
        with self.assertRaises(WeirError) as cm:
            lv.warmup(hand_chain(hand_case_rows()))
        self.assertEqual(cm.exception.codes, ["W0243"])


# =====================================================================================================================
def _bar(p, oi=None):
    b = {"open": p, "high": p, "low": p, "close": p, "volume": 100.0}
    if oi is not None:
        b["open_interest"] = oi
    return b


def _exact(x):
    """A value, list or dict with every float as its bits: -0.0 and 0.0 differ, NaN equals NaN."""
    if isinstance(x, float):
        return ("f", np.float64(x).view(np.uint64).item())
    if isinstance(x, dict):
        return tuple(sorted((k, _exact(v)) for k, v in x.items()))
    if isinstance(x, (list, tuple)):
        return tuple(_exact(v) for v in x)
    return x


def _step_key(step):
    if step is None:
        return None
    return _exact((dict(step.values), list(step.intents), list(step.expected_fills), step.roll, step.contract))


def _oi_strategy():
    fut = wf.Futures(wf.NQ, roll=wf.Roll.open_interest(), bar="1h", calendar=CME)

    @strategy(futures=fut, size=contracts(1), capital=1_000_000)
    def s(t: Time, open: P, high: P, low: P, close: P) -> Orders:
        a = adjusted(close)
        return Orders(entry=where(a > ema(a, 3), 1.0, 0.0))
    return s


class LiveRows(unittest.TestCase):
    """Review of design 0038 phase 3: a refused row changes nothing, rows come after the last one accepted, and a
    snapshot carries everything a live object reads on the next row, on both engines."""
    ENGINES = LiveAndSnapshots.ENGINES
    H = 3_600_000_000

    def test_a_refused_row_changes_nothing(self):
        t0 = us("2026-12-01 10:00")
        for name, s, oi in (("from_entry", long_from_entry(), None), ("open_interest", _oi_strategy(), 500.0)):
            states = {}
            for eng in self.ENGINES:
                with self.subTest(name, engine=eng):
                    lv = s.live(contracts=table(), engine=eng)
                    quiet(lv.update, t0, bars={"NQZ26": _bar(21000.0, oi)})
                    before = lv.state_bytes()
                    # too close to the last row: refused by the stage, after the row's contract bar was read
                    with self.assertRaises(ValueError):
                        quiet(lv.update, t0 + self.H // 2, bars={"NQH27": _bar(21200.0, None if oi is None else 9e3)})
                    self.assertEqual(lv.state_bytes(), before)
                    self.assertEqual(len(lv.chain.t), 1)
                    # so the next valid row, with a bar of that contract half a bar later, is accepted
                    quiet(lv.update, t0 + self.H, bars={"NQZ26": _bar(21000.0, oi), "NQH27": _bar(21200.0, oi)})
                    self.assertEqual(len(lv.chain.t), 3)
                    states[eng] = lv.state_bytes()
            if len(states) == 2:
                self.assertEqual(states["python"], states["rust"])

    def test_rows_come_after_the_last_one_accepted(self):
        t0 = us("2026-12-01 10:00")
        s = long_from_entry()
        for eng in self.ENGINES:
            with self.subTest(engine=eng):
                lv = s.live(contracts=table(), engine=eng)
                quiet(lv.update, t0, bars={"NQZ26": _bar(21000.0)})
                # a far contract's bar only: the program doesn't see the row, but it's the last one accepted
                self.assertIsNone(quiet(lv.update, t0 + 3 * self.H, bars={"NQM27": _bar(21300.0)}))
                for live in (lv, quiet(weir.load_state, s, lv.state_bytes(), engine=eng, contracts=table())):
                    with self.assertRaisesRegex(ValueError, "doesn't come after the last one"):
                        quiet(live.update, t0 + 2 * self.H, bars={"NQZ26": _bar(21001.0)})
                    with self.assertRaisesRegex(ValueError, "doesn't come after the last one"):
                        quiet(live.update, t0 + 3 * self.H, bars={"NQZ26": _bar(21001.0)})
                    quiet(live.update, t0 + 4 * self.H, bars={"NQZ26": _bar(21001.0)})
                self.assertEqual(list(lv.chain.times), [t0, t0 + 3 * self.H, t0 + 4 * self.H])

    def test_a_restore_on_every_bar(self):
        """Restored on every bar, alternating engines: every step equal, bit for bit, to an uninterrupted run, the
        roll legs' quantities and a reversal's contracts included (the position before the fill bar is in the
        snapshot)."""
        cases = [(hand_chain(hand_case_rows()), long_from_entry(), table())]
        for seed in (0, 3, 5):
            ch = random_chain(310 + seed)
            cases.append((ch, random_strategy(seed), chain_table(ch)))
        rolled = 0
        for ch, s, tb in cases:
            rows = list(rows_of(ch))
            for first in self.ENGINES:
                with self.subTest(s.name, engine=first):
                    lv = s.live(contracts=tb, engine=first)
                    steps = [quiet(lv.update, t, bars=b) for t, b in rows]
                    want = [_step_key(x) for x in steps]
                    rolled += sum(f["kind"] == "roll" and f["qty"] != 0.0
                                  for x in steps if x is not None for f in x.expected_fills)
                    lv = s.live(contracts=tb, engine=first)
                    got = []
                    for i, (t, b) in enumerate(rows):
                        st = lv.state_bytes()
                        eng = self.ENGINES[(i + self.ENGINES.index(first)) % len(self.ENGINES)]
                        lv = quiet(weir.load_state, s, st, engine=eng, contracts=tb)
                        self.assertEqual(lv.state_bytes(), st)
                        got.append(_step_key(quiet(lv.update, t, bars=b)))
                    for i, (a, b) in enumerate(zip(want, got)):
                        self.assertEqual(a, b, f"row {i}")
        self.assertGreater(rolled, 0)  # positions held into roll fills, whose legs' quantities the restore needs

    def test_a_restore_gives_back_its_bytes(self):
        ch = random_chain(301)
        s, tb = random_strategy(1), chain_table(ch)
        rows = list(rows_of(ch))
        for eng in self.ENGINES:
            lv = s.live(contracts=tb, engine=eng)
            for t, b in rows[:50]:
                quiet(lv.update, t, bars=b)
            st = lv.state_bytes()
            after = set()
            for back in self.ENGINES:
                with self.subTest(engine=eng, restored_on=back):
                    again = quiet(weir.load_state, s, st, engine=back, contracts=tb)
                    self.assertEqual(again.state_bytes(), st)
                    quiet(again.update, *rows[50][:1], bars=rows[50][1])
                    after.add(again.state_bytes())
            self.assertEqual(len(after), 1)

    def test_a_large_open_interest_table(self):
        """More open-interest values waiting than the Rust stream reserves at first (1,024): both engines take them."""
        s = _oi_strategy()
        base = chain(5, 400)
        df = pd.DataFrame({"t": pd.to_datetime(base.t.astype(np.int64), unit="us", utc=True),
                           "contract": [base.contracts[k] for k in base.k], **{c: base.values[c] for c in wf.RAW}})
        days = pd.date_range("2026-08-20", "2027-03-12", freq="6h", tz="UTC") + pd.Timedelta(hours=13, minutes=30)
        oi = pd.DataFrame([(c, d, float(1000 + 10 * i + 500 * j)) for j, c in enumerate(base.contracts)
                           for i, d in enumerate(days)], columns=["contract", "known_at", "open_interest"])
        tb = pd.DataFrame({"contract": base.contracts, "last_trade": base.last_trade.astype(np.int64),
                           "first_notice": base.first_notice})
        ch = wf.Chain(df, tb, open_interest=oi)
        self.assertGreater(len(oi), 2048)
        batch = quiet(s.backtest, ch, engine="python").bars
        states = {}
        for eng in self.ENGINES:
            with self.subTest(engine=eng):
                lv = s.live(contracts=tb, engine=eng)
                quiet(lv.warmup, ch)
                self.assertEqual(len(lv.log), len(batch))
                states[eng] = lv.state_bytes()
                back = quiet(weir.load_state, s, states[eng], engine=eng, contracts=tb)
                for k in range(1200):  # pushed one by one after the restore, past the reserve again
                    back.open_interest(base.contracts[-1], known_at=us("2027-06-01 13:30") + k, value=float(k))
        if len(states) == 2:
            self.assertEqual(states["python"], states["rust"])


def _wide_chain(hours=40):
    """A chain of 71 monthly contracts, each with a bar on every row, over the first one's roll: (strategy, chain,
    table). More bars a row than the 64 the Rust stream once held (LUC-160)."""
    spec = wf.Spec("NQ", point_value=20.0, tick=0.25, months=wf.MONTH_CODES, expiry=wf.cme_equity_index_expiry)

    @strategy(futures=wf.Futures(spec, bar="1h", calendar=CME), size=contracts(1), capital=1_000_000)
    def wide(t: Time, open: P, high: P, low: P, close: P) -> Orders:
        a = adjusted(close)
        return Orders(entry=where(a > ema(a, 3), 1.0, 0.0))
    tb = spec.listing("2024-01", "2029-11", calendar=CME)
    rows = []
    for i, t in enumerate(grid("2024-01-10 10:00", "2024-01-20 00:00", 3_600_000_000)[:hours]):
        for k, name in enumerate(tb["contract"]):
            if t < tb["last_trade"][k]:
                p = 20_000.0 + 2.0 * (i * 7 % 11) + 5.0 * k
                rows.append([pd.Timestamp(int(t), unit="us", tz="UTC"), name, p, p + 1, p - 1, p + 0.25, 100.0 + k])
    df = pd.DataFrame(rows, columns=["t", "contract", "open", "high", "low", "close", "volume"])
    return wide, wf.Chain(df, tb), tb


class WideRows(unittest.TestCase):
    """LUC-160: a live row may hold a bar of every contract in the table, on both engines, as a backtest's does."""
    ENGINES = LiveAndSnapshots.ENGINES

    def test_live_takes_a_bar_of_every_contract(self):
        s, ch, tb = _wide_chain()
        rows = list(rows_of(ch))
        self.assertEqual({len(b) for _, b in rows}, {71})
        runs = [quiet(s.backtest, ch, engine=e) for e in self.ENGINES]
        self.assertEqual(len(runs[0].futures.rolls), 1)
        for r in runs:
            for c in runs[0].bars.columns:
                self.assertTrue(same(r.bars[c], runs[0].bars[c]), c)
        states = set()
        for eng in self.ENGINES:
            with self.subTest(engine=eng):
                lv = s.live(contracts=tb, engine=eng)
                steps = []
                for i, (t, b) in enumerate(rows):
                    if i == 20:  # the room comes back with a restore
                        lv = quiet(weir.load_state, s, lv.state_bytes(), engine=eng, contracts=tb)
                    steps.append(quiet(lv.update, t, bars=b).values)
                for c in runs[0].bars.columns:
                    if c in steps[0]:
                        self.assertTrue(same([v[c] for v in steps], runs[0].bars[c]), c)
                states.add(lv.state_bytes())
        self.assertEqual(len(states), 1)


def _intraday_oi_case(bar, hour, published, rule="open_interest"):
    """A strategy on `bar` bars starting at `hour` Chicago, one a day, with a per-row open-interest column published
    at `published`: with 12h bars from 15:00 and "00:00", a bar's end passes the publication of its own value."""
    roll = wf.Roll.open_interest(published=published) if rule == "open_interest" else wf.Roll.volume()
    fut = wf.Futures(wf.NQ, roll=roll, bar=bar, calendar=CME)

    @strategy(futures=fut, size=contracts(1), capital=1_000_000)
    def s(t: Time, open: P, high: P, low: P, close: P) -> Orders:
        a = adjusted(close)
        return Orders(entry=where(a > ema(a, 3), 1.0, 0.0))
    tb = wf.NQ.listing("2026-09", "2027-03", calendar=CME)
    names = list(tb["contract"])
    last = dict(zip(names, tb["last_trade"]))
    rows = []
    for i, d in enumerate(pd.bdate_range("2026-08-24", "2027-03-10")):
        t = (pd.Timestamp(d.date()).tz_localize("America/Chicago") + pd.Timedelta(hours=hour)).tz_convert("UTC")
        for j, n in enumerate(names):
            if t.value // 1000 >= last[n]:
                continue
            p = 20000 + i + 50 * j
            oi = 1000.0 + (i * (j + 1) * 37 % 500) + (200 * j if i % 7 else -300 * j)
            rows.append([t, n, p, p + 1, p - 1, p, 100.0, oi])
    df = pd.DataFrame(rows, columns=["t", "contract", "open", "high", "low", "close", "volume", "open_interest"])
    live_rows = [(int(t.value // 1000), {r.contract: {"open": r.open, "high": r.high, "low": r.low, "close": r.close,
                                                      "volume": r.volume, "open_interest": r.open_interest}
                                         for r in g.itertuples()}) for t, g in df.groupby("t", sort=True)]
    return s, wf.Chain(df, tb), tb, live_rows


def _reseal(data: bytes) -> bytes:
    return data[:-8] + struct.pack("<Q", weir.snapshot.fnv1a(data[:-8]))


class RefusalMessages(unittest.TestCase):
    """LUC-156: a row live refuses raises the backtest's exact message, on both engines, and changes nothing. The
    backtest is of the rows accepted and then the refused one."""
    ENGINES = LiveAndSnapshots.ENGINES
    H = 3_600_000_000

    @staticmethod
    def hold(fut):
        @strategy(futures=fut, size=contracts(1), capital=100_000, bar=fut.bar)
        def hold(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=1.0)
        return hold

    @staticmethod
    def backtest_of(s, tb, rows, engine="python"):
        df = pd.DataFrame([{"t": pd.Timestamp(int(t), unit="us", tz="UTC"), "contract": c, **v}
                           for t, b in rows for c, v in b.items()])
        return quiet(s.backtest, wf.Chain(df, tb), engine=engine)

    def assert_refused_alike(self, s, tb, rows, bad, restored=False):
        """Live on each engine takes ``rows``, then refuses ``bad`` with a backtest's message: returns it."""
        with self.assertRaises(ValueError) as batch:
            self.backtest_of(s, tb, [*rows, bad])
        want = str(batch.exception)
        for eng in self.ENGINES:
            with self.subTest(engine=eng, restored=restored):
                lv = s.live(contracts=tb, engine=eng)
                for t, b in rows:
                    quiet(lv.update, t, bars=b)
                before = lv.state_bytes()
                if restored:
                    lv = quiet(weir.load_state, s, before, engine=eng, contracts=tb)
                seen = len(lv.chain.t)
                with warnings.catch_warnings():
                    warnings.simplefilter("error")   # a refusal warns of nothing
                    with self.assertRaises(ValueError) as live:
                        lv.update(bad[0], bars=bad[1])
                self.assertEqual(str(live.exception), want)
                self.assertEqual(lv.state_bytes(), before)
                self.assertEqual(len(lv.chain.t), seen)
        return want

    def test_the_backtests_message(self):
        daily, hourly = self.hold(nq(bar="1D")), self.hold(nq())
        march, dec = table("2027-06", "2027-12"), table()
        b, off = _bar(21000.0), {**_bar(21000.0), "low": 20999.1}
        thu, fri = us("2027-03-24 17:00"), us("2027-03-25 17:00")   # Friday 26 March 2027: Good Friday
        t0 = us("2026-12-01 10:00")
        h = self.H
        cases = {
            "the held contract's bar on a holiday": (
                daily, march, [(thu, {"NQM27": b, "NQU27": b})], (fri, {"NQM27": b}),
                r"^chain bars of NQM27: the daily bar at 2027-03-25 22:00:00\+00:00 .* starts between two sessions"),
            "two contracts' bars on a holiday, one its first": (
                daily, march, [(thu, {"NQM27": b})], (fri, {"NQU27": b, "NQM27": b}),
                "^chain bars of NQM27: the daily bar at .* starts between two sessions"),
            "a contract's bars in one session": (
                daily, march, [(thu, {"NQM27": b})], (thu + h, {"NQM27": b}),
                "^chain bars of NQM27: the daily bars at .* are both in the session of trading date 2027-03-25"),
            "rows in one session": (
                daily, march, [(thu, {"NQM27": b})], (thu + h, {"NQU27": b}),
                "^chain rows: the daily bars at .* are both in the session of trading date 2027-03-25"),
            "a contract's bars too close": (
                hourly, dec, [(t0, {"NQZ26": b})], (t0 + h // 2, {"NQZ26": b}),
                "^chain bars of NQZ26: bars at .* are 30 minutes apart"),
            "rows too close": (
                hourly, dec, [(t0, {"NQZ26": b})], (t0 + h // 2, {"NQH27": b}),
                "^chain rows: bars at .* are 30 minutes apart"),
            "a price off the grid": (
                hourly, dec, [(t0, {"NQZ26": b})], (t0 + h, {"NQZ26": off}),
                r"^chain bars: the low of NQZ26 at 2026-12-01 17:00:00\+00:00 is 20999.1, off NQ's tick grid"),
            "a price off the grid and bars too close": (
                hourly, dec, [(t0, {"NQZ26": b})], (t0 + h // 2, {"NQZ26": b, "NQH27": off}),
                "^chain bars: the low of NQH27 at .* is 20999.1, off NQ's tick grid"),
            "no contract left to hold": (
                hourly, dec, [], (us("2027-12-17 03:00"), {"NQZ27": b}), "^no contract of the table can be held at"),
        }
        for name, (s, tb, rows, bad, want) in cases.items():
            for restored in (False, True):
                with self.subTest(name):
                    self.assertRegex(self.assert_refused_alike(s, tb, rows, bad, restored), want)
            if RUST:
                with self.subTest(name, backtest="rust"), self.assertRaisesRegex(ValueError, want):
                    self.backtest_of(s, tb, [*rows, bad], "rust")

    def test_random_rows(self):
        """Random bad rows after random histories (several faults in one row among them): the message a backtest
        gives, or a row both engines take."""
        from test_futures import grid
        progs = {(k, bar): self.hold(nq(getattr(wf.Roll, k)(), bar=bar))
                 for k in ("before_expiry", "volume", "open_interest") for bar in ("1h", "1D")}
        tables = {"1h": table("2026-12", "2027-12"), "1D": table("2027-06", "2027-12")}
        friday = us("2027-03-25 17:00")
        times = {"1h": grid("2026-12-01 00:00", "2026-12-03 00:00", self.H),
                 "1D": np.sort(np.r_[grid("2027-03-15 00:00", "2027-04-09 00:00", wf._bar_us("1D")), friday])}
        seen = {}
        for seed in range(150):
            rng = np.random.default_rng(15600 + seed)
            kind, bar = list(progs)[seed % len(progs)]
            s, tb = progs[kind, bar], tables[bar]
            names = list(tb["contract"])

            def row(off=0.0):
                on = [c for c in names if rng.random() < 0.5] or [names[0]]
                rng.shuffle(on)
                out = {}
                for c in on:
                    b = _bar(20_000.0 + 0.25 * int(rng.integers(0, 400)), 500.0 if kind == "open_interest" else None)
                    out[c] = {f: v + 0.1 if f in wf.PRICES and rng.random() < off else v for f, v in b.items()}
                return out
            ts = [int(t) for t in times[bar]]
            i = int(rng.integers(6, len(ts))) if bar == "1h" or rng.random() < 0.5 else ts.index(friday)
            rows = [(t, row()) for t in ts[i - int(rng.integers(1, 6)):i] if t != friday]
            last = rows[-1][0] if rows else ts[i] - 24 * self.H
            t = [ts[i], last + self.H // 2, last + self.H * int(rng.integers(1, 60))][int(rng.integers(3))]
            bad = (t, row(0.3 if rng.random() < 0.3 else 0.0))
            with self.subTest(seed=seed):
                refused = []
                for eng in self.ENGINES:
                    lv = s.live(contracts=tb, engine=eng)
                    for at, b in rows:
                        quiet(lv.update, at, bars=b)
                    try:
                        quiet(lv.update, bad[0], bars=bad[1])
                        refused.append(False)
                    except ValueError:
                        refused.append(True)
                self.assertEqual(len(set(refused)), 1)
                if refused[0]:
                    want = self.assert_refused_alike(s, tb, rows, bad, bool(rng.random() < 0.3))
                    key = " ".join(want.split(":")[0].split()[:2]) + (" off" if "off NQ" in want else "")
                    seen[key] = seen.get(key, 0) + 1
        self.assertEqual(set(seen), {"chain bars", "chain bars off", "chain rows"}, seen)
        self.assertGreater(sum(seen.values()), 60)

    def test_a_row_before_the_last_one_with_bars_too_close(self):
        """A contract's bar too close to its own last one, in a row no later than the last row: both engines name
        the contract's bars first, as a backtest of the same bars does."""
        s, tb, t0, b = self.hold(nq()), table(), us("2026-12-01 10:00"), _bar(21000.0)
        # NQM27 is neither held nor next, so the program doesn't see its row, and the two rows may be close
        rows = [(t0, {"NQM27": b}), (t0 + self.H // 2, {"NQZ26": b})]
        for minutes in (15, 30):
            with self.subTest(minutes=minutes):
                want = self.assert_refused_alike(s, tb, rows, (t0 + minutes * 60_000_000, {"NQM27": b}))
                self.assertRegex(want, f"^chain bars of NQM27: bars at .* are {minutes} minutes apart")

    def test_a_table_the_caller_changes_later(self):
        """The contract table is the live object's own: changing the caller's afterwards changes no message."""
        s, t0, b = self.hold(nq()), us("2026-12-01 10:00"), _bar(21000.0)
        for eng in self.ENGINES:
            with self.subTest(engine=eng):
                tb = table()
                lv = s.live(contracts=tb, engine=eng)
                lv.update(t0, bars={"NQZ26": b})
                tb.drop(tb.index[-1], inplace=True)
                with self.assertRaisesRegex(ValueError, "^chain bars of NQZ26: bars at .* are 30 minutes apart"):
                    lv.update(t0 + self.H // 2, bars={"NQZ26": b})
                self.assertEqual(len(lv.chain.contracts), len(table()))

    def test_rusts_error_when_the_python_stage_cant_be_rebuilt(self):
        """Whatever goes wrong rebuilding the Python stage, the refusal is still reported, in Rust's words."""
        if not RUST:
            self.skipTest("the Rust engine isn't built")
        t0, b = us("2026-12-01 10:00"), _bar(21000.0)
        for error in (weir.snapshot.WrongProgramError(1, 2), RuntimeError("x"), KeyError("x")):
            with self.subTest(error=type(error).__name__):
                lv = self.hold(nq()).live(contracts=table(), engine="rust")
                lv.update(t0, bars={"NQZ26": b})
                before = lv.state_bytes()
                with mock.patch.object(wf, "load_state", side_effect=error):
                    with self.assertRaisesRegex(ValueError, "^bars at .* µs are closer than the chain's bar"):
                        lv.update(t0 + self.H // 2, bars={"NQZ26": b})
                self.assertEqual(lv.state_bytes(), before)

    def test_a_price_no_tick_count_holds(self):
        """An infinite price, or one past 2^53 ticks: the message names its bar, not the chain's first."""
        s, tb, t0, b = self.hold(nq()), table(), us("2026-12-01 10:00"), _bar(21000.0)
        for v in (math.inf, -math.inf, 1e300, 2.0 ** 60):
            with self.subTest(price=v):
                want = self.assert_refused_alike(s, tb, [(t0, {"NQZ26": b, "NQH27": b})],
                                                 (t0 + self.H, {"NQZ26": b, "NQH27": {**b, "high": v}}))
                self.assertEqual(want, f"chain bars: the high of NQH27 at 2026-12-01 17:00:00+00:00 is {v!r}, "
                                       "off NQ's tick grid (0.25)")

    def test_the_rust_stream_keeps_its_own_text(self):
        if not RUST:
            self.skipTest("the Rust engine isn't built")
        lv = self.hold(nq(bar="1D")).live(contracts=table("2027-06", "2027-12"), engine="rust")
        t, b = us("2027-03-24 17:00"), _bar(21000.0)
        lv.update(t, bars={"NQM27": b})
        with self.assertRaisesRegex(ValueError, rf"^the daily bars at {t} and {t + self.H} µs are in one session"):
            lv._inner._stream.update_chain(t + self.H, [(1, tuple(b[f] for f in wf.RAW))])


class OwnOpenInterest(unittest.TestCase):
    """A row's own open interest is read by the row when its publication comes before the row's end, as in a backtest
    (review of 68b850c), and a refused row takes it back."""
    ENGINES = LiveAndSnapshots.ENGINES

    def test_live_equals_batch_when_a_bar_ends_after_the_publication(self):
        for bar, hour, published in (("12h", 15, "00:00"), ("12h", 15, "08:30"), ("1h", 10, "08:30")):
            s, ch, tb, rows = _intraday_oi_case(bar, hour, published)
            batch = quiet(s.backtest, ch, engine="python").bars
            cols = list(batch.columns)
            states = {}
            for eng in self.ENGINES:
                with self.subTest(bar=bar, published=published, engine=eng):
                    lv = s.live(contracts=tb, engine=eng)
                    out, prev = [], None
                    for t, b in rows:
                        if prev is not None and bar == "12h":  # refused (too close), after its own value was queued
                            before = lv.state_bytes()
                            with self.assertRaises(ValueError):
                                quiet(lv.update, prev + 6 * 3_600_000_000, bars=b)
                            self.assertEqual(lv.state_bytes(), before)
                        x = quiet(lv.update, t, bars=b)
                        prev = t
                        if x is not None:
                            out.append(x.values)
                    self.assertTrue(same(pd.DataFrame(out)[cols].to_numpy(), batch[cols].to_numpy()))
                    states[eng] = lv.state_bytes()
            if len(states) == 2:
                self.assertEqual(states["python"], states["rust"])

    def test_retract_takes_back_only_what_was_pushed_since_the_last_row(self):
        if not RUST:
            self.skipTest("the Rust engine isn't built")
        s, ch, tb, rows = _intraday_oi_case("12h", 15, "00:00")
        lv = s.live(contracts=tb, engine="rust")
        stream = lv._inner._stream
        quiet(lv.update, *rows[0][:1], bars=rows[0][1])
        before = lv.state_bytes()
        stream.open_interest(0, 1.0, 5.0)
        with self.assertRaises(ValueError):
            stream.retract_open_interest(2)
        stream.retract_open_interest(1)
        self.assertEqual(lv.state_bytes(), before)
        with self.assertRaises(ValueError):
            stream.retract_open_interest(1)
        with self.assertRaises(ValueError):  # capped: a huge reserve is refused, not an abort
            stream.reserve_chain(4, 1 << 45)
        with self.assertRaises(ValueError):
            stream.reserve_chain(65, 64)


class SnapshotFields(unittest.TestCase):
    """The chain section's new fields: a NaN with other bits, or a session accumulator whose close isn't a session's,
    is corrupt on both engines (review of 68b850c)."""
    ENGINES = LiveAndSnapshots.ENGINES

    def _state(self):
        s, ch, tb, rows = _intraday_oi_case("12h", 15, "00:00", rule="volume")
        lv = s.live(contracts=tb, engine="python")
        for t, b in rows[:90]:  # into the volume rule's window: a session accumulating
            quiet(lv.update, t, bars=b)
        self.assertIsNotNone(lv.stage.acc)
        return s, tb, lv

    def test_a_nan_a_snapshot_doesnt_write_is_corrupt(self):
        s, tb, lv = self._state()
        st = lv.state_bytes()
        row_at = len(st) - 8 - 13 * 8          # the 13 stage columns, before the checksum
        for at in (row_at - 8, row_at - 16, row_at, row_at + 8 * 12):   # position, last row, two stage columns
            for bits in (0x7FF8000000000001, 0xFFF8000000000000):
                bad = _reseal(st[:at] + struct.pack("<Q", bits) + st[at + 8:])
                for eng in self.ENGINES:
                    with self.subTest(at=at - row_at, bits=hex(bits), engine=eng):
                        with self.assertRaises(weir.snapshot.CorruptSnapshotError):
                            weir.load_state(s, bad, engine=eng, contracts=tb)
        canonical = _reseal(st[:row_at - 8] + struct.pack("<d", math.nan) + st[row_at:])  # a NaN position is fine
        for eng in self.ENGINES:
            self.assertEqual(quiet(weir.load_state, s, canonical, engine=eng, contracts=tb).state_bytes(), canonical)

    def test_a_last_bar_nan_a_snapshot_doesnt_write_is_corrupt(self):
        s, tb, lv = self._state()
        st = lv.state_bytes()
        bars = b"".join(struct.pack("<d", lv._last_bar.get(k, math.nan)) for k in range(len(lv._names)))
        self.assertEqual(st.count(bars), 1)
        at = st.index(bars)
        for bits in (0x7FF8000000000001, 0xFFF8000000000000):
            bad = _reseal(st[:at] + struct.pack("<Q", bits) + st[at + 8:])
            for eng in self.ENGINES:
                with self.subTest(bits=hex(bits), engine=eng):
                    with self.assertRaises(weir.snapshot.CorruptSnapshotError):
                        weir.load_state(s, bad, engine=eng, contracts=tb)

    def test_open_interest_waiting_is_capped_alike(self):
        """2^20 values may wait on either engine: a restore with 600,000 waiting takes one more (the Rust reserve
        grows only up to the cap), and with 2^20 both refuse the next push."""
        s, ch, tb, rows = _intraday_oi_case("12h", 15, "00:00")
        name = str(tb["contract"].iloc[-1])
        for n, fits in ((600_000, True), (1 << 20, False)):
            lv = s.live(contracts=tb, engine="python")
            quiet(lv.update, *rows[0][:1], bars=rows[0][1])
            base = us("2030-01-01 00:00")
            for i in range(n):  # straight into the queue: what `open_interest` pushes, without its checks
                lv._queue_oi(float(base + i), len(lv._names) - 1, float(i))
            st = lv.state_bytes()
            after = set()
            for eng in self.ENGINES:
                with self.subTest(waiting=n, engine=eng):
                    back = quiet(weir.load_state, s, st, engine=eng, contracts=tb)
                    if fits:
                        back.open_interest(name, known_at=base + n, value=1.0)
                        after.add(back.state_bytes())
                    else:
                        with self.assertRaisesRegex(ValueError, "more than 1048576 open-interest values waiting"):
                            back.open_interest(name, known_at=base + n, value=1.0)
                        self.assertEqual(back.state_bytes(), st)
            self.assertLessEqual(len(after), 1)

    def test_a_session_close_that_isnt_one_is_corrupt(self):
        s, tb, lv = self._state()
        st = lv.state_bytes()
        close = struct.pack("<d", float(lv.stage.sessions.closes[lv.stage.acc[0]]))
        self.assertEqual(st.count(close), 1)
        at = st.index(close)
        for v in (0.0, float(np.frombuffer(close, "<f8")[0]) + 1.0, math.nan, math.inf):
            bad = _reseal(st[:at] + struct.pack("<d", v) + st[at + 8:])
            for eng in self.ENGINES:
                with self.subTest(close=v, engine=eng):
                    with self.assertRaises(weir.snapshot.CorruptSnapshotError):
                        weir.load_state(s, bad, engine=eng, contracts=tb)


# =====================================================================================================================
class Sweeps(unittest.TestCase):
    def test_a_sweep_equals_each_setting_alone(self):
        ch = random_chain(41)

        def make(k):
            @strategy(futures=nq(), size=contracts(1), capital=1_000_000, costs=Costs(commission_per_unit=2.5))
            def sw(t: Time, open: P, high: P, low: P, close: P) -> Orders:
                a = adjusted(close)
                return Orders(entry=where(a > ema(a, k), 1.0, 0.0), exit=a < ema(a, 2 * k), stop=from_entry(-0.01))
            return sw
        res = quiet(weir.sweep, make, ch, grid={"k": [3, 6]}, workers=1)
        for k, row in zip([3, 6], res.table.itertuples()):
            alone = quiet(make(k).backtest, ch).stats()
            self.assertEqual(row.sharpe, alone["sharpe"])
            self.assertEqual(row.return_pct, alone["return_pct"])

    def test_fragility_still_refuses(self):
        with self.assertRaisesRegex(TypeError, "aren't defined on a chain"):
            from weir.fragility import fragility
            fragility(long_from_entry(), hand_chain(hand_case_rows()))


# =====================================================================================================================
class Goldens(unittest.TestCase):
    def test_the_golden_files_describe_their_programs(self):
        import futures_golden_program as g
        ch = g.chain()
        tb = pd.DataFrame({"contract": ch.contracts, "last_trade": ch.last_trade.astype(np.int64),
                           "first_notice": ch.first_notice})
        for name, make in g.GOLDENS.items():
            with self.subTest(name=name):
                with open(os.path.join(HERE, "golden", name + ".weir-ir"), encoding="utf-8") as f:
                    text = f.read()
                self.assertEqual(fingerprint(text), fingerprint(make().saved_ir(contracts=tb)))
                res = quiet(make().backtest, ch, engine="python")
                self.assertGreater(len(res.futures.rolls), 0)
                self.assertGreater(int(res.futures.rolls["carried"].sum()), 0)
                self.assertGreater(len(res.futures.fills), 0)


if __name__ == "__main__":
    unittest.main()
