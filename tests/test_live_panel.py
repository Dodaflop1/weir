"""Live panels and the Assembler (design 0004, phase 4: D6).

* **Live == backtest** on both engines, for random panel programs (random
  ``cs_*`` ops with ``by=`` / ``among=``) and random panel strategies, fed one
  cross-section per timestamp with instruments listing and delisting
  mid-stream: every output equals the backtest of the original panel, and the
  backtest of ``live.log`` bit for bit; strategy trades too.
* **The Assembler**: random arrival orders and delays for the same panel,
  closed by the D6 rule on a fake clock. Every run's log, re-run as a
  backtest, reproduces its live outputs bit for bit. With no late ticks the
  log equals the original panel; with late ticks the difference is exactly
  the reported late rows.
* Hand cases for each closing rule, late ticks, the universe, errors, time
  inputs, delistings and a restart by replay.
* **Planted bugs**, each caught and then reverted: a late tick included, a
  deadline that closes a timestamp early, a log missing presence, a lane
  added with non-fresh state, and lanes numbered in arrival order.
"""

import math
import os
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import weir  # noqa: E402
from test_cross_section import SIGNALS, cs_panel, program_panel, random_panel_signal  # noqa: E402
from test_guarantees import same  # noqa: E402
from test_panel_strategies import ohlc_panel, panel_case  # noqa: E402
from weir import (Bool, Category, Orders, Price, Ratio, Time, WeirWarning, cs_demean, cs_rank, cs_zscore, engine_py,  # noqa: E402
                  hour, lag, live as live_mod, panel, rolling_mean, signal, strategy, where)
from weir.live import Assembler, LivePanel  # noqa: E402
from weir.run import order_id  # noqa: E402
from weir.run.program import fingerprint  # noqa: E402
from weir.orders import Strategy, delist_flags  # noqa: E402

HAS_RUST = weir.engine() == "rust"
ENGINES = ["python", "rust"] if HAS_RUST else ["python"]
N_SEEDS = int(os.environ.get("WEIR_LIVE_PANELS", "16"))


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return fn(*args, **kwargs)


def with_nan_rows(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Some present rows with every value NaN: presence that only the row itself carries."""
    rng = np.random.default_rng(seed + 7)
    out = df.copy()
    rows = np.flatnonzero(rng.random(len(df)) < 0.06)
    out.iloc[rows, :] = np.nan
    return out


def signal_case(seed: int):
    return random_panel_signal(seed), with_nan_rows(program_panel(seed), seed)


def is_strategy(s) -> bool:
    return isinstance(s, Strategy)


def panel_rows(s, df: pd.DataFrame):
    """The panel cut into cross-sections: [(t, {inst: row})] in time order, and
    (long, grid). A strategy's rows carry the backtest's delisting flags."""
    long = panel.from_long(df, {})
    g = panel.grid(long)
    cols = {c: df[c].to_numpy() for c in df.columns}
    delist = delist_flags(g) if is_strategy(s) else None
    out = []
    for ti in range(g.presence.shape[0]):
        rows = {}
        rr = g.rows[ti, np.flatnonzero(g.presence[ti])]
        for r in rr.tolist():
            row = {c: v[r] for c, v in cols.items()}
            if delist is not None:
                row[Strategy.DELIST_INPUT] = bool(delist[r])
            rows[long.instruments[r]] = row
        out.append((long.level0[int(rr[0])], rows))
    return out, long, g


def first_universe(sections) -> list:
    return list(sections[0][1]) if sections else []


def vectors(s, result) -> dict:
    """``update``'s result -> {inst: outputs as a list, in the program's output order}."""
    if is_strategy(s):
        return {inst: [*st.values.values(), result.equity, result.cash] for inst, st in result.steps.items()}
    if s.output_names is None:
        return {inst: [v] for inst, v in result.items()}
    return {inst: list(v.values()) for inst, v in result.items()}


def feed(s, df, engine):
    """Live, one cross-section per timestamp, instruments added as they list.
    Returns (outputs (k, R) in df's row order, outputs (k, R_log) in log order, live)."""
    sections, long, g = panel_rows(s, df)
    live = s.live(universe=first_universe(sections), engine=engine)
    k = len(s.bar_columns) if is_strategy(s) else len(s.ir.outputs)  # a strategy's bars: design 0016, D3
    by_row = np.full((k, len(long)), np.nan)
    in_log = []
    pos = {}
    for r in range(len(long)):
        pos[(g.t[r], long.instruments[r])] = r
    for ti, (t, rows) in enumerate(sections):
        for inst in rows:
            if inst not in live.universe:
                live.add(inst)
        out = vectors(s, live.update(t, rows))
        for inst, v in out.items():
            by_row[:, pos[(ti, inst)]] = v
            in_log.append(v)
    return by_row, np.array(in_log, dtype=float).reshape(-1, k).T, live


def backtest_matrix(s, data, engine) -> np.ndarray:
    res = quiet(s.backtest, data, engine=engine)
    if is_strategy(s):
        return res.bars.to_numpy().T
    return res.to_numpy().T if isinstance(res, pd.DataFrame) else res.to_numpy().reshape(1, -1)


def same_frame(log: pd.DataFrame, df: pd.DataFrame, cols) -> bool:
    """The same (timestamp, instrument) rows with the same values, bit for bit (NaN == NaN)."""
    a = log[cols].sort_index()
    b = df[cols].sort_index()
    if not a.index.equals(b.index):
        return False
    return same(a.to_numpy(dtype=float), b.to_numpy(dtype=float))


def check_live(cases, engine) -> list:
    """Live == backtest(panel) == backtest(log), bit for bit; the log is the panel."""
    failures = []
    for seed, s, df in cases:
        by_row, in_log, live = quiet(feed, s, df, engine)
        if not same(by_row, backtest_matrix(s, df, engine)):
            failures.append((seed, engine, "live != backtest"))
        if len(df):
            if not same(in_log, backtest_matrix(s, live.log, engine)):
                failures.append((seed, engine, "backtest(log) != live"))
            if not same_frame(live.log, df, list(df.columns)):
                failures.append((seed, engine, "log != panel"))
    return failures


def signal_cases(seeds):
    return [(seed, *signal_case(seed)) for seed in seeds]


def strategy_cases(seeds):
    """The first ``len(seeds)`` random panel strategies (reversing ones included: design 0016)."""
    out = []
    seed = seeds.start if isinstance(seeds, range) else min(seeds)
    while len(out) < len(seeds):
        case = panel_case(seed)
        if case is not None:
            out.append((seed, case[0], case[2]))
        seed += 1
    return out


# --- the Assembler under random arrivals ---------------------------------------------
class FakeClock:
    def __init__(self, now=0.0):
        self.now = now

    def __call__(self):
        return self.now


def arrivals(sections, seed, jitter, late_p, spacing=1.0):
    """Every tick with an arrival time: timestamp k's ticks arrive in
    [k * spacing, k * spacing + jitter), and with probability ``late_p`` a
    tick is held back a further 0.5 to 3 spacings. An instrument listing at
    timestamp k is announced (``add``) at k * spacing, before any of its
    ticks, as exchanges announce listings ahead. Sorted by arrival; each
    event is (time, t, instrument, row), row None for a listing."""
    rng = np.random.default_rng(seed)
    events, seen = [], set(sections[0][1]) if sections else set()
    for k, (t, rows) in enumerate(sections):
        for inst, row in rows.items():
            if inst not in seen:
                seen.add(inst)
                events.append((k * spacing, t, inst, None))
            at = k * spacing + rng.uniform(0, jitter)
            if rng.random() < late_p:
                at += rng.uniform(0.5, 3.0) * spacing
            events.append((at, t, inst, row))
    order = sorted(range(len(events)), key=lambda i: (events[i][0], events[i][3] is not None))
    return [events[i] for i in order]


def assemble(s, df, seed, engine, *, jitter, late_p, deadline, poll_every=0.25):
    """Feed ``df`` tick by tick through an Assembler on a fake clock. Returns
    (live outputs (k, R_log) in log order, live, assembler)."""
    sections, _, _ = panel_rows(s, df)
    clock = FakeClock()
    live = s.live(universe=first_universe(sections), engine=engine)
    asm = live.assembler(expect="universe", deadline=deadline, clock=clock)
    got = []
    next_poll = poll_every

    def take(steps):
        for st in steps:
            got.extend(vectors(s, st.values).values())

    for at, t, inst, row in arrivals(sections, seed, jitter, late_p):
        while next_poll <= at:  # a timer between ticks
            clock.now = next_poll
            take(asm.poll())
            next_poll += poll_every
        clock.now = at
        if row is None:
            live.add(inst)
        else:
            take(asm.push(inst, t, row))
    take(asm.flush())
    k = len(s.bar_columns) if is_strategy(s) else len(s.ir.outputs)
    return np.array(got, dtype=float).reshape(-1, k).T, live, asm


def late_mismatch(df, live, asm, s) -> str | None:
    """The log is the panel minus exactly the reported late rows (values bit for bit)."""
    cols = list(df.columns)
    log = live.log
    late = {(pd.Timestamp(x.t), x.instrument) for x in asm.late}
    if len(late) != len(asm.late):
        return "a tick reported late twice"
    full = set(df.index)
    kept = set(log.index)
    if kept - full:
        return "the log has rows the panel doesn't"
    if full - kept != late:
        return "the missing rows are not the late ones"
    for x in asm.late:
        want = df.loc[(x.t, x.instrument), cols].to_numpy(dtype=float)
        if not same(np.array([x.row[c] for c in cols], dtype=float), want):
            return "a late tick's row differs from the panel"
    if not same_frame(log, df.loc[sorted(kept)], cols) if kept else len(log):
        return "a kept row's values differ"
    return None


def check_assembler(cases, engine, *, jitter, late_p, deadline, expect_late) -> list:
    """Random arrivals: backtest(log) == live; log == panel minus the late rows."""
    failures = []
    for seed, s, df in cases:
        try:
            got, live, asm = quiet(assemble, s, df, seed, engine, jitter=jitter, late_p=late_p, deadline=deadline)
        except Exception as e:  # a planted bug may break the feed itself
            failures.append((seed, engine, f"raised {type(e).__name__}: {e}"))
            continue
        if not expect_late and asm.late:
            failures.append((seed, engine, f"{len(asm.late)} late ticks"))
        if len(live.log) and not same(got, backtest_matrix(s, live.log, engine)):
            failures.append((seed, engine, "backtest(log) != live"))
        problem = late_mismatch(df, live, asm, s)
        if problem:
            failures.append((seed, engine, problem))
        for t, reason, at, missing in asm.closes:
            if reason not in ("complete", "watermark", "deadline", "flush"):
                failures.append((seed, engine, f"unknown reason {reason}"))
    return failures


ON_TIME = dict(jitter=0.3, late_p=0.0, deadline="500ms", expect_late=False)
LATE = dict(jitter=0.6, late_p=0.08, deadline="800ms", expect_late=True)


# --- tests ----------------------------------------------------------------------------
class LiveEqualsBacktest(unittest.TestCase):
    def test_random_panel_programs(self):
        cases = signal_cases(range(N_SEEDS))
        self.assertTrue(any(len(c[2].index.get_level_values(1).unique()) > 3 for c in cases))
        for engine in ENGINES:
            with self.subTest(engine=engine):
                self.assertEqual(check_live(cases, engine), [])

    def test_random_panel_strategies(self):
        cases = strategy_cases(range(N_SEEDS))
        for engine in ENGINES:
            with self.subTest(engine=engine):
                self.assertEqual(check_live(cases, engine), [])

    def test_strategy_trades(self):
        """The trades of backtest(live.log) are the panel's trades; live's expected fills are the bars' fills."""
        for seed, s, df in strategy_cases(range(N_SEEDS))[:8]:
            for engine in ENGINES:
                _, _, live = quiet(feed, s, df, engine)
                a = quiet(s.backtest, df, engine=engine)
                b = quiet(s.backtest, live.log, engine=engine)
                pd.testing.assert_frame_equal(a.trades, b.trades)
                self.assertEqual(a.open_trades.keys(), b.open_trades.keys())
                self.assertTrue(same(a.equity.to_numpy(), b.equity.to_numpy()))

    def test_listings_and_delistings_happen(self):
        """The random panels list and delist instruments mid-stream."""
        listed = delisted = 0
        for _, s, df in signal_cases(range(N_SEEDS)) + strategy_cases(range(N_SEEDS)):
            if not len(df):
                continue
            g = panel.grid(panel.from_long(df, {}))
            T = g.presence.shape[0]
            first = np.argmax(g.presence, axis=0)
            last = T - 1 - np.argmax(g.presence[::-1], axis=0)
            listed += int((first > 0).sum())
            delisted += int((last < T - 1).sum())
        self.assertGreater(listed, 10)
        self.assertGreater(delisted, 10)

    def test_plain_signal_on_a_panel(self):
        """A signal without cs ops runs each instrument on its own rows (D2), live too."""
        @signal
        def f(a: Ratio, b: Ratio) -> Ratio:
            return rolling_mean(a, 3) - lag(b, 2)

        df = with_nan_rows(program_panel(3)[["a", "b"]], 3)
        for engine in ENGINES:
            by_row, _, live = quiet(feed, f, df, engine)
            self.assertTrue(same(by_row, backtest_matrix(f, df, engine)))
            for inst in live.instruments:
                own = df.xs(inst, level=1)
                self.assertTrue(same(by_row[0][df.index.get_level_values(1) == inst],
                                     np.asarray(f.backtest(own, engine=engine), dtype=float)))


class AssemblerRandomArrivals(unittest.TestCase):
    def test_on_time_ticks_log_the_panel(self):
        """Random arrival orders within each timestamp, no late ticks: the log is the panel."""
        cases = signal_cases(range(N_SEEDS))
        for engine in ENGINES:
            with self.subTest(engine=engine):
                self.assertEqual(check_assembler(cases, engine, **ON_TIME), [])

    def test_late_ticks_are_exactly_the_difference(self):
        cases = signal_cases(range(N_SEEDS))
        n_late = 0
        for engine in ENGINES:
            with self.subTest(engine=engine):
                self.assertEqual(check_assembler(cases, engine, **LATE), [])
        for seed, s, df in cases:
            _, _, asm = quiet(assemble, s, df, seed, "python", **{k: v for k, v in LATE.items() if k != "expect_late"})
            n_late += len(asm.late)
        self.assertGreater(n_late, 20)

    def test_every_rule_closes_timestamps(self):
        reasons = {}
        for seed, s, df in signal_cases(range(N_SEEDS)):
            for kw in (ON_TIME, LATE):
                _, _, asm = quiet(assemble, s, df, seed, "python",
                                  **{k: v for k, v in kw.items() if k != "expect_late"})
                for _, r, _, _ in asm.closes:
                    reasons[r] = reasons.get(r, 0) + 1
        for r in ("complete", "watermark", "deadline"):
            self.assertGreater(reasons.get(r, 0), 5, reasons)

    def test_strategies(self):
        cases = strategy_cases(range(N_SEEDS))
        for engine in ENGINES:
            for kw in (ON_TIME, LATE):
                with self.subTest(engine=engine, late=kw["expect_late"]):
                    self.assertEqual(check_assembler(cases, engine, **kw), [])


# --- hand cases -------------------------------------------------------------------------
@signal
def zs(a: Ratio) -> Ratio:
    return cs_zscore(a)


@signal
def ranked(a: Ratio) -> Ratio:
    return cs_rank(a) + lag(a, 1)


def T(i):
    return pd.Timestamp("2024-01-02 09:30") + pd.Timedelta(minutes=i)


class Rules(unittest.TestCase):
    def make(self, deadline=None, expect="universe", universe=("A", "B", "C"), **kw):
        clock = FakeClock()
        live = zs.live(universe=list(universe), engine=ENGINES[-1])
        return live, live.assembler(expect=expect, deadline=deadline, clock=clock, **kw), clock

    def test_complete(self):
        live, asm, _ = self.make()
        self.assertEqual(asm.push("A", T(0), a=1.0), [])
        self.assertEqual(asm.push("C", T(0), a=3.0), [])
        steps = asm.push("B", T(0), a=2.0)
        self.assertEqual([(s.t, s.reason, s.missing) for s in steps], [(T(0), "complete", [])])
        self.assertEqual(steps[0].values, {"A": -1.0, "B": 0.0, "C": 1.0})
        self.assertIsNone(asm.open)

    def test_watermark(self):
        live, asm, _ = self.make()
        asm.push("A", T(0), a=1.0)
        asm.push("B", T(0), a=2.0)
        steps = asm.push("B", T(1), a=5.0)
        self.assertEqual([(s.t, s.reason, s.missing) for s in steps], [(T(0), "watermark", ["C"])])
        self.assertEqual(list(steps[0].values), ["A", "B"])
        self.assertEqual(asm.open, (T(1), ["B"]))

    def test_deadline(self):
        live, asm, clock = self.make(deadline="2s")
        clock.now = 10.0
        asm.push("A", T(0), a=1.0)
        clock.now = 11.5
        asm.push("B", T(0), a=2.0)  # 1.5s after the first tick: on time
        self.assertEqual(asm.poll(11.999), [])
        steps = asm.poll(12.0)  # exactly the deadline after the first tick
        self.assertEqual([(s.reason, s.missing, s.at) for s in steps], [("deadline", ["C"], 12.0)])
        self.assertEqual(asm.poll(100.0), [])

    def test_push_checks_the_deadline_first(self):
        live, asm, clock = self.make(deadline="1s")
        asm.push("A", T(0), a=1.0)
        clock.now = 1.0
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            steps = asm.push("B", T(0), a=2.0)  # arrives as the deadline passes: late
        self.assertEqual([s.reason for s in steps], ["deadline"])
        self.assertEqual([(x.instrument, x.t) for x in asm.late], [("B", T(0))])
        self.assertTrue(any("W0903" in str(x.message) for x in w))

    def test_late_tick_dropped_reported_and_absent_for_its_own_state(self):
        late = []
        clock = FakeClock()
        live = ranked.live(universe=["A", "B"], engine=ENGINES[-1])
        asm = live.assembler(clock=clock, on_late=late.append)
        asm.push("A", T(0), a=1.0)
        asm.push("B", T(0), a=2.0)
        asm.push("A", T(1), a=3.0)
        with self.assertWarns(WeirWarning) as w:
            asm.push("B", T(0), a=9.0)  # T(0) closed: a duplicate in time is late, not an error
        self.assertIn("W0903", str(w.warning))
        steps = asm.push("B", T(2), a=4.0)  # watermark: T(1) closes without B
        self.assertEqual([(s.t, s.missing) for s in steps], [(T(1), ["B"])])
        self.assertEqual([(x.instrument, x.t) for x in steps[0].late], [("B", T(0))])
        with self.assertWarns(WeirWarning):
            asm.push("B", T(1), a=7.0)  # B's T(1) after T(1) closed: late
        steps = asm.push("A", T(2), a=5.0)  # complete
        self.assertEqual(steps[0].values["B"], 1.0 + 2.0)  # lag(a, 1) of B is its T(0) bar: T(1) never reached it
        self.assertEqual([(x.instrument, x.t) for x in asm.late], [("B", T(0)), ("B", T(1))])
        self.assertEqual(late, asm.late)
        self.assertEqual(steps[0].late[0].row, {"a": 7.0})
        self.assertEqual(list(live.log.index), [(T(0), "A"), (T(0), "B"), (T(1), "A"), (T(2), "A"), (T(2), "B")])

    def test_before_the_open_timestamp_is_late(self):
        """A tick for a timestamp the watermark passed, though no tick of it was ever buffered."""
        live, asm, _ = self.make()
        asm.push("A", T(0), a=1.0)
        asm.push("A", T(2), a=1.0)
        with self.assertWarns(WeirWarning):
            self.assertEqual(asm.push("B", T(1), a=1.0), [])
        self.assertEqual(len(asm.late), 1)

    def test_expect_a_set(self):
        live, asm, _ = self.make(expect={"A", "B"})
        asm.push("A", T(0), a=1.0)
        steps = asm.push("B", T(0), a=2.0)
        self.assertEqual([s.reason for s in steps], ["complete"])
        with self.assertRaises(KeyError):
            live.assembler(expect={"A", "Z"})

    def test_expect_universe_follows_add_and_remove(self):
        live, asm, _ = self.make()
        live.remove("C")
        asm.push("A", T(0), a=1.0)
        self.assertEqual([s.reason for s in asm.push("B", T(0), a=2.0)], ["complete"])
        live.add("D")
        asm.push("A", T(1), a=1.0)
        self.assertEqual(asm.push("B", T(1), a=2.0), [])  # waits for D
        steps = asm.push("D", T(1), a=0.0)
        self.assertEqual([s.reason for s in steps], ["complete"])
        self.assertEqual(live.instruments, ["A", "B", "D"])

    def test_extra_instruments_are_included_but_not_awaited(self):
        live, asm, _ = self.make(expect={"A"})
        asm.push("B", T(0), a=2.0)
        steps = asm.push("A", T(0), a=1.0)
        self.assertEqual(list(steps[0].values), ["A", "B"])

    def test_flush_and_errors(self):
        live, asm, _ = self.make()
        self.assertEqual(asm.flush(), [])
        asm.push("A", T(0), a=1.0)
        with self.assertRaises(ValueError):
            asm.push("A", T(0), a=1.0)  # twice in the open timestamp
        with self.assertRaises(KeyError):
            asm.push("Z", T(0), a=1.0)
        with self.assertRaises(KeyError):
            asm.push("B", T(0), b=1.0)  # no input `a`
        self.assertEqual(asm.open, (T(0), ["A"]))  # nothing changed
        self.assertEqual([s.reason for s in asm.flush()], ["flush"])
        with self.assertRaises(ValueError):
            live.assembler(expect="everyone")
        for bad in (-1.0, "nonsense", float("inf"), True):
            with self.assertRaises((ValueError, TypeError)):
                live.assembler(deadline=bad)

    def test_deadline_forms(self):
        import datetime as dt
        for d in ("2s", "2000ms", dt.timedelta(seconds=2), pd.Timedelta("2s")):
            self.assertEqual(Assembler(zs.live(universe=[]), deadline=d).deadline, 2.0)
        for d in (2, 2.0):  # seconds until 0.8 (design 0042, D14)
            with self.assertRaisesRegex(ValueError, 'write `"2s"`'):
                Assembler(zs.live(universe=[]), deadline=d)

    def test_default_clock_is_monotonic(self):
        import time
        asm = zs.live(universe=["A"]).assembler(deadline="60s")
        self.assertIs(asm.clock, time.monotonic)
        self.assertEqual([s.reason for s in asm.push("A", T(0), a=1.0)], ["complete"])


class Panels(unittest.TestCase):
    def test_update_returns_lane_order_and_lanes_follow_the_backtest(self):
        """Lanes go by first timestamp, then name, whatever the universe's or the rows' order."""
        for engine in ENGINES:
            live = zs.live(universe=["C", "A", "B"], engine=engine)
            out = live.update(T(0), {"C": {"a": 1.0}, "B": {"a": 2.0}})
            self.assertEqual(list(out), ["B", "C"])
            live.update(T(1), {"A": {"a": 0.0}, "C": {"a": 5.0}, "B": {"a": 1.0}})
            self.assertEqual(live.instruments, ["B", "C", "A"])

    def test_absent_instrument_keeps_its_state(self):
        @signal
        def prev(a: Ratio) -> Ratio:
            return lag(a, 1)

        for engine in ENGINES:
            live = prev.live(universe=["A", "B"], engine=engine)
            live.update(T(0), {"A": {"a": 1.0}, "B": {"a": 10.0}})
            live.update(T(1), {"A": {"a": 2.0}})
            self.assertEqual(live.update(T(2), {"A": {"a": 3.0}, "B": {"a": 30.0}}), {"A": 2.0, "B": 10.0})

    def test_present_row_of_nans_steps_the_lane(self):
        @signal
        def prev(a: Ratio) -> Ratio:
            return lag(a, 1)

        live = prev.live(universe=["A"])
        live.update(T(0), {"A": {"a": 1.0}})
        live.update(T(1), {"A": {"a": math.nan}})
        self.assertTrue(math.isnan(live.update(T(2), {"A": {"a": 3.0}})["A"]))
        self.assertEqual(len(live.log), 3)
        self.assertTrue(same(prev.backtest(live.log).to_numpy(), np.array([math.nan, 1.0, math.nan])))

    def test_errors_change_nothing(self):
        for engine in ENGINES:
            live = zs.live(universe=["A", "B"], engine=engine)
            live.update(T(1), {"A": {"a": 1.0}})
            with self.assertRaises(ValueError):
                live.update(T(1), {"B": {"a": 1.0}})  # not after the last timestamp
            with self.assertRaises(ValueError):
                live.update(T(0), {"B": {"a": 1.0}})
            with self.assertRaises(KeyError):
                live.update(T(2), {"Z": {"a": 1.0}})  # not in the universe
            with self.assertRaises(KeyError):
                live.update(T(2), {"B": {"b": 1.0}})
            with self.assertRaises(TypeError):
                live.update(T(2), {"B": {"a": "x"}})
            with self.assertRaises(TypeError):
                live.update(T(2), [("B", {"a": 1.0})])
            self.assertEqual(live.instruments, ["A"])
            self.assertEqual(len(live.log), 1)
            self.assertEqual(live.update(T(2), {"B": {"a": 1.0}, "A": {"a": 3.0}}), {"A": 0.7071067811865475,
                                                                                    "B": -0.7071067811865475})

    def test_universe(self):
        live = zs.live(universe=["A"])
        with self.assertRaises(ValueError):
            live.add("A")
        with self.assertRaises(KeyError):
            live.remove("B")
        with self.assertRaises(ValueError):
            zs.live(universe=["A", "A"])
        with self.assertRaises(TypeError):
            zs.live(universe="AAPL")
        live.add("B")
        live.remove("A")
        self.assertEqual(live.universe, ["B"])
        with self.assertRaises(KeyError) as e:
            live.update(T(0), {"A": {"a": 1.0}})
        self.assertIn("removed", str(e.exception))
        live.add("A")  # a relisting: same lane, its state kept
        live.update(T(0), {"A": {"a": 1.0}})

    def test_removed_lanes_are_kept_as_documented(self):
        """LUC-115: lanes are never freed (documented on `LivePanel`, in the
        getting-started guide and in docs/rust.md). A removed instrument keeps
        its lane and its state, and coming back carries on from that state
        exactly as `backtest(live.log)` does."""
        for engine in ENGINES:
            with self.subTest(engine=engine):
                live = ranked.live(universe=["A", "B", "C"], engine=engine)
                live.update(T(0), {"A": {"a": 1.0}, "B": {"a": 2.0}, "C": {"a": 3.0}})
                live.remove("B")
                for i in range(1, 4):
                    live.update(T(i), {"A": {"a": 1.0 + i}, "C": {"a": 5.0 - i}})
                self.assertEqual(live.instruments, ["A", "B", "C"])
                self.assertEqual(live._stream.lanes, 3)
                live.add("B")
                got = live.update(T(4), {"A": {"a": 0.5}, "B": {"a": 9.0}, "C": {"a": 4.0}})
                want = ranked.backtest(live.log, engine=engine).xs(T(4), level=0)
                self.assertEqual(got["B"], want.loc["B"])
                self.assertFalse(math.isnan(got["B"]))   # lag(a, 1) is B's last value before it left, not fresh state
                self.assertIn("never freed", type(live).__doc__)

    def test_empty_cross_section(self):
        live = zs.live(universe=["A"])
        self.assertEqual(live.update(T(0), {}), {})
        self.assertEqual(len(live.log), 0)
        live.update(T(1), {"A": {"a": 1.0}})
        self.assertEqual(len(live.log), 1)

    def test_several_outputs_and_categories(self):
        @signal
        def f(a: Ratio, s: Category, ok: Bool) -> {"r": Ratio, "m": Ratio}:
            return {"r": cs_rank(a, by=s, among=ok), "m": where(ok, a, -a)}

        for engine in ENGINES:
            live = f.live(universe=["A", "B", "C"], engine=engine)
            out = live.update(T(0), {"A": {"a": 1.0, "s": 1, "ok": True}, "B": {"a": 2.0, "s": 1, "ok": True},
                                     "C": {"a": 0.0, "s": 2, "ok": False}})
            self.assertEqual(out["B"], {"r": 2.0, "m": 2.0})
            self.assertTrue(math.isnan(out["C"]["r"]))
            with self.assertRaises(TypeError) as e:
                live.update(T(1), {"A": {"a": 1.0, "s": "tech", "ok": True}})
            self.assertIn("codes", str(e.exception))
            with self.assertRaises(ValueError):
                live.update(T(1), {"A": {"a": 1.0, "s": 1.5, "ok": True}})
            res = f.backtest(live.log, engine=engine)
            self.assertEqual(list(res["r"].iloc[:2]), [1.0, 2.0])

    def test_time_inputs_and_calendar_fields(self):
        @signal
        def f(t: Time, x: Price) -> {"m": Price, "h": Ratio}:
            return {"m": rolling_mean(x, "3min") + cs_demean(x) * 0.0, "h": hour(t, "America/New_York") + 0.0 * x / x}

        rng = np.random.default_rng(1)
        for engine in ENGINES:
            live = f.live(universe=["A", "B"], engine=engine)
            got = []
            for i in range(20):
                rows = {inst: {"x": float(rng.integers(1, 100))} for inst in ("A", "B") if rng.random() < 0.8}
                for inst in rows:
                    if inst == "B" and i % 3 == 0:
                        rows[inst]["t"] = T(i) - pd.Timedelta(seconds=30)  # its own timestamp input
                got += [list(v.values()) for v in live.update(T(i), rows).values()]
            log = live.log
            self.assertIn("t", log.columns)
            self.assertTrue(same(np.array(got).T, f.backtest(log, engine=engine).to_numpy().T))
            with self.assertRaises(ValueError):  # B's own timestamp goes back
                live.update(T(30), {"B": {"x": 1.0, "t": T(0)}})

    def test_time_inputs_default_to_t(self):
        @signal
        def f(t: Time, x: Price) -> Price:
            return rolling_mean(x, "2min")

        live = f.live(universe=["A"])
        for i in range(5):
            live.update(T(i), {"A": {"x": float(i)}})
        self.assertNotIn("t", live.log.columns)
        self.assertEqual(list(f.backtest(live.log)), [0.0, 0.5, 1.5, 2.5, 3.5])

    def test_integer_microsecond_timestamps(self):
        live = ranked.live(universe=["A", "B"])
        for i in range(4):
            live.update(1_700_000_000_000_000 + i, {"A": {"a": float(i)}, "B": {"a": -float(i)}})
        self.assertTrue(same(ranked.backtest(live.log).to_numpy(),
                             np.array([math.nan, math.nan, 2.0, 1.0, 3.0, 0.0, 4.0, -1.0])))

    def test_ticked_prices(self):
        @signal
        def f(close: Price(tick=0.01)) -> Price:
            return cs_demean(close) * 0.0 + lag(close, 1)

        for engine in ENGINES:
            live = f.live(universe=["A", "B"], engine=engine)
            live.update(T(0), {"A": {"close": 1.01}, "B": {"close": 2.5}})
            out = live.update(T(1), {"A": {"close": 1.02}, "B": {"close": 2.51}})
            self.assertEqual(out, {"A": 1.01, "B": 2.5})
            with self.assertRaises(ValueError):
                live.update(T(2), {"A": {"close": 1.015}})
            self.assertTrue(same(f.backtest(live.log, engine=engine).to_numpy(),
                                 np.array([math.nan, math.nan, 1.01, 2.5])))

    def test_restart_by_replay(self):
        """A live panel rebuilt from another's log continues bit for bit."""
        for seed, s, df in (signal_cases(range(4)) + strategy_cases(range(4))):
            if not len(df):
                continue
            sections, _, _ = panel_rows(s, df)
            half = len(sections) // 2
            if not half:
                continue  # an empty log: a backtest needs rows
            for engine in ENGINES:
                a = s.live(universe=first_universe(sections), engine=engine)
                for t, rows in sections[:half]:
                    for inst in rows:
                        if inst not in a.universe:
                            a.add(inst)
                    quiet(a.update, t, rows)
                b = s.live(universe=[], engine=engine)
                warm = quiet(b.warmup, a.log)
                if is_strategy(s):
                    self.assertTrue(same(warm.bars.to_numpy(), quiet(s.backtest, a.log, engine=engine).bars.to_numpy()))
                else:
                    self.assertTrue(same(np.asarray(warm, dtype=float),
                                         np.asarray(quiet(s.backtest, a.log, engine=engine), dtype=float)))
                self.assertEqual(b.universe, a.universe)
                for t, rows in sections[half:]:
                    for live in (a, b):
                        for inst in rows:
                            if inst not in live.universe:
                                live.add(inst)
                    va, vb = vectors(s, quiet(a.update, t, rows)), vectors(s, quiet(b.update, t, rows))
                    self.assertEqual(list(va), list(vb))
                    self.assertTrue(same(np.array(list(va.values())), np.array(list(vb.values()))))

    def test_warmup_equals_backtest(self):
        seed, s, df = signal_cases([5])[0]
        live = s.live(universe=[])
        self.assertTrue(same(quiet(live.warmup, df).to_numpy(), quiet(s.backtest, df).to_numpy()))
        with self.assertRaises(TypeError):
            s.live(universe=[]).warmup({"a": [1.0]})

    def test_single_instrument_live_unchanged(self):
        self.assertIsInstance(zs.live(), weir.LiveSignal)
        with self.assertRaises(TypeError) as e:
            zs.live().warmup(program_panel(1))
        self.assertIn("universe", str(e.exception))


class Strategies(unittest.TestCase):
    @staticmethod
    def make(sleeves=3):
        @strategy(sleeves=sleeves, capital=30_000.0)
        def s(open: Price, high: Price, low: Price, close: Price):
            return Orders(entry=where(close > lag(close, 1), 1, 0))

        return s

    def test_step(self):
        s = self.make()
        for engine in ENGINES:
            live = s.live(universe=["A", "B"], engine=engine)
            bar = lambda c: {"open": c, "high": c + 1, "low": c - 1, "close": c}  # noqa: E731
            st = live.update(T(0), {"A": bar(10.0), "B": bar(20.0)})
            self.assertEqual(st.equity, 30_000.0)
            st = live.update(T(1), {"A": bar(11.0), "B": bar(19.0)})
            oid = lambda day, why: order_id(fingerprint(s), T(day).value // 1000, "A", why)  # noqa: E731
            self.assertEqual(st.intents["A"], [{"type": "market", "side": 1, "reason": "entry", "id": oid(1, "entry")}])
            self.assertEqual(st.intents["B"], [])
            st = live.update(T(2), {"A": {**bar(12.0), "_delist": True}, "B": bar(19.5)})
            self.assertEqual([f["kind"] for f in st["A"].expected_fills], ["entry", "close"])
            self.assertEqual(st.on_close["A"], [{"type": "market_on_close", "reason": "close", "id": oid(2, "close")}])
            self.assertEqual(live.universe, ["B"])  # A delisted
            res = s.backtest(live.log, engine=engine)
            self.assertEqual(list(res.trades["instrument"]), ["A"])
            self.assertEqual(res.equity.iloc[-1], st.equity)
            self.assertIn("_delist", live.log.columns)

    def test_sleeves(self):
        s = self.make(sleeves=2)
        with self.assertRaises(ValueError):
            s.live(universe=["A", "B", "C"])
        live = s.live(universe=["A", "B"])
        live.remove("B")
        with self.assertRaises(ValueError):
            live.add("C")  # B keeps its sleeve
        self.assertEqual(live.universe, ["A"])

        @strategy
        def plain(open: Price, high: Price, low: Price, close: Price):
            return Orders(entry=1)

        with self.assertRaises(ValueError) as e:
            plain.live(universe=["A"])
        self.assertIn("sleeves", str(e.exception))


class Diagnostics(unittest.TestCase):
    def test_w0903_is_explained(self):
        self.assertIn("late", weir.explain_error("W0903"))


# --- planted bugs -------------------------------------------------------------------------
def _include_late(self, inst, t, row, now):
    """Planted: a late tick is reported, but included in the open cross-section."""
    _include_late.__wrapped__(self, inst, t, row, now)
    if self._open is not None and inst not in self._open.rows:
        self._open.rows[inst] = row


def _early_deadline(self, now):
    """Planted: the deadline closes the open timestamp at a quarter of the time asked."""
    return self.deadline is not None and now - self._open.opened >= self.deadline / 4


def _record_without_presence(self, t, present, parsed):
    """Planted: the log keeps only rows with a value, like a wide frame (presence lost)."""
    keep = [i for i in present if any(not (isinstance(v, float) and math.isnan(v)) for v, _ in parsed[i][1])]
    _record_without_presence.__wrapped__(self, t, keep, parsed)


def _stale_lane(self):
    """Planted: a new lane starts as a copy of lane 0 (non-fresh state)."""
    import copy
    if self._lanes:
        return copy.deepcopy(self._lanes[0])
    return _stale_lane.__wrapped__(self)


class PlantedBugs(unittest.TestCase):
    """Each bug is planted, must be caught, and is reverted when the patch ends."""

    def test_late_tick_included(self):
        """§5's planted bug: the late tick is reported, but still sent."""
        cases = signal_cases(range(N_SEEDS))
        _include_late.__wrapped__ = Assembler._drop
        with mock.patch.object(Assembler, "_drop", _include_late):
            failures = check_assembler(cases, "python", **LATE)
        self.assertTrue(any("raised" not in f[2] for f in failures), failures)
        self.assertEqual(check_assembler(cases, "python", **LATE), [])

    def test_deadline_closes_early(self):
        cases = signal_cases(range(N_SEEDS))
        with mock.patch.object(Assembler, "_due", _early_deadline):
            self.assertNotEqual(check_assembler(cases, "python", **ON_TIME), [])
            with self.assertRaises(AssertionError):
                Rules("test_deadline").test_deadline()
        self.assertEqual(check_assembler(cases, "python", **ON_TIME), [])
        Rules("test_deadline").test_deadline()

    def test_log_missing_presence(self):
        cases = signal_cases(range(N_SEEDS))
        _record_without_presence.__wrapped__ = LivePanel._record
        with mock.patch.object(LivePanel, "_record", _record_without_presence):
            failures = check_live(cases, "python")
            self.assertTrue(any(f[2] == "backtest(log) != live" for f in failures), failures)
        self.assertEqual(check_live(cases, "python"), [])

    def test_lane_added_with_non_fresh_state(self):
        cases = signal_cases(range(N_SEEDS)) + strategy_cases(range(N_SEEDS))
        _stale_lane.__wrapped__ = engine_py.PyPanelStream._fresh_lane
        with mock.patch.object(engine_py.PyPanelStream, "_fresh_lane", _stale_lane):
            failures = check_live(cases, "python")
            self.assertTrue(any(f[2] == "live != backtest" for f in failures), failures)
        self.assertEqual(check_live(cases, "python"), [])

    def test_lanes_in_arrival_order(self):
        """Not one of §5's: new lanes numbered in the rows' order instead of by name."""
        cases = [(seed, SIGNALS[(False, seed % 2 == 1)], cs_panel(seed)) for seed in range(N_SEEDS)]
        self.assertEqual(check_live(cases, "python"), [])
        with mock.patch.object(live_mod, "_name_order", lambda names: list(names)[::-1]):
            self.assertNotEqual(check_live(cases, "python"), [])
        self.assertEqual(check_live(cases, "python"), [])


if __name__ == "__main__":
    unittest.main()
