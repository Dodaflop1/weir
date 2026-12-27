"""Event inputs live (design 0023, phase 2: the Python reference engine).

`live.event(name, [instrument,] known_at=..., **fields)` queues an event
between updates; `update(t)` takes every queued event whose effective time `e`
its row's end reaches, in (`e`, sequence) order. An event pushed after a row
whose end it had already reached is late (W0917): applied at the next row, at
that row's end, which is its time everywhere from then on. The event log
records every event as applied, so `backtest(live.log, **live.event_log)`
reproduces live bit for bit.

Checked on the random programs and random event tables of `test_events.py`
(ties, bursts, events exactly on bar ends and starts, before the first row and
after the last, NaN fields, revisions), pushed live as they would arrive, with
random late pushes:

* live equals the replay of its logs, bit for bit, with late events and across
  restarts from a snapshot taken at any row (queued, late and `at_open` events
  pending in it), on single instruments and on panels with per-instrument and
  global inputs;
* with every event on time, live equals the backtest of the original table
  (batch == live), and so does `warmup`;
* a restored live object continues exactly as the one that saved its state.

Plus the hand cases of §6 phase 2 can hold (the reviewer's case, a late event
read by `age` and `at_open`, listings, sessions, the live contract W0919),
rejected pushes changing nothing, strategies and portfolios, and the planted
bugs of §6 about late events and snapshots."""

import contextlib
import math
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
from weir import (Bool, Category, Orders, Price, Ratio, Time, Weights, WeirWarning, cs_sum, engine_py,  # noqa: E402
                  adjusted, as_float, ema, hours, lag, load_state, portfolio, scan, signal, strategy, where)
from weir import events as wev  # noqa: E402
from weir.events import Events  # noqa: E402
from weir.snapshot import WrongProgramError  # noqa: E402
from test_events import (D, H, MIN, T0, panel_program, python_engine, program_bar, random_events, random_panel,  # noqa: E402
                         random_program, random_rows, same)

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
N_RANDOM = int(os.environ.get("WEIR_EVENTS_LIVE_N", "60"))
NAN = float("nan")
LATER = 1e10  # a clock reading after every row's end: seconds since the epoch, in 2286


@contextlib.contextmanager
def quiet():
    """Silence the warnings these tests cause on purpose (W0917 and the W09xx of random data)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        yield


def rows_of(out, names) -> list:
    return [float(out[n]) for n in names] if isinstance(out, dict) else [float(out)]


# --- a live run, driven as events would arrive ------------------------------------------------------------------
def push_kwargs(decl, ev, i) -> dict:
    """Event ``i`` of the table ``ev`` as `live.event` takes it."""
    kw = {"known_at": int(ev["known_at"].iloc[i])}
    for f, _ in decl.fields:
        kw[f] = ev[f].iloc[i]
    if decl.period:
        kw["period"] = int(ev["period"].iloc[i])
    if decl.revision:
        kw["revision"] = int(ev["revision"].iloc[i])
    return kw


class Clock:
    """A live clock the test sets, in µs; it reads as an aware datetime (exact, unlike float seconds)."""

    def __init__(self):
        self.us = T0

    def __call__(self):
        return pd.Timestamp(int(self.us), unit="us", tz="UTC")


class Pushes:
    """When each event is pushed: before update ``slot[i]`` (``arrivals``), at the clock the previous row ended,
    or, for an event marked ``after_open`` and known by the row's start, just after the row opened (late for
    `at_open`, W0917)."""

    def __init__(self, rng, e, starts, ends, late_p, open_p):
        self.slot = arrivals(rng, e, ends, late_p)
        self.after_open = rng.random(len(e)) < open_p
        self.e, self.starts, self.ends = e, starts, ends

    def clock_at(self, i, r, prev) -> float:
        """The clock for pushing event ``i`` before row ``r``, after a push at ``prev`` in the same slot."""
        T = len(self.starts)
        base = self.starts[0] if r == 0 else self.ends[r - 1]
        if r < T and self.after_open[i] and self.e[i] <= self.starts[r]:
            base = self.starts[r] + 1e6
        return max(base, prev)


def arrivals(rng, e, ends, late_p) -> np.ndarray:
    """For each event (sorted by `e`), the update it is pushed before: the first row whose end reaches it, or, with
    probability ``late_p``, one or two rows later (then it is late, as is anything pushed after it in order). A
    value of ``len(ends)`` pushes it after the last row."""
    slot = np.searchsorted(ends, e, side="left")
    late = rng.random(len(e)) < late_p
    slot[late] += rng.integers(1, 3, int(late.sum()))
    return np.maximum.accumulate(np.minimum(slot, len(ends))) if len(slot) else slot


def drive(sig, t, x, ev, rng, late_p=0.0, split=None, open_p=0.0, from_log=None):
    """Run ``sig`` live over rows ``t`` / ``x``, pushing the events of ``ev`` as they arrive (``Pushes``),
    restarting from a snapshot before row ``split`` if given, or by replaying the logs on the engine ``from_log``.
    Returns (outputs (k, T), [(log, event log)] of each live object, the last live object)."""
    decl = sig.ir.events[0].decl
    tb = wev.prepare(decl, ev, single=True)
    order = tb.rows
    t = np.asarray(t, dtype=np.float64)
    pushes = Pushes(rng, tb.e, t, t + decl.bar, late_p, open_p)
    slot = pushes.slot
    names = sig.output_names
    clock = Clock()
    live = sig.live(clock=clock)
    logs, outs, i = [], [], 0
    for r in range(len(t) + 1):
        if r == split and from_log:
            old, live = live, sig.live(engine=from_log, clock=clock)
            live.warmup(old.log, **old.event_log)
        elif r == split:
            snap = live.state_bytes()
            logs.append((live.log, live.event_log["ev"]))
            live = load_state(sig, snap, clock=clock)
        prev = -math.inf
        while i < len(order) and slot[i] <= r:
            clock.us = prev = pushes.clock_at(i, r, prev)
            live.event("ev", **push_kwargs(decl, ev, int(order[i])))
            i += 1
        if r < len(t):
            clock.us = t[r] + decl.bar
            outs.append(rows_of(live.update(t=t[r], x=x[r]), names))
    logs.append((live.log, live.event_log["ev"]))
    applied = sum(len(el) for _, el in logs)
    assert applied == int(np.sum(slot < len(t))), "an event pushed before the last row was never applied"
    return np.array(outs, dtype=np.float64).T.reshape(len(names), len(t)), logs, live


def replay(sig, logs) -> np.ndarray:
    log = pd.concat([lg for lg, _ in logs], ignore_index=True)
    events = pd.concat([el for _, el in logs], ignore_index=True)
    out = sig.backtest(log, ev=events)
    return out.to_numpy(dtype=np.float64).T


def backtest(sig, t, x, ev) -> np.ndarray:
    return sig.backtest(t=t, x=x, ev=ev).to_numpy(dtype=np.float64).T


def with_revisions(sig):
    """``sig`` (a random program with periods) with ``revision=True``: its table numbers each period's prints."""
    d = sig.ir.events[0].decl

    def prog(t: Time, x: Ratio, ev: Events(a=Ratio, b=Ratio, bar=f"{int(d.bar)}us", delay=f"{int(d.delay)}us",
                                           period=True, vintage="pit", revision=True)):
        return sig.fn(t, x, ev)
    return weir.compiler.Signal(prog, f"{sig.name}_revisions")


def number_prints(ev):
    """A ``revision`` column: each period's prints numbered 0, 1, ... in the order published."""
    order = np.lexsort((np.arange(len(ev)), ev["known_at"].to_numpy()))
    rev = np.zeros(len(ev), dtype=np.int64)
    seen: dict = {}
    for i in order:
        p = ev["period"].iloc[i]
        rev[i] = seen.get(p, 0)
        seen[p] = rev[i] + 1
    return ev.assign(revision=rev)


def live_case(seed):
    """A random program and table; every other program with periods also numbers its revisions."""
    sig = random_program(seed)
    bar = program_bar(sig)
    rng = np.random.default_rng(seed + 2000)
    t, x = random_rows(rng, bar, int(rng.integers(2, 90)))
    period = sig.ir.events[0].decl.period
    ev = random_events(rng, t, bar, period=period)
    if period and seed % 2:
        sig, ev = with_revisions(sig), number_prints(ev)
    return sig, t, x, ev, rng


class Replay(unittest.TestCase):
    def test_on_time_live_equals_the_backtest(self):
        """batch == live: every event pushed before the first row whose end reaches it."""
        for seed in range(N_RANDOM):
            sig, t, x, ev, rng = live_case(seed)
            with quiet():
                got, logs, live = drive(sig, t, x, ev, rng)
                want = backtest(sig, t, x, ev)
            with self.subTest(seed=seed):
                self.assertEqual(live.late_events, [])
                self.assertTrue(same(got, want))

    def test_live_with_late_events_equals_the_replay_of_its_logs(self):
        n_late = 0
        for seed in range(N_RANDOM):
            sig, t, x, ev, rng = live_case(seed)
            with quiet():
                got, logs, live = drive(sig, t, x, ev, rng, late_p=0.3, open_p=0.15)
                want = replay(sig, logs)
            n_late += len(live.late_events)
            with self.subTest(seed=seed):
                self.assertTrue(same(got, want))
                applied = [le for le in live.late_events if not math.isnan(le.e)]
                self.assertTrue(all(le.e > le.known_at for le in applied))
        self.assertGreater(n_late, N_RANDOM)

    def test_restarts_from_a_snapshot_continue_exactly(self):
        """A snapshot at any row, with on-time, late and `at_open` events pending: the restored object continues as
        the one that saved it, and the two objects' logs replay both."""
        for seed in range(N_RANDOM):
            sig, t, x, ev, rng = live_case(seed)
            split = int(np.random.default_rng(seed).integers(0, len(t) + 1))
            with quiet():
                whole, _, _ = drive(sig, t, x, ev, np.random.default_rng(seed), late_p=0.3, open_p=0.15)
                got, logs, _ = drive(sig, t, x, ev, np.random.default_rng(seed), late_p=0.3, split=split, open_p=0.15)
                want = replay(sig, logs)
            with self.subTest(seed=seed, split=split):
                self.assertTrue(same(got, whole))
                self.assertTrue(same(got, want))

    def test_restarts_from_the_logs_continue_exactly(self):
        """An object made from the logs before any row takes every push the first one takes, and gives the same."""
        for seed in range(N_RANDOM):
            sig, t, x, ev, rng = live_case(seed)
            split = int(np.random.default_rng(seed).integers(1, len(t) + 1))
            with quiet():
                whole, _, a = drive(sig, t, x, ev, np.random.default_rng(seed), late_p=0.5, open_p=0.15)
                for engine in ENGINES:
                    with self.subTest(seed=seed, split=split, engine=engine):
                        got, _, b = drive(sig, t, x, ev, np.random.default_rng(seed), late_p=0.5, split=split,
                                          open_p=0.15, from_log=engine)
                        self.assertTrue(same(got, whole))
                        pd.testing.assert_frame_equal(a.event_log["ev"].drop(columns="seq"),
                                                      b.event_log["ev"].drop(columns="seq"))

    def test_warmup_equals_the_backtest_and_replays_a_log(self):
        for seed in range(N_RANDOM):
            sig, t, x, ev, rng = live_case(seed)
            with quiet():
                want = backtest(sig, t, x, ev)
                live = sig.live()
                got = live.warmup(t=t, x=x, ev=ev).to_numpy(dtype=np.float64).T
                again = sig.live().warmup(live.log, ev=live.event_log["ev"]).to_numpy(dtype=np.float64).T
            with self.subTest(seed=seed):
                self.assertTrue(same(got, want))
                self.assertTrue(same(again, want))

    def test_the_cases_cover_late_events_with_on_time_ones_on_the_same_row(self):
        """The reviewer's shape: a late event and an on-time one with an earlier time taken on one row."""
        mixed = 0
        for seed in range(N_RANDOM):
            sig, t, x, ev, rng = live_case(seed)
            with quiet():
                _, logs, live = drive(sig, t, x, ev, rng, late_p=0.3)
            el = logs[-1][1]
            late = {le.seq for le in live.late_events}
            k = el["known_at"].to_numpy()
            for i in range(1, len(el)):
                if el["seq"].iloc[i] in late and el["seq"].iloc[i - 1] not in late and \
                        el["seq"].iloc[i - 1] > el["seq"].iloc[i] and k[i - 1] < k[i]:
                    mixed += 1
        self.assertGreater(mixed, 0)

    def test_the_cases_cover_after_open_pushes_and_reordered_prints(self):
        """Events late for `at_open` only, and a period's prints applied out of their order (late ones)."""
        opened = reordered = 0
        for seed in range(N_RANDOM):
            sig, t, x, ev, rng = live_case(seed)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                _, logs, _ = drive(sig, t, x, ev, rng, late_p=0.3, open_p=0.15)
            opened += sum("after its row opened" in str(m.message) for m in w)
            if sig.ir.events[0].decl.revision:
                el = logs[-1][1]
                reordered += sum(bool((np.diff(g["revision"].to_numpy()) < 0).any()) for _, g in el.groupby("period"))
        self.assertGreater(opened, 0)
        self.assertGreater(reordered, 0)


class RestartFromTheLogs(unittest.TestCase):
    """The log of a late event has the time it was used at; the last push was at the time pushed. A replay must refuse
    what the first object refuses, and nothing more."""

    def test_an_event_known_before_a_late_ones_row_ended(self):
        for scope in (None, "instrument", "global"):
            @signal
            def s(t: Time, ev: Events(v=Ratio, bar="1h", delay="5min", **({"scope": scope} if scope else {}))) -> Ratio:
                return ev.v
            for engine in ENGINES:
                with self.subTest(scope=scope, engine=engine), quiet():
                    kw = {"clock": lambda: LATER, "engine": engine, **({"universe": ["A"]} if scope else {})}
                    inst = ("A",) if scope == "instrument" else ()
                    row = (lambda lv, h: lv.update(T0 + h * H, {"A": {}})["A"]) if scope else \
                        (lambda lv, h: lv.update(t=T0 + h * H))
                    first = s.live(**kw)
                    row(first, 0), row(first, 1)
                    first.event("ev", *inst, known_at=int(T0 + 1.5 * H), v=1.0)    # late: used at the next row's end
                    row(first, 2)
                    again = s.live(**kw)
                    again.warmup(first.log, **first.event_log)
                    again = load_state(s, again.state_bytes(), clock=lambda: LATER,
                                       **({"universe": ["A"], "instruments": again.instruments} if scope else {}))
                    for lv in (first, again):
                        with self.assertRaisesRegex(ValueError, "went back"):
                            lv.event("ev", *inst, known_at=int(T0 + 1.4 * H), v=9.0)
                        lv.event("ev", *inst, known_at=int(T0 + 2.5 * H), v=2.0)
                        self.assertEqual(row(lv, 3), 2.0)

    def test_an_action_after_one_no_row_has_taken(self):
        """The log keeps an action pushed late that no row has taken, with a time after the last row. Another late one
        goes before it in the queue, and the state saved then loads, on either engine."""
        @signal
        def s(t: Time, open: Price, high: Price, low: Price, close: Price) -> Ratio:
            return adjusted(close) / ema(adjusted(close), 3)
        day = pd.date_range("2024-06-03", periods=6, freq="1D", tz="UTC")
        bar = {n: 100.0 for n in ("open", "high", "low", "close")}
        for engine in ENGINES:
            with self.subTest(engine=engine), quiet():
                first = s.live(engine=engine, clock=lambda: LATER)
                for d in day[:3]:
                    first.update(t=d, **bar)
                push = {"known_at": day[1], "effective": day[2], "split": 2.0}
                first.event("actions", **push)
                again = s.live(engine=engine, clock=lambda: LATER)
                again.warmup(first.log, **first.event_log)
                for known, effective, q in ((day[1], day[2], 3.0), (day[2], day[4], 5.0)):
                    for lv in (first, again):
                        lv.event("actions", known_at=known, effective=effective, split=q)
                    for other in ENGINES:
                        again = load_state(s, again.state_bytes(), engine=other, clock=lambda: LATER)
                for d in day[3:]:
                    self.assertEqual(first.update(t=d, **bar), again.update(t=d, **bar))


# --- panels -----------------------------------------------------------------------------------------------------
def drive_panel(sig, df, names, ev, rng, late_p=0.0, split=None, open_p=0.0, from_log=None):
    """A live panel over the long frame ``df``, pushing the events of ``ev`` (per instrument or global) as they
    arrive (``Pushes``), restarting from a snapshot before cross-section ``split`` if given (events of
    instruments that haven't reported included). Returns ({(t_us, instrument): outputs}, [(log, event log)])."""
    decl = sig.ir.events[0].decl
    tb = wev.prepare(decl, ev, single=False)
    t_all = df.index.get_level_values(0)
    grid = np.unique(t_all.to_numpy().astype("datetime64[us]").astype(np.int64).astype(np.float64))
    pushes = Pushes(rng, tb.e, grid, grid + decl.bar, late_p, open_p)
    slot = pushes.slot
    clock = Clock()
    live = sig.live(universe=names, clock=clock)
    got, logs, i = {}, [], 0
    by_t = {g: df.xs(pd.Timestamp(int(g), unit="us"), level=0) for g in grid}
    for r in range(len(grid) + 1):
        if r == split and from_log:
            old, live = live, sig.live(universe=names, engine=from_log, clock=clock)
            live.warmup(old.log, **old.event_log)
        elif r == split:
            snap = live.state_bytes()
            logs.append((live.log, live.event_log["ev"]))
            live = load_state(sig, snap, universe=names, instruments=live.instruments, listing=live.listing,
                              clock=clock)
        prev = -math.inf
        while i < len(tb) and slot[i] <= r:
            j = int(tb.rows[i])
            inst = () if decl.scope == "global" else (ev["instrument"].iloc[j],)
            clock.us = prev = pushes.clock_at(i, r, prev)
            live.event("ev", *inst, **push_kwargs(decl, ev, j))
            i += 1
        if r < len(grid):
            clock.us = grid[r] + decl.bar
            cs = by_t[grid[r]]
            out = live.update(pd.Timestamp(int(grid[r]), unit="us"), {n: {"x": cs.loc[n, "x"]} for n in cs.index})
            for n, v in out.items():
                got[(grid[r], n)] = rows_of(v, sig.output_names)
    logs.append((live.log, live.event_log["ev"]))
    return got, logs, live


def keyed(res) -> dict:
    t = res.index.get_level_values(0)
    us = t.to_numpy().astype("datetime64[us]").astype(np.int64).astype(np.float64) if hasattr(t, "tz") else \
        t.to_numpy(dtype=np.float64)
    vals = res.to_numpy(dtype=np.float64)
    return {(u, n): list(v) for u, n, v in zip(us, res.index.get_level_values(1), vals)}


def same_keyed(a, b) -> bool:
    return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)


class Panels(unittest.TestCase):
    def check(self, scope, late_p, split_too=False):
        for seed in range(max(6, N_RANDOM // 2)):
            sig = panel_program(seed, scope)
            bar = program_bar(sig)
            df, names = random_panel(seed + 7, bar)
            rng = np.random.default_rng(seed)
            grid = np.unique(df.index.get_level_values(0).to_numpy().astype("datetime64[us]").astype(np.int64)
                             .astype(float))
            ev = random_events(rng, grid, bar, period=sig.ir.events[0].decl.period)
            if scope == "instrument":
                ev["instrument"] = rng.choice(names, len(ev)) if len(ev) else []
            split = int(rng.integers(0, len(grid) + 1)) if split_too else None
            with quiet():
                got, logs, live = drive_panel(sig, df, names, ev, np.random.default_rng(seed), late_p, split,
                                              open_p=late_p / 2)
                log = pd.concat([lg for lg, _ in logs])
                events = pd.concat([el for _, el in logs], ignore_index=True)
                want = keyed(sig.backtest(log, ev=events))
                if late_p == 0.0:
                    batch = keyed(sig.backtest(df, ev=ev))
                    warm = keyed(sig.live(universe=names).warmup(df, ev=ev))
            with self.subTest(seed=seed, scope=scope):
                self.assertTrue(same_keyed(got, want))
                if late_p == 0.0:
                    self.assertTrue(same_keyed(got, batch))
                    self.assertTrue(same_keyed(warm, batch))

    def test_per_instrument_events_on_time_equal_the_backtest(self):
        self.check("instrument", 0.0)

    def test_global_events_on_time_equal_the_backtest(self):
        self.check("global", 0.0)

    def test_per_instrument_late_events_and_restarts_replay(self):
        self.check("instrument", 0.3, split_too=True)

    def test_global_late_events_and_restarts_replay(self):
        self.check("global", 0.3, split_too=True)

    def test_global_late_events_and_restarts_from_the_logs(self):
        """As ``Replay.test_restarts_from_the_logs_continue_exactly`` (an instrument's own events wait, outside the
        log, while it has no row)."""
        for seed in range(max(6, N_RANDOM // 2)):
            sig = panel_program(seed, "global")
            bar = program_bar(sig)
            df, names = random_panel(seed + 7, bar)
            grid = np.unique(df.index.get_level_values(0).to_numpy().astype("datetime64[us]").astype(np.int64)
                             .astype(float))
            rng = np.random.default_rng(seed)
            ev = random_events(rng, grid, bar, period=sig.ir.events[0].decl.period)
            split = int(rng.integers(1, len(grid) + 1))
            with quiet():
                want, _, _ = drive_panel(sig, df, names, ev, np.random.default_rng(seed), 0.5)
                for engine in ENGINES:
                    with self.subTest(seed=seed, split=split, engine=engine):
                        got, _, _ = drive_panel(sig, df, names, ev, np.random.default_rng(seed), 0.5, split,
                                                from_log=engine)
                        self.assertTrue(same_keyed(got, want))


# --- hand cases ---------------------------------------------------------------------------------------------------
@signal
def reviewer(t: Time, x: Ratio, ev: Events(v=Ratio, bar="1h")) -> {"lag": Ratio, "scan": Ratio, "sum": Ratio,
                                                                     "age": Ratio, "known": Ratio, "open": Ratio}:
    acc = scan(0.0, lambda s: s * 2.0 + ev.v)
    return {"lag": lag(ev.v, 1), "scan": acc, "sum": ev.new_sum(ev.v * ev.v + ev.v), "age": ev.age / hours(1),
            "known": (ev.known_at - t) / hours(1), "open": ev.at_open.v}


def outs(live_outs, names) -> np.ndarray:
    return np.array([rows_of(o, names) for o in live_outs]).T


class HandCases(unittest.TestCase):
    def test_the_reviewers_case(self):
        """Event A (known 07:30) pushed after the 07:00 row, B (known 08:30) on time: both taken on the 08:00 row
        as B then A, A's time 09:00, with `lag`, `scan`, `new_sum`, `age` and `at_open` the same live and in the
        replay of its log."""
        t = T0 + 7 * H + H * np.arange(4)
        live = reviewer.live(clock=lambda: LATER)
        got = [live.update(t=t[0], x=0.0)]
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            live.event("ev", known_at=int(T0 + 7.5 * H), v=1.0)
        self.assertEqual([str(m.message)[:5] for m in w], ["W0917"])
        live.event("ev", known_at=int(T0 + 8.5 * H), v=2.0)
        got += [live.update(t=t[r], x=0.0) for r in (1, 2, 3)]
        el = live.event_log["ev"]
        self.assertEqual(el["seq"].tolist(), [1, 0])  # B, then A
        self.assertEqual(el["v"].tolist(), [2.0, 1.0])
        self.assertEqual(el["known_at"].tolist(), [pd.Timestamp(int(T0 + 8.5 * H), unit="us", tz="UTC"),
                                                   pd.Timestamp(int(T0 + 9 * H), unit="us", tz="UTC")])
        self.assertEqual(el["reported_known_at"].iloc[1], pd.Timestamp(int(T0 + 7.5 * H), unit="us", tz="UTC"))
        [late] = live.late_events
        self.assertEqual((late.seq, late.known_at, late.e), (0, T0 + 7.5 * H, T0 + 9 * H))
        names = reviewer.output_names
        g = outs(got, names)
        self.assertEqual(g[names.index("lag")].tolist()[1], 2.0)   # A's lag is B
        self.assertEqual(g[names.index("scan")].tolist()[1], 5.0)  # 2 * 2 + 1: B, then A
        self.assertEqual(g[names.index("age")].tolist()[1:], [0.0, 1.0, 2.0])  # from A's restamped 09:00
        self.assertTrue(math.isnan(g[names.index("open")][1]))      # at_open sees B and A from the row after
        self.assertEqual(g[names.index("open")].tolist()[2:], [1.0, 1.0])
        self.assertTrue(same(g, reviewer.backtest(live.log, ev=el).to_numpy(dtype=np.float64).T))

    def test_late_events_in_push_order_differ_from_the_replay(self):
        """§6's planted bug: restamped, but taken in push order (A then B)."""
        def push_order(self, t, h):
            q = self.queue
            for ev in q:
                if math.isnan(ev[0]):
                    ev[0] = h
            taken = [ev for ev in q if ev[0] <= h]
            self.queue = [ev for ev in q if ev[0] > h]
            for ev in taken:
                self.cursors[0].take(ev[0], self._inputs(ev))
            self.cursors[0].expire(h)
            self.h = h
            return taken

        @signal
        def s(t: Time, x: Ratio, ev: Events(v=Ratio, bar="1h")) -> Ratio:
            return lag(ev.v, 1)
        with mock.patch.object(engine_py.EventSource, "advance", push_order), quiet():
            live = s.live(clock=lambda: LATER, engine="python")
            live.update(t=T0 + 7 * H, x=0.0)
            live.event("ev", known_at=int(T0 + 7.5 * H), v=1.0)
            live.event("ev", known_at=int(T0 + 8.5 * H), v=2.0)
            got = live.update(t=T0 + 8 * H, x=0.0)
            el = live.event_log["ev"]
        want = s.backtest(live.log, ev=el, engine="python").to_numpy()
        self.assertNotEqual(got, want[-1])

    def test_rejected_pushes_change_nothing(self):
        live = reviewer.live(clock=lambda: LATER)
        twin = reviewer.live(clock=lambda: LATER)
        for lv in (live, twin):
            lv.event("ev", known_at=int(T0 + 0.5 * H), v=1.0)
        bad = [({"known_at": int(T0 + 0.25 * H), "v": 1.0}, ValueError),      # goes back
               ({"known_at": float("nan"), "v": 1.0}, ValueError),
               ({"known_at": T0 + 0.5, "v": 1.0}, ValueError),                # not whole microseconds
               ({"known_at": int(T0 + H), "w": 1.0}, TypeError),              # no such field
               ({"known_at": int(T0 + H)}, KeyError),                         # a field missing
               ({"known_at": int(T0 + H), "v": 1.0, "period": int(T0)}, TypeError),
               ({"known_at": int(T0 + H), "v": "1.0"}, TypeError)]
        for kw, err in bad:
            with self.subTest(kw=kw), self.assertRaises(err):
                live.event("ev", **kw)
        with self.assertRaises(KeyError):
            live.event("nope", known_at=int(T0 + H), v=1.0)
        self.assertEqual(live.state_bytes(), twin.state_bytes())
        names = reviewer.output_names
        for r in range(3):
            self.assertTrue(same(rows_of(live.update(t=T0 + r * H, x=0.0), names),
                                 rows_of(twin.update(t=T0 + r * H, x=0.0), names)))
        with self.assertRaisesRegex(ValueError, "closer"):  # rows closer than `bar` are refused, as in a backtest
            live.update(t=T0 + 2.5 * H, x=0.0)
        self.assertEqual(live.state_bytes(), twin.state_bytes())

    def test_the_live_contract_warns_once(self):
        """W0919: an update whose clock reads before the row's end; once per live object."""
        now = [T0 / 1e6]
        live = reviewer.live(clock=lambda: now[0])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            live.update(t=T0 - H, x=0.0)             # ends at T0: on time
            self.assertEqual(w, [])
            live.update(t=T0, x=0.0)                 # ends at T0 + 1h, called at T0
            live.update(t=T0 + H, x=0.0)
        self.assertEqual([str(m.message)[:5] for m in w], ["W0919"])
        dt = reviewer.live(clock=lambda: pd.Timestamp(int(T0 + H), unit="us", tz="UTC"))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            dt.update(t=T0, x=0.0)                   # a datetime clock, exactly at the end
        self.assertEqual(w, [])

    def test_a_session_bar_live(self):
        """`bar="session"`: a row ends at its session's close (13:00 on a half day); an update outside every
        session, or a second in one session, is refused before anything changes."""
        cal = weir.Calendar.session("America/New_York", "09:30", "16:00", early_closes={"2024-11-29": "13:00"})

        @signal
        def s(t: Time, x: Ratio, eps: Events(v=Ratio, bar="session", calendar=cal)) -> Ratio:
            return eps.v
        opens = [pd.Timestamp("2024-11-27 14:30", tz="UTC"), pd.Timestamp("2024-11-29 14:30", tz="UTC")]  # half day
        live = s.live(clock=lambda: LATER)
        live.event("eps", known_at=pd.Timestamp("2024-11-27 21:00", tz="UTC"), v=1.0)   # the close: visible
        live.event("eps", known_at=pd.Timestamp("2024-11-29 18:00", tz="UTC"), v=2.0)   # the half day's close
        self.assertEqual(live.update(t=opens[0], x=0.0), 1.0)
        with self.assertRaisesRegex(ValueError, "same session"):
            live.update(t=pd.Timestamp("2024-11-27 16:00", tz="UTC"), x=0.0)
        with self.assertRaisesRegex(ValueError, "outside every session"):
            live.update(t=pd.Timestamp("2024-11-28 22:00", tz="UTC"), x=0.0)  # after the close
        self.assertEqual(live.update(t=opens[1], x=0.0), 2.0)

    def test_warmup_then_live(self):
        """History with its events, then live pushes: the log replays both."""
        t = T0 + H * np.arange(6)
        ev = pd.DataFrame({"known_at": (T0 + H * np.array([-2, 0.5, 0.5, 3, 7])).astype(np.int64),
                           "v": [1.0, 2.0, 3.0, 4.0, 5.0]})
        with quiet():
            live = reviewer.live(clock=lambda: LATER)
            warm = live.warmup(t=t, x=np.zeros(6), ev=ev)
            self.assertTrue(same(warm.to_numpy(), reviewer.backtest(t=t, x=np.zeros(6), ev=ev).to_numpy()))
            with self.assertRaisesRegex(ValueError, "went back"):  # the history's 7h event is queued already
                live.event("ev", known_at=int(T0 + 6.5 * H), v=6.0)
            live.event("ev", known_at=int(T0 + 7.5 * H), v=7.0)
            rest = [live.update(t=T0 + r * H, x=0.0) for r in (6, 7)]
        self.assertEqual(live.late_events, [])
        full = reviewer.backtest(live.log, ev=live.event_log["ev"]).to_numpy(dtype=np.float64).T
        self.assertTrue(same(full[:, 6:], outs(rest, reviewer.output_names)))
        self.assertEqual(len(live.event_log["ev"]), 6)

    def test_the_log_carries_every_kind_of_field(self):
        """Category codes, Time, Bool and ticked prices round trip through the event log bit for bit."""
        @signal
        def s(t: Time, x: Ratio, ev: Events(p=Price(tick=0.01), c=Category, when=Time, b=Bool, bar="1h")) \
                -> {"p": Price, "c": Ratio, "when": Ratio, "b": Ratio}:
            return {"p": as_float(ev.p), "c": where(ev.c == 2, 1.0, 0.0), "when": (ev.when - t) / hours(1),
                    "b": where(ev.b, 1.0, 0.0)}
        live = s.live(clock=lambda: LATER)
        live.event("ev", known_at=int(T0), p=101.37, c=2, when=pd.Timestamp(int(T0 + 5 * H), unit="us"), b=True)
        live.event("ev", known_at=int(T0 + 1.5 * H), p=None, c=None, when=None, b=False)
        got = [live.update(t=T0 + r * H, x=0.0) for r in range(2)]
        el = live.event_log["ev"]
        self.assertEqual(el["p"].iloc[0], 101.37)
        self.assertEqual(rows_of(got[0], s.output_names), [101.37, 1.0, 5.0, 1.0])
        self.assertTrue(same(outs(got, s.output_names), s.backtest(live.log, ev=el).to_numpy(dtype=np.float64).T))
        with self.assertRaisesRegex(TypeError, "whole-number codes"):
            live.event("ev", known_at=int(T0 + 2 * H), p=1.0, c="tech", when=None, b=False)
        with self.assertRaisesRegex(ValueError, "tick grid"):
            live.event("ev", known_at=int(T0 + 2 * H), p=1.001, c=1, when=None, b=False)

    def test_dates_and_revisions(self):
        """`dates="end"`: a pushed date is the end of that local day, as in a backtest; a date without `dates=`
        is refused. A revision must not go down within a period."""
        @signal
        def s(t: Time, x: Ratio, eps: Events(v=Ratio, bar="1D", dates="end", tz="America/New_York", period=True,
                                              vintage="pit", revision=True)) -> {"v": Ratio, "latest": Ratio}:
            return {"v": eps.v, "latest": eps.latest(eps.v)}
        import datetime as dt
        table = pd.DataFrame({"known_at": [dt.date(2024, 3, 9), dt.date(2024, 3, 10)], "v": [1.0, 2.0],
                              "period": [dt.date(2024, 1, 1)] * 2, "revision": [0, 1]})
        t = pd.Timestamp("2024-03-09", tz="UTC").value // 1000 + D * np.arange(4)
        live = s.live(clock=lambda: LATER)
        got = []
        for r in range(4):
            if r == 0:
                for i in range(2):
                    live.event("eps", known_at=table["known_at"][i], v=table["v"][i], period=table["period"][i],
                               revision=int(table["revision"][i]))
            got.append(live.update(t=t[r], x=0.0))
        want = s.backtest(t=t, x=np.zeros(4), eps=table).to_numpy(dtype=np.float64).T
        self.assertTrue(same(outs(got, s.output_names), want))
        self.assertTrue(same(s.backtest(live.log, eps=live.event_log["eps"]).to_numpy(dtype=np.float64).T, want))
        self.assertEqual(live.event_log["eps"]["revision"].tolist(), [0, 1])
        with self.assertRaisesRegex(ValueError, "goes down"):
            live.event("eps", known_at=dt.date(2024, 3, 20), v=3.0, period=dt.date(2024, 1, 1), revision=0)

        @signal
        def plain(t: Time, x: Ratio, eps: Events(v=Ratio, bar="1D")) -> Ratio:
            return eps.v
        with self.assertRaisesRegex(ValueError, "a date is not a time"):
            plain.live().event("eps", known_at=dt.date(2024, 3, 9), v=1.0)

    def test_a_program_without_events_has_no_event_api(self):
        @signal
        def s(x: Ratio) -> Ratio:
            return lag(x, 1)
        live = s.live()
        with self.assertRaisesRegex(TypeError, "no event input"):
            live.event("ev", known_at=0, v=1.0)
        self.assertFalse(hasattr(live, "_log"))

    def test_snapshots_restore_in_both_engines(self):
        """Phase 3: a snapshot taken by either engine restores in both, and the restored objects continue alike."""
        engines = ["python", "rust"] if weir.engine() == "rust" else ["python"]
        for a in engines:
            live = reviewer.live(engine=a, clock=lambda: LATER)
            live.update(t=T0 + 7 * H, x=0.0)
            live.event("ev", known_at=int(T0 + 7.5 * H), v=1.0)  # late, pending at the snapshot
            live.event("ev", known_at=int(T0 + 8.5 * H), v=2.0)
            snap = live.state_bytes()
            outs = []
            for b in engines:
                restored = load_state(reviewer, snap, engine=b, clock=lambda: LATER)
                self.assertEqual(restored.state_bytes(), snap)
                outs.append(restored.update(t=T0 + 8 * H, x=0.0))
            self.assertTrue(all(same(list(o.values()), list(outs[0].values())) for o in outs))
        snap = reviewer.live().state_bytes()
        load_state(reviewer, snap)

        @signal
        def other(t: Time, x: Ratio, ev: Events(v=Ratio, bar="1h", delay="1min")) -> {
                "lag": Ratio, "scan": Ratio, "sum": Ratio, "age": Ratio, "known": Ratio, "open": Ratio}:
            return reviewer.fn(t, x, ev)
        with self.assertRaises(WrongProgramError):  # the delay is in the fingerprint
            load_state(other, snap)


class PanelCases(unittest.TestCase):
    @staticmethod
    def sig(scope):
        @signal
        def s(t: Time, x: Ratio, ev: Events(v=Ratio, bar="1h", scope=scope)) -> {"l3": Ratio, "new": Ratio}:
            return {"l3": lag(ev.v, 3), "new": ev.new_count}
        return s

    def test_a_listing_starts_with_its_history(self):
        """Events pushed for an instrument before its first cross-section are all visible there, in order (D7);
        a snapshot holds them (named by `listing`), and removing the instrument drops them (W0918)."""
        s = self.sig("instrument")
        live = s.live(universe=["A", "B", "D"], clock=lambda: LATER)
        for i, v in enumerate([1.0, 2.0, 3.0, 4.0]):
            live.event("ev", "B", known_at=int(T0 + i * MIN), v=v)
        live.update(T0, {"A": {"x": 0.0}})
        live.event("ev", "D", known_at=int(T0), v=5.0)
        self.assertEqual(live.listing, ["B", "D"])
        with self.assertRaisesRegex(ValueError, "went back"):
            live.event("ev", "B", known_at=int(T0), v=0.0)
        snap = live.state_bytes()
        with self.assertRaisesRegex(ValueError, "listing"):
            load_state(s, snap, universe=["A", "B", "D"], instruments=["A"])
        back = load_state(s, snap, universe=["A", "B", "D"], instruments=["A"], listing=["B", "D"],
                          clock=lambda: LATER)
        for lv in (live, back):
            out = lv.update(T0 + H, {"A": {"x": 0.0}, "B": {"x": 0.0}})
            self.assertEqual(out["B"], {"l3": 1.0, "new": 4.0})
            self.assertEqual(lv.listing, ["D"])
            self.assertEqual(lv.update(T0 + 2 * H, {"D": {"x": 0.0}})["D"]["new"], 1.0)
        self.assertEqual(live.state_bytes(), back.state_bytes())
        live.add("C")
        live.event("ev", "C", known_at=int(T0), v=9.0)
        with self.assertWarnsRegex(WeirWarning, "W0918"):
            live.remove("C")
        live.state_bytes()
        with self.assertRaises(KeyError):
            live.event("ev", "Z", known_at=int(T0 + 2 * H), v=0.0)
        with self.assertRaises(TypeError):
            live.event("ev", known_at=int(T0 + 2 * H), v=0.0)

    def test_a_global_input_is_one_state(self):
        """A global input takes no instrument, and the instruments of a cross-section must end their rows
        together (D7)."""
        @signal
        def s(t: Time, x: Ratio, ev: Events(v=Ratio, bar="1h", scope="global", t="t")) -> Ratio:
            return ev.new_count
        live = s.live(universe=["A", "B"], clock=lambda: LATER)
        with self.assertRaises(TypeError):
            live.event("ev", "A", known_at=int(T0), v=1.0)
        live.event("ev", known_at=int(T0), v=1.0)
        with self.assertRaisesRegex(ValueError, "same time"):
            live.update(T0, {"A": {"x": 0.0, "t": T0}, "B": {"x": 0.0, "t": T0 - H}})
        self.assertEqual(live.update(T0, {"A": {"x": 0.0}}), {"A": 1.0})
        live.event("ev", known_at=int(T0 + 0.5 * H), v=1.0)
        self.assertEqual(live.update(T0 + H, {"A": {"x": 0.0}, "B": {"x": 0.0}}), {"A": 1.0, "B": 2.0})


# --- strategies and portfolios -----------------------------------------------------------------------------------
@strategy(sleeves=2)
def funding_filter(t: Time, open: Price, high: Price, low: Price, close: Price,
                   funding: Events(rate=Ratio, bar="1h")) -> Orders:
    hot = funding.rate >= 0.0001
    return Orders(entry=where(hot, 1.0, 0.0), exit=~hot, exit_on_close=funding.at_open.arrived)


@portfolio
def tilt(t: Time, open: Price, close: Price, funding: Events(rate=Ratio, bar="1h")) -> Weights:
    w = where(funding.rate > 0.0, 1.0, 0.5)
    return Weights(w / cs_sum(w))


def bars(n, seed):
    rng = np.random.default_rng(seed)
    close = 100.0 + np.cumsum(rng.integers(-50, 51, n)) / 100.0
    open_ = close + rng.integers(-20, 21, n) / 100.0
    t = pd.to_datetime((T0 + H * np.arange(n)).astype(np.int64), unit="us")
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) + 0.1, "low": np.minimum(open_, close) - 0.1,
                         "close": close}, index=pd.DatetimeIndex(t, name="t"))


def funding_table(n, seed, instruments=None):
    rng = np.random.default_rng(seed)
    k = np.sort(rng.integers(int(T0 - 3 * H), int(T0 + n * H), 3 * n))
    df = pd.DataFrame({"known_at": k, "rate": rng.integers(-3, 4, len(k)) / 10_000.0})
    if instruments is not None:
        df["instrument"] = rng.choice(instruments, len(k))
    return df


class Strategies(unittest.TestCase):
    def test_a_live_strategy_with_late_settlements_replays(self):
        """A warmup, then live bars with settlements pushed on time or one bar late: the warmup equals the
        backtest, and every live step equals the replay of the logs."""
        df = bars(40, 1)
        ev = funding_table(40, 2)
        t_us = df.index.to_numpy().astype("datetime64[us]").astype(np.int64)
        cut = t_us[19] + H
        with quiet():
            want = funding_filter.backtest(df, funding=ev)
            live = funding_filter.live(clock=lambda: LATER)
            warm = live.warmup(df.iloc[:20], funding=ev[ev.known_at <= cut])
            rng = np.random.default_rng(3)
            held = []
            steps = []
            for r in range(20, 40):
                end = t_us[r] + H
                for k in held:  # pushed late, after the row that reached it
                    live.event("funding", known_at=int(k), rate=float(ev.rate[ev.known_at == k].iloc[0]))
                held = []
                for i in np.flatnonzero((ev.known_at > end - H) & (ev.known_at <= end) & (ev.known_at > cut)):
                    if held or rng.random() < 0.3:
                        held.append(ev.known_at[i])
                    else:
                        live.event("funding", known_at=int(ev.known_at[i]), rate=float(ev.rate[i]))
                steps.append(live.update(t=df.index[r], **df.iloc[r].to_dict()))
        self.assertGreater(len(live.late_events), 0)
        self.assertTrue(same(warm.bars.to_numpy(), want.bars.iloc[:20].to_numpy()))
        replay = funding_filter.backtest(live.log, funding=live.event_log["funding"])
        self.assertTrue(same(replay.bars.iloc[:20].to_numpy(), want.bars.iloc[:20].to_numpy()))
        cols = list(steps[0].values)
        got = np.array([[s.values[c] for c in cols] for s in steps])
        self.assertTrue(same(got, replay.bars[cols].iloc[20:].to_numpy()))

    def test_a_live_panel_strategy_and_portfolio_equal_their_backtests(self):
        names = ["A", "B"]
        parts = []
        for j, n in enumerate(names):
            b = bars(30, 10 + j).iloc[j * 3:]
            b.index = pd.MultiIndex.from_arrays([b.index, [n] * len(b)], names=["t", "inst"])
            parts.append(b)
        df = pd.concat(parts).sort_index(level=0, sort_remaining=True)
        ev = funding_table(30, 4, names)
        with quiet():
            for sig, cols in ((funding_filter, ["open", "high", "low", "close"]), (tilt, ["open", "close"])):
                want = sig.backtest(df[cols], funding=ev)
                live = sig.live(universe=names, clock=lambda: LATER)
                warm = live.warmup(df[cols], funding=ev)
                again = sig.backtest(live.log, funding=live.event_log["funding"])
                with self.subTest(sig=sig.name):
                    self.assertTrue(same(warm.bars.to_numpy(), want.bars.to_numpy()))
                    self.assertTrue(same(again.bars.to_numpy(), want.bars.to_numpy()))


# --- the review of PR #150 ---------------------------------------------------------------------------------------
class ReviewFixes(unittest.TestCase):
    def test_live_portfolios_and_panel_strategies_restore(self):
        """A snapshot of a live portfolio or panel strategy with an event input restores (the portfolio's state
        stays at the snapshot's end), and the restored object continues as its backtest."""
        names = ["A", "B"]
        for seed in range(3):
            parts = []
            for j, n in enumerate(names):
                b = bars(30, 10 * seed + j).iloc[j * 3:]
                b.index = pd.MultiIndex.from_arrays([b.index, [n] * len(b)], names=["t", "inst"])
                parts.append(b)
            df = pd.concat(parts).sort_index(level=0, sort_remaining=True)
            ev = funding_table(30, seed, names)
            t = df.index.get_level_values(0)
            cut = pd.Timestamp(int(T0 + (10 + seed) * H), unit="us")
            first, second = df[t < cut], df[t >= cut]
            known = pd.to_datetime(ev.known_at, unit="us")
            with quiet():
                for sig, cols in ((funding_filter, ["open", "high", "low", "close"]), (tilt, ["open", "close"])):
                    want = sig.backtest(df[cols], funding=ev)
                    live = sig.live(universe=names, clock=lambda: LATER)
                    live.warmup(first[cols], funding=ev[known <= cut])
                    back = load_state(sig, live.state_bytes(), universe=names, instruments=live.instruments,
                                      listing=live.listing, t=first.index[-1][0], clock=lambda: LATER)
                    rest = back.warmup(second[cols], funding=ev[known > cut])
                    with self.subTest(seed=seed, sig=sig.name):
                        self.assertTrue(same(rest.bars.to_numpy(), want.bars.loc[second.index].to_numpy()))

    def test_late_prints_out_of_order_replay(self):
        """A late revision 1 applied after an on-time revision 2: revisions are checked in the order published
        (live, the order pushed; in an event log, `reported_known_at`), so the replay takes the log, and `latest`
        follows the order applied in both."""
        @signal
        def s(t: Time, x: Ratio, eps: Events(v=Ratio, bar="1h", period=True, vintage="pit", revision=True)) -> Ratio:
            return eps.latest(eps.v)
        live = s.live(clock=lambda: LATER)
        live.update(t=T0, x=0.0)
        with quiet():
            live.event("eps", known_at=int(T0 + 0.5 * H), v=1.0, period=int(T0 - D), revision=1)  # late
        live.event("eps", known_at=int(T0 + 1.5 * H), v=2.0, period=int(T0 - D), revision=2)
        got = live.update(t=T0 + H, x=0.0)
        self.assertEqual(got, 1.0)
        self.assertTrue(same(s.backtest(live.log, eps=live.event_log["eps"]).to_numpy(), [NAN, 1.0]))
        with self.assertRaisesRegex(ValueError, "goes down"):  # the revision state is kept, and snapshotted
            load_state(s, live.state_bytes()).event("eps", known_at=int(T0 + 3 * H), v=0.0, period=int(T0 - D),
                                                     revision=1)

    def test_global_rows_ending_together_are_refused(self):
        """Two cross-sections of a global input whose rows end at the same time: an event pushed between them
        would be visible to the first in a backtest, so the second is refused."""
        @signal
        def s(t: Time, x: Ratio, ev: Events(v=Ratio, bar="1h", scope="global")) -> Ratio:
            return ev.v
        live = s.live(universe=["A", "B"], clock=lambda: LATER)
        live.update(T0, {"A": {"x": 0.0, "t": T0}})
        live.event("ev", known_at=int(T0 + 0.5 * H), v=7.0)
        with self.assertRaisesRegex(ValueError, "must end after the previous"):
            live.update(T0 + 1, {"B": {"x": 0.0, "t": T0}})
        self.assertEqual(live.update(T0 + H, {"B": {"x": 0.0}}), {"B": 7.0})

    def test_global_at_open_with_different_starts_is_refused(self):
        """Lanes of one cross-section sharing a session close but not a start: a global input's `at_open` is one
        state, so the cross-section is refused; plain reads are fine."""
        cal = weir.Calendar.session("America/New_York", "09:30", "16:00")

        def make(read_open):
            @signal
            def s(t: Time, x: Ratio, ev: Events(v=Ratio, bar="session", calendar=cal, scope="global")) -> Ratio:
                return ev.at_open.v if read_open else ev.v
            return s
        day1, day2 = pd.Timestamp("2024-03-04 14:30", tz="UTC"), pd.Timestamp("2024-03-05 14:30", tz="UTC")
        rows = {"A": {"x": 0.0, "t": day2}, "B": {"x": 0.0, "t": day2 + pd.Timedelta("90min")}}
        for read_open in (True, False):
            s = make(read_open)
            live = s.live(universe=["A", "B"], clock=lambda: LATER)
            live.update(day1, {"B": {"x": 0.0}})
            live.event("ev", known_at=day2 + pd.Timedelta("30min"), v=7.0)
            if read_open:
                with self.assertRaisesRegex(ValueError, "start their rows at the same time"):
                    live.update(day2, rows)
                continue
            out = live.update(day2, rows)
            self.assertEqual(out, {"B": 7.0, "A": 7.0})
            self.assertTrue(same(s.backtest(live.log, ev=live.event_log["ev"]).to_numpy(), [NAN, 7.0, 7.0]))

    def test_an_event_pushed_after_the_open_is_late_for_at_open(self):
        """After the 08:00 row (ended 09:00), an event known at 09:50 is pushed at 10:05, during the 10:00 row: on
        time for that row's end, but the open didn't have it, so for a program that reads `at_open` it is late
        (W0917), its time the row's end; the replay agrees."""
        clock = Clock()
        live = reviewer.live(clock=clock)
        clock.us = T0 + 9 * H
        live.update(t=T0 + 8 * H, x=0.0)
        clock.us = T0 + 10 * H + 5 * MIN
        live.event("ev", known_at=int(T0 + 9 * H + 50 * MIN), v=1.0)
        clock.us = T0 + 11 * H
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            got = [live.update(t=T0 + 10 * H, x=0.0)]
        self.assertEqual([str(m.message)[:5] for m in w], ["W0917"])
        clock.us = T0 + 12 * H
        got.append(live.update(t=T0 + 11 * H, x=0.0))
        [late] = live.late_events
        self.assertEqual(late.e, T0 + 11 * H)
        names = reviewer.output_names
        g = outs(got, names)
        self.assertTrue(math.isnan(g[names.index("open")][0]))  # not at the 10:00 open
        self.assertEqual(g[names.index("open")][1], 1.0)
        self.assertEqual(g[names.index("age")][0], 0.0)
        replay_ = reviewer.backtest(live.log, ev=live.event_log["ev"]).to_numpy(dtype=np.float64).T
        self.assertTrue(same(g, replay_[:, 1:]))

    def test_a_naive_clock_is_refused(self):
        import datetime as dt
        live = reviewer.live(clock=dt.datetime.now)
        with self.assertRaisesRegex(TypeError, "naive"):
            live.event("ev", known_at=int(T0), v=1.0)
        aware = reviewer.live(clock=lambda: dt.datetime.now(dt.timezone.utc))
        aware.event("ev", known_at=int(T0), v=1.0)

    def test_a_late_event_pending_at_a_snapshot_is_reported_when_applied(self):
        live = reviewer.live(clock=lambda: LATER)
        live.update(t=T0, x=0.0)
        with quiet():
            live.event("ev", known_at=int(T0 + 0.5 * H), v=1.0)
        back = load_state(reviewer, live.state_bytes(), clock=lambda: LATER)
        self.assertEqual(back.late_events, [])
        back.update(t=T0 + H, x=0.0)
        [late] = back.late_events
        self.assertEqual((late.seq, late.known_at, late.e), (0, T0 + 0.5 * H, T0 + 2 * H))


# --- planted bugs (§6), each caught by the check meant to catch it -----------------------------------------------
class PlantedBugs(unittest.TestCase):
    """Planted in the Python reference engine (`python_engine`); test_events_rust.py plants Rust's."""

    def setUp(self):
        python_engine(self)

    def caught(self, check) -> bool:
        try:
            check()
        except AssertionError:
            return True
        return False

    def replay_holds(self, seeds=range(12), split=False):
        """``drive``'s checks (every event pushed before the last row applied), the replay, and with ``split``
        the run restarted from a snapshot equal to the run without one."""
        for seed in seeds:
            sig, t, x, ev, rng = live_case(seed)
            at = int(np.random.default_rng(seed).integers(1, len(t) + 1)) if split else None
            with quiet():
                got, logs, _ = drive(sig, t, x, ev, rng, late_p=0.3, split=at, open_p=0.15)
                assert same(got, replay(sig, logs)), seed
                if split:
                    whole, _, _ = drive(sig, t, x, ev, live_case(seed)[4], late_p=0.3, open_p=0.15)
                    assert same(got, whole), seed

    def plant(self, name, fn, check):
        with mock.patch.object(engine_py.EventSource, name, fn):
            self.assertTrue(self.caught(check))
        check()

    def test_a_late_event_dropped(self):
        real = engine_py.EventSource.advance

        def drop(self, t, h):
            self.queue = [ev for ev in self.queue if not math.isnan(ev[0])]
            return real(self, t, h)
        self.plant("advance", drop, self.replay_holds)

    def test_a_late_event_applied_without_restamping(self):
        real = engine_py.EventSource.advance

        def keep(self, t, h):
            for ev in self.queue:
                if math.isnan(ev[0]):
                    ev[0] = ev[2] + self.delay
            return real(self, t, h)
        self.plant("advance", keep, self.replay_holds)

    def test_a_late_events_reported_time_used_for_age_and_at_open(self):
        real = engine_py.EventSource._inputs

        def reported(self, ev):
            out = real(self, ev)
            out[self.n_fields] = ev[2] + self.delay  # `e` in the program (known_at) is the vendor's
            return out
        self.plant("_inputs", reported, self.replay_holds)

    def test_the_queue_left_out_of_a_snapshot(self):
        real = engine_py.EventSource._save_events

        def empty(self, w, events):
            return real(self, w, [])
        self.plant("_save_events", empty, lambda: self.replay_holds(split=True))


if __name__ == "__main__":
    unittest.main()
