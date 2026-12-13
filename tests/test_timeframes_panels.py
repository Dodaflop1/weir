"""Higher timeframes on panels, phase 4 (design 0018, LUC-74): ``day.fresh``.

``day.fresh`` is true where an instrument's last completed bucket is the latest
one of the calendar that has ended by the row's end ``t + bar`` (D8), so
``cs_rank(day.last(mom), among=day.fresh)`` never ranks yesterday's value
against the day before's. It reads only the instrument's own rows and the
calendar (0004 D2).

* **An independent oracle** for ``fresh``, per lane: the lane's counted
  buckets (its rows grouped by bucket, a partial first bucket dropped), the
  latest one with ``end <= t + bar``, against the calendar's latest bucket
  with ``end <= t + bar``: ``fmod`` buckets in integer arithmetic, calendar
  buckets from the table's arrays (which phase 2 checked against pandas and
  ``exchange_calendars``).
* **The guarantees on panels**, on random programs that rank and average
  ``among=`` ``fresh`` over random panels (lanes listing late, missing
  closing rows and whole buckets), on "24/7" UTC and on phase 2's random
  calendars: Rust == Python bit for bit in the dense and the long layout;
  batch == live (one cross-section at a time, and ``warmup`` then ``update``);
  each lane's per-lane outputs equal to the lane run alone; prefix equality and
  causality; snapshots after random rows, the same bytes from both engines,
  each restoring the other's.
* **Hand cases:** the 23:00 row makes a day fresh; a lane missing it is fresh
  from its next row; a lane listing mid-day isn't fresh until its first whole
  day completes; a lane with no row on a day isn't fresh the next day, and
  ``among=day.fresh`` leaves it out of the rank; a session calendar's holidays
  and weekends keep ``fresh``, a day the calendar doesn't know as a holiday
  doesn't.
* **IR 13:** a program that reads ``fresh`` is IR 13; every other timeframe
  program keeps its IR 12 text, fingerprint and outputs
  (``tests/fixtures/fresh_compat.json``, recorded on main before LUC-74).
* **The golden** ``v13_timeframes`` still describes its program and data.
* **Planted bugs**, each caught here and then reverted (Rust's own are in
  ``engine/src/tf_tests.rs``).
"""

import json
import math
import os
import random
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
from weir import (Bool, Calendar, Ratio, Time, WeirWarning, calendars, cs_count, cs_mean, cs_rank,  # noqa: E402
                  cs_top, cs_zscore, ema, engine_py, lag, rolling_mean, signal, timeframe, where)
from weir.compiler import Signal  # noqa: E402

import test_calendars  # noqa: E402
from test_guarantees import same  # noqa: E402
from test_timeframes import HOW, SPEC_US, SPECS, T0, bar_name, random_data  # noqa: E402

HAS_RUST = weir.engine() == "rust"
ENGINES = ["python", "rust"] if HAS_RUST else ["python"]


def engines():
    """The engines to run now (the planted bugs make the Rust engine read as unavailable)."""
    return ["python", "rust"] if weir.engine_rust.available() else ["python"]
MIN = 60_000_000.0
H = 60 * MIN
D = 24 * H
N_RANDOM = int(os.environ.get("WEIR_TF_PANEL_N", "30"))
PER_LANE = ("fresh", "d", "b")  # the random programs' outputs that read no other lane


def quiet(test):
    w = warnings.catch_warnings()
    w.__enter__()
    warnings.simplefilter("ignore", WeirWarning)
    test.addCleanup(w.__exit__, None, None, None)


# --- random programs and panels ----------------------------------------------------------------------
def panel_program(seed: int, draw=None) -> Signal:
    """A random program on a random timeframe that ranks, averages or picks its daily values among the lanes
    that are ``fresh``. ``draw(rng)`` as in ``test_timeframes.random_program``."""
    rng = random.Random(seed)
    if draw is None:
        spec, bar = rng.choice(SPECS)
        tf_kw = {}
    else:
        spec, bar, tf_kw, _ = draw(rng)

    def prog(t: Time, a: Ratio, b: Ratio):
        tf = timeframe(spec, bar=bar_name(bar), **tf_kw)
        leaves = [a, b]

        def completed():
            return getattr(tf, rng.choice(HOW))(rng.choice(leaves))

        def daily(depth=0):
            c = rng.randrange(5 if depth < 2 else 1)
            if c == 0:
                return completed()
            x = daily(depth + 1)
            return [None, lambda: rolling_mean(x, rng.randint(1, 3)), lambda: x / lag(x, 1) - 1.0,
                    lambda: ema(x, rng.randint(1, 4)), lambda: x - completed()][c]()

        fresh = tf.fresh
        d = daily()
        cs = rng.randrange(3)
        return {
            "fresh": fresh,
            "d": d,
            "b": rolling_mean(where(fresh, 1.0, 0.0), rng.randint(2, 5)),     # a base-clock op reading `fresh`
            "rank": cs_rank(d, among=fresh, pct=rng.random() < 0.5),
            "cs": [lambda: cs_mean(daily(), among=fresh), lambda: cs_zscore(d, among=fresh),
                   lambda: cs_count(d, among=fresh)][cs](),
            "top": cs_top(d, 1, among=fresh),
        }

    return Signal(prog, f"tf_panel_{seed}")


def tf_node(sig):
    return next(n for n in sig.ir.nodes if n.op == "tf")


def lanes_from(rng, t, a, b, n_lanes, period):
    """``n_lanes`` lanes on the rows of one instrument's data: lane 0 has them all; the others list later, miss
    a random share of rows (closing rows included), now and then every row of a stretch as long as a bucket,
    and have their own values."""
    out = []
    for lane in range(n_lanes):
        keep = np.ones(len(t), bool)
        if lane:
            keep &= rng.random(len(t)) >= rng.choice([0.0, 0.15, 0.4])
            keep[:int(rng.integers(0, len(t) // 3))] = False
            if rng.random() < 0.6:
                w0 = t[int(rng.integers(0, len(t)))]
                keep &= ~((t >= w0) & (t < w0 + period))
            if not keep.any():
                keep[-1] = True
        a2 = np.round(a + rng.normal(0, 2, len(t)) * lane, 2)
        b2 = b if lane == 0 else np.round(rng.normal(0, 1, len(t)), 0)
        out.append((t[keep], a2[keep], b2[keep]))
    return out


def random_panel_cases():
    """``(name, signal, lanes)``: random programs on "24/7" UTC and on phase 2's random calendars, each with
    2 to 4 lanes of data."""
    for seed in range(N_RANDOM):
        sig = panel_program(seed)
        tf = tf_node(sig)
        spec = next(k for k, v in SPEC_US.items() if v == (tf.params[2], tf.params[3]))
        t, a, b = random_data(seed, spec, tf.params[4])
        rng = np.random.default_rng(seed)
        yield f"utc{seed}", sig, lanes_from(rng, t, a, b, int(rng.integers(2, 5)), tf.params[2])
    for seed in range(N_RANDOM):
        c = test_calendars.draw_calendar(seed)
        sig = panel_program(seed, lambda r: (c["spec"], c["bar"], c["kw"], None))
        t, a, b = test_calendars.calendar_data(seed, c)
        rng = np.random.default_rng(seed)
        period = {"1h": H, "2h": 2 * H, "4h": 4 * H, "1D": D, "1W": 7 * D, "month": 30 * D}[c["spec"]]
        yield f"cal{seed}", sig, lanes_from(rng, t, a, b, int(rng.integers(2, 5)), period)


# --- layouts ---------------------------------------------------------------------------------------------
class Panel:
    """A panel as a (T, N) grid (every lane's timestamps on one row per distinct timestamp), its long frame
    (timestamp-major, lanes in column order) and its long cells."""

    def __init__(self, lanes):
        # lanes in the order a backtest gives them (first row, then name), so `cs_*` reductions and ties agree
        self.order = sorted(range(len(lanes)), key=lambda j: lanes[j][0][0])
        lanes = [lanes[j] for j in self.order]
        self.lanes = lanes
        self.times = np.unique(np.concatenate([t for t, _, _ in lanes]))
        T, N = len(self.times), len(lanes)
        self.presence = np.zeros((T, N), bool)
        self.t, self.a, self.b = (np.full((T, N), np.nan) for _ in range(3))
        for j, (t, a, b) in enumerate(lanes):
            r = np.searchsorted(self.times, t)
            self.presence[r, j] = True
            self.t[r, j], self.a[r, j], self.b[r, j] = t, a, b
        self.cells = np.argwhere(self.presence)            # (R, 2): row-major, so timestamp-major, then lane
        self.names = [f"L{j}" for j in range(N)]           # sorted names: lane order is first row, then name

    def frame(self, upto=None):
        cells = self.cells if upto is None else self.cells[self.cells[:, 0] < upto]
        r, j = cells[:, 0], cells[:, 1]
        idx = pd.MultiIndex.from_arrays([pd.to_datetime(self.t[r, j].astype(np.int64), unit="us"),
                                         [self.names[k] for k in j]])
        return pd.DataFrame({"a": self.a[r, j], "b": self.b[r, j]}, index=idx)

    def dense(self, program):
        """(k, R): the batch on the dense grid, at the present cells."""
        out = program.batch_panel([self.t, self.a, self.b], self.presence)
        return np.asarray(out)[:, self.cells[:, 0], self.cells[:, 1]]

    def long(self, program):
        """(k, R): the batch on the long layout."""
        r, j = self.cells[:, 0], self.cells[:, 1]
        cols = [self.t[r, j], self.a[r, j], self.b[r, j]]
        return np.asarray(program.batch_panel_long(cols, r, j, len(self.lanes), len(self.times)))


def programs(sig):
    out = {"python": engine_py.PyProgram(sig.ir, sig.program_text)}
    if HAS_RUST:
        out["rust"] = weir.engine_rust.RustProgram(sig.ir, sig.program_text())
    return out


def outputs(res) -> np.ndarray:
    return np.asarray(res.to_numpy(), dtype=np.float64).T


def run(sig, p: Panel, engine=None, upto=None) -> np.ndarray:
    return outputs(sig.backtest(p.frame(upto), engine=engine))


def run_live(sig, p: Panel, engine=None) -> np.ndarray:
    """One cross-section at a time."""
    live = sig.live(universe=p.names, engine=engine)
    got = []
    for r in range(len(p.times)):
        lanes = np.flatnonzero(p.presence[r])
        rows = {p.names[j]: {"a": p.a[r, j], "b": p.b[r, j]} for j in lanes}
        out = live.update(pd.Timestamp(int(p.times[r]), unit="us"), rows)
        got += [[out[p.names[j]][k] for k in sig.output_names] for j in lanes]
    return np.array(got, dtype=np.float64).T


# --- the oracle ------------------------------------------------------------------------------------------
def oracle_fresh(t, params) -> np.ndarray:
    """``fresh`` on one lane's rows ``t``, without the engine's kernel: the lane's counted buckets (those with
    a row inside one of their parts, less a partial first bucket); at each row, the latest of them with
    ``end <= t + bar`` against the calendar's latest bucket with ``end <= t + bar``."""
    t = np.asarray(t, dtype=np.float64)
    period, origin, bar, table = params[2], params[3], params[4], params[5]
    reach = t + bar
    if table < 0:                                               # `fmod` buckets, in integers
        ti, p, o = t.astype(np.int64), int(period), int(origin)
        start = ti - np.mod(ti - o, p)
        counted = set(start.tolist())
        if ti[0] != start[0]:
            counted.discard(int(start[0]))
        ends = np.array(sorted(s + p for s in counted), dtype=np.int64)
        ri = reach.astype(np.int64)
        latest = ri - np.mod(ri - o, p)                         # the start of reach's bucket ends the latest
        k = np.searchsorted(ends, ri, side="right") - 1
        done = np.where(k >= 0, ends[np.maximum(k, 0)], np.iinfo(np.int64).min)
        return (k >= 0) & (done == latest)
    tab = calendars.get_table(int(table))
    lo, hi = t.min() - 400 * D, t.max() + 400 * D
    starts, ends_all, _ = tab.arrays(lo, hi)
    pstarts, pends = tab.part_arrays(lo, hi)
    pi = np.searchsorted(pends, t, side="right")                # the first part ending after each row
    inside = (pi < len(pends)) & (pstarts[np.minimum(pi, len(pends) - 1)] <= t)
    bucket = np.searchsorted(ends_all, pends[np.minimum(pi, len(pends) - 1)], side="left")
    counted = set(bucket[inside].tolist())
    if t[0] > starts[bucket[0]]:                                # the partial first bucket (§12)
        counted.discard(int(bucket[0]))
    ends = np.sort(ends_all[sorted(counted)]) if counted else np.zeros(0)
    k = np.searchsorted(ends, reach, side="right") - 1
    done = np.where(k >= 0, ends[np.maximum(k, 0)] if len(ends) else 0.0, np.nan)
    j = np.searchsorted(ends_all, reach, side="right") - 1
    latest = np.where(j >= 0, ends_all[np.maximum(j, 0)], np.nan)
    return (k >= 0) & (done == latest)


def check_oracle(sig, lanes):
    """Every lane's ``fresh`` in the panel against the oracle on its own rows."""
    p = Panel(lanes)
    out = run(sig, p)
    f = sig.output_names.index("fresh")
    params = next(n.params for n in sig.ir.nodes if n.op == "tf" and n.params[0] == 7.0)
    for j, (t, _, _) in enumerate(p.lanes):
        got = out[f][p.cells[:, 1] == j]
        want = oracle_fresh(t, params).astype(np.float64)
        assert same(got, want), f"lane {j}: `fresh` differs from the oracle at its rows " \
                                f"{np.flatnonzero(got != want)[:5].tolist()}"


def check_lanes_alone(sig, lanes):
    """Each lane's per-lane outputs equal the lane run alone (0004 D2)."""
    p = Panel(lanes)
    out = run(sig, p)
    ks = [sig.output_names.index(k) for k in PER_LANE]
    for j, (t, a, b) in enumerate(p.lanes):
        alone = outputs(sig.backtest(t=t, a=a, b=b))
        assert same(out[ks][:, p.cells[:, 1] == j], alone[ks]), f"lane {j} differs from the lane alone"


# --- the guarantees ---------------------------------------------------------------------------------------
class Oracle(unittest.TestCase):
    def setUp(self):
        quiet(self)

    def test_fresh_matches_the_oracle_on_every_lane(self):
        n = 0
        for name, sig, lanes in random_panel_cases():
            with self.subTest(name):
                check_oracle(sig, lanes)
                n += 1
        self.assertEqual(n, 2 * N_RANDOM)

    def test_the_oracle_sees_stale_lanes(self):
        """The random panels exercise both values of `fresh` after a lane's first completed bucket."""
        stale = 0
        for name, sig, lanes in random_panel_cases():
            params = next(n.params for n in sig.ir.nodes if n.op == "tf" and n.params[0] == 7.0)
            for t, _, _ in lanes:
                f = oracle_fresh(t, params)
                if f.any():
                    stale += int((~f[np.argmax(f):]).sum() > 0)
        self.assertGreater(stale, N_RANDOM // 2)


class Guarantees(unittest.TestCase):
    def setUp(self):
        quiet(self)

    def test_rust_equals_python_in_both_layouts(self):
        for name, sig, lanes in random_panel_cases():
            with self.subTest(name):
                p = Panel(lanes)
                progs = programs(sig)
                ref = p.dense(progs["python"])
                for engine, prog in progs.items():
                    self.assertTrue(same(p.dense(prog), ref), f"{engine}, dense")
                    self.assertTrue(same(p.long(prog), ref), f"{engine}, long")
                for engine in ENGINES:
                    self.assertTrue(same(run(sig, p, engine), ref), f"{engine}, backtest")

    def test_batch_equals_live(self):
        for name, sig, lanes in random_panel_cases():
            with self.subTest(name):
                p = Panel(lanes)
                ref = run(sig, p, "python")
                for engine in ENGINES:
                    self.assertTrue(same(run_live(sig, p, engine), ref), f"{engine}: live, one cross-section at a time")
                    k = int(np.random.default_rng(len(name)).integers(1, len(p.times)))
                    live = sig.live(universe=p.names, engine=engine)
                    first = outputs(live.warmup(p.frame(k)))
                    rest = []
                    for r in range(k, len(p.times)):
                        lanes_r = np.flatnonzero(p.presence[r])
                        out = live.update(pd.Timestamp(int(p.times[r]), unit="us"),
                                          {p.names[j]: {"a": p.a[r, j], "b": p.b[r, j]} for j in lanes_r})
                        rest += [[out[p.names[j]][c] for c in sig.output_names] for j in lanes_r]
                    got = np.concatenate([first, np.array(rest, dtype=np.float64).T.reshape(len(ref), -1)], axis=1)
                    self.assertTrue(same(got, ref), f"{engine}: warmup of {k} rows, then update")

    def test_each_lane_steps_on_its_own_rows(self):
        for name, sig, lanes in random_panel_cases():
            with self.subTest(name):
                check_lanes_alone(sig, lanes)

    def test_prefixes_equal_the_full_backtest(self):
        for name, sig, lanes in random_panel_cases():
            with self.subTest(name):
                p = Panel(lanes)
                full = run(sig, p)
                rng = random.Random(name)
                for k in rng.sample(range(1, len(p.times)), 3):
                    n = int((p.cells[:, 0] < k).sum())
                    self.assertTrue(same(run(sig, p, upto=k), full[:, :n]), f"prefix of {k} rows")

    def test_no_lookahead(self):
        for name, sig, lanes in random_panel_cases():
            with self.subTest(name):
                p = Panel(lanes)
                full = run(sig, p)
                bar = tf_node(sig).params[4]
                rng = np.random.default_rng(len(name))
                for trial in range(3):
                    k = int(rng.integers(1, len(p.times) - 1))
                    cut = p.times[k]
                    changed = []
                    for t, a, b in lanes:
                        later = t > cut
                        t2, a2, b2 = t.copy(), a.copy(), b.copy()
                        if trial == 0:      # every later value
                            a2[later] = rng.normal(100, 5, later.sum())
                            b2[later] = np.nan
                        elif trial == 1:    # later rows dropped
                            keep = ~later | (rng.random(len(t)) < 0.5)
                            t2, a2, b2 = t2[keep], a2[keep], b2[keep]
                        else:               # later timestamps moved
                            t2[later] += bar * int(rng.integers(1, 30))
                        changed.append((t2, a2, b2))
                    n = int((p.cells[:, 0] <= k).sum())
                    out = run(sig, Panel(changed))
                    self.assertTrue(same(out[:, :n], full[:, :n]), f"trial {trial}: an output at or before row {k}")

    def test_snapshots_are_the_same_bytes_and_restore_across_engines(self):
        for name, sig, lanes in random_panel_cases():
            if len(name) % 2:
                continue
            with self.subTest(name):
                p = Panel(lanes)
                ref = run(sig, p, "python")
                rng = random.Random(name)
                for k in sorted(rng.sample(range(1, len(p.times)), 2)):
                    n = int((p.cells[:, 0] < k).sum())
                    lives = {}
                    for engine in ENGINES:
                        lives[engine] = sig.live(universe=p.names, engine=engine)
                        lives[engine].warmup(p.frame(k))
                    state = lives["python"].state_bytes()
                    if HAS_RUST:
                        self.assertEqual(lives["rust"].state_bytes(), state, f"the snapshots after {k} rows differ")
                    inst = lives["python"].instruments
                    last = pd.Timestamp(int(p.times[k - 1]), unit="us")
                    for dst in ENGINES:
                        again = weir.load_state(sig, state, universe=p.names, instruments=inst, t=last, engine=dst)
                        rest = p.frame()[n:]
                        self.assertTrue(same(outputs(again.warmup(rest)), ref[:, n:]), f"restored into {dst} at {k}")

    def test_generators_cover_what_fresh_meets(self):
        kinds, tables = set(), 0
        for name, sig, lanes in random_panel_cases():
            tf = tf_node(sig)
            tables += tf.params[5] >= 0
            kinds |= {(n.op, n.args[2] != n.args[1]) for n in sig.ir.nodes if n.op.startswith("cs_")}
        self.assertGreaterEqual(tables, N_RANDOM // 2)
        for op in ("cs_rank", "cs_mean", "cs_zscore", "cs_count", "cs_top"):
            self.assertIn((op, True), kinds)


# --- hand cases ----------------------------------------------------------------------------------------
@signal
def daily_rank(t: Time, x: Ratio) -> {"fresh": Bool, "closed": Bool, "last": Ratio, "rank": Ratio,
                                      "rank_all": Ratio, "n": Ratio}:
    day = timeframe("1D", bar="1h")
    close = day.last(x)
    return {"fresh": day.fresh, "closed": day.closed, "last": close,
            "rank": cs_rank(close, among=day.fresh), "rank_all": cs_rank(close), "n": cs_count(close, among=day.fresh)}


def hourly(start_h, end_h, skip=()):
    """Hourly rows from T0 + start_h hours to T0 + end_h hours, without the hours in ``skip``."""
    hours = [h for h in range(start_h, end_h) if h not in set(skip)]
    return T0 + H * np.array(hours, dtype=np.float64)


class HandCases(unittest.TestCase):
    """Monday 1 January 2024 (UTC) to Thursday, hourly bars."""

    def setUp(self):
        quiet(self)

    def frame(self, lanes):
        rows = []
        for name, t in lanes.items():
            for k, ts in enumerate(t):
                rows.append((pd.Timestamp(int(ts), unit="us"), name, 100.0 + k + 10 * (ord(name) - 65)))
        df = pd.DataFrame(rows, columns=["t", "inst", "x"]).set_index(["t", "inst"]).sort_index()
        return df

    def run_all(self, lanes):
        df = self.frame(lanes)
        res = {e: daily_rank.backtest(df, engine=e) for e in engines()}
        for e in engines()[1:]:
            self.assertTrue(same(res[e].to_numpy(), res["python"].to_numpy()), e)
        return res["python"]

    def at(self, res, inst, hour):
        return res.xs((pd.Timestamp(int(T0 + H * hour), unit="us"), inst))

    def test_lanes_on_their_own_rows(self):
        lanes = {
            "A": hourly(0, 72),                          # every row
            "B": hourly(0, 72, skip=[23, 47]),           # misses Monday's and Tuesday's 23:00 rows
            "C": hourly(13, 72),                         # lists on Monday at 13:00: a partial first day
            "D": hourly(0, 72, skip=range(24, 48)),      # no row on Tuesday
        }
        res = self.run_all(lanes)
        # the 23:00 row closes Monday (its bar ends at 00:00): fresh from there
        self.assertEqual(tuple(self.at(res, "A", 22)[["fresh", "closed"]]), (0.0, 0.0))
        self.assertEqual(tuple(self.at(res, "A", 23)[["fresh", "closed"]]), (1.0, 1.0))
        # B has no 23:00 row: its 00:00 row closes Monday by the gap rule, and is fresh
        self.assertEqual(tuple(self.at(res, "B", 24)[["fresh", "closed"]]), (1.0, 1.0))
        # C started Monday at 13:00: Monday doesn't count, so it is fresh only once Tuesday closes
        self.assertEqual(self.at(res, "C", 30)["fresh"], 0.0)
        self.assertEqual(self.at(res, "C", 47)["fresh"], 1.0)
        # D has no row on Tuesday: on Wednesday its last day is Monday, not fresh until Wednesday closes
        for h in (48, 60, 70):
            self.assertEqual(self.at(res, "D", h)["fresh"], 0.0, h)
            self.assertEqual(self.at(res, "D", h)["last"], self.at(res, "D", 23)["last"])
        self.assertEqual(self.at(res, "D", 71)["fresh"], 1.0)
        # Wednesday noon: A, B and C rank among themselves; `rank_all` ranks D's Monday close too
        noon = res.xs(pd.Timestamp(int(T0 + 60 * H), unit="us"), level=0)
        self.assertTrue(math.isnan(noon.loc["D", "rank"]))                # left out
        self.assertTrue(same(noon["n"].to_numpy(), [3.0, 3.0, 3.0, np.nan]))  # D is outside the cross-section
        self.assertFalse(math.isnan(noon.loc["D", "rank_all"]))
        # before any day completes, nothing is fresh
        self.assertTrue((res.xs(pd.Timestamp(int(T0 + 20 * H), unit="us"), level=0)["fresh"] == 0.0).all())

    def test_a_single_instrument(self):
        @signal
        def one(t: Time, x: Ratio) -> Bool:
            return timeframe("1D", bar="1h").fresh

        t = hourly(0, 60, skip=range(24, 48))
        for e in engines():
            got = np.asarray(one.backtest(t=t, x=np.ones(len(t)), engine=e))
            want = np.r_[np.zeros(23), np.ones(1), np.zeros(len(t) - 24)]   # Monday, then stale: no Tuesday
            self.assertTrue(same(got, want), e)

    def test_sessions_holidays_and_weekends(self):
        """A session calendar with Thanksgiving: fresh stays true overnight, across the holiday and the weekend;
        a weekday the calendar doesn't know as a holiday, with no rows, leaves every lane stale."""
        cal = Calendar.session("America/New_York", "09:30", "16:00", holidays=["2024-11-28"],
                               start="2024-01-01", end="2025-12-31")

        @signal
        def sess(t: Time, x: Ratio) -> Bool:
            return timeframe("1D", bar="30min", calendar=cal).fresh

        def rows(day, hours):
            base = pd.Timestamp(day, tz="America/New_York")
            return [(base + pd.Timedelta(hours=h)).tz_convert("UTC").tz_localize(None).value / 1000.0 for h in hours]

        session = [9.5 + 0.5 * k for k in range(13)]           # 09:30 to 15:30
        t = np.array(rows("2024-11-26", session) + rows("2024-11-26", [18, 22]) + rows("2024-11-27", session)
                     + rows("2024-11-28", [10, 12]) + rows("2024-11-30", [12]) + rows("2024-12-02", [10])
                     # Tuesday 3 December: no rows at all (a closure the calendar doesn't know)
                     + rows("2024-12-04", [10, 15.5]))
        for e in engines():
            got = np.asarray(sess.backtest(t=t, x=np.ones(len(t)), engine=e))
            n = len(session)
            want = np.r_[np.zeros(n - 1), 1.0,     # Tuesday's session completes on its 15:30 bar
                         1.0, 1.0,                 # and stays fresh overnight
                         np.ones(n),               # Wednesday: Tuesday's is the latest ended, then its own
                         1.0, 1.0,                 # Thanksgiving: Wednesday's is still the latest
                         0.0,                      # Saturday: Friday's session ended with no row here
                         0.0,                      # Monday 10:00: still Friday's missing
                         0.0, 1.0]                 # Wednesday 4 December: Tuesday ended unseen; fresh at 15:30
            self.assertTrue(same(got, want), f"{e}: {got}")


# --- a bucket shorter than the bar (§14) -----------------------------------------------------------------
SESSION_NY = Calendar.session("America/New_York", "09:30", "16:00", start="2024-01-01", end="2025-12-31")


def short_bucket_rows():
    """45-minute bars from 10:00 New York time on two days, Monday 4 and Tuesday 5 March 2024, plus a 20:00 row
    on Monday: the hourly buckets from the 09:30 open are 09:30, 10:30, ..., 14:30-15:30 and 15:30-16:00, which
    is shorter than the bar, and the 15:15 bar (to 16:00) straddles 15:30."""
    out = []
    for day, extra in (("2024-03-04", [20.0]), ("2024-03-05", [])):
        base = pd.Timestamp(day, tz="America/New_York")
        for h in [10 + 0.75 * k for k in range(8)] + extra:
            out.append((base + pd.Timedelta(hours=h)).tz_convert("UTC").tz_localize(None).value / 1000.0)
    return np.array(out)


# 10:00 starts mid-bucket (a partial first bucket); each row up to 14:30 completes or follows the latest bucket;
# the 15:15 row completes 14:30-15:30, but 15:30-16:00 has ended by its end (16:00) with no row here, so it isn't
# fresh, nor overnight (20:00), until the next session's 10:00 row completes 09:30-10:30.
SHORT_BUCKET_FRESH = [0, 1, 1, 1, 1, 1, 1, 0, 0] + [1, 1, 1, 1, 1, 1, 1, 0]


class ShortBuckets(unittest.TestCase):
    """§14: a bucket shorter than `bar`. D8 as written: the 15:30-16:00 bucket has ended by the 15:15 bar's end
    with no row of the lane in it, so the lane is stale from that row until it completes a later bucket. With
    the same bars on every lane, `among=fresh` is empty there. The backtest warns W0909 (straddling bars)."""

    def program(self, calendar):
        @signal
        def short(t: Time, x: Ratio) -> {"fresh": Bool, "n": Ratio}:
            hour = timeframe("1h", calendar=calendar, bar="45min")
            return {"fresh": hour.fresh, "n": cs_count(hour.last(x), among=hour.fresh)}
        return short

    def check(self, calendar):
        sig = self.program(calendar)
        t = short_bucket_rows()
        for e in engines():
            with self.assertWarns(WeirWarning) as w:
                got = np.asarray(sig.backtest(t=t, x=np.arange(len(t), dtype=float), engine=e)["fresh"])
            self.assertIn("W0909", str(w.warning))
            self.assertTrue(same(got, SHORT_BUCKET_FRESH), f"{e}: {got}")
            # two lanes on the same bars: nobody is in the cross-section on the 15:15 and 20:00 rows
            df = pd.concat([pd.DataFrame({"x": np.arange(len(t), dtype=float)},
                                         index=pd.MultiIndex.from_arrays([pd.to_datetime(t.astype(np.int64), unit="us"),
                                                                          [name] * len(t)]))
                            for name in ("A", "B")]).sort_index()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", WeirWarning)
                n = sig.backtest(df, engine=e)["n"].xs("A", level=1).to_numpy()
            stale = np.array(SHORT_BUCKET_FRESH) == 0
            self.assertTrue(np.isnan(n[stale]).all() and (n[~stale] == 2.0).all(), f"{e}: {n}")

    def test_a_session_calendar(self):
        self.check(SESSION_NY)

    @unittest.skipIf(test_calendars.xc is None, "exchange_calendars is not installed")
    def test_xnys(self):
        self.check("XNYS")

    def test_the_rust_fixture_is_this_program(self):
        """``tests/fixtures/fresh_short_buckets.weir-ir``, which Rust's
        ``fresh_with_a_bucket_shorter_than_the_bar`` pins to the same values, is this program on the session."""
        @signal
        def fresh_short_buckets(t: Time, x: Ratio) -> Bool:
            return timeframe("1h", calendar=SESSION_NY, bar="45min").fresh
        with open(os.path.join(HERE, "fixtures", "fresh_short_buckets.weir-ir")) as f:
            text = "".join(line for line in f if not line.startswith("#"))
        drop = lambda s: [ln for ln in s.splitlines() if not ln.startswith("writer ")]  # noqa: E731
        self.assertEqual(drop(text), drop(fresh_short_buckets.saved_ir()))


# --- IR 13, compatibility and the golden ----------------------------------------------------------------
class Versions(unittest.TestCase):
    def test_a_program_reading_fresh_is_ir_13(self):
        self.assertTrue(daily_rank.saved_ir().startswith("weir-ir 13\n"))
        self.assertTrue(daily_rank.ir.to_text().startswith("weir-ir 13\n"))

        @signal
        def without(t: Time, x: Ratio) -> Ratio:
            return cs_rank(timeframe("1D", bar="1h").last(x))
        self.assertTrue(without.saved_ir().startswith("weir-ir 12\n"))

    def test_explain_names_fresh(self):
        self.assertIn("tf[1D].fresh", daily_rank.explain())

    def test_fresh_is_a_bool_on_the_base_clock(self):
        @signal
        def f(t: Time, x: Ratio) -> Ratio:
            day = timeframe("1D", bar="1h")
            return rolling_mean(where(day.fresh, 1.0, 0.0), 3)   # no `on=`: `fresh` is on the base clock
        self.assertEqual(len(f.ir.nodes) > 0, True)
        node = next(n for n in f.ir.nodes if n.op == "tf")
        self.assertEqual((node.params[0], node.params[1]), (7.0, 0.0))
        self.assertIsNone(next(n for n in f.ir.nodes if n.op == "rmean").gate)


class Compatibility(unittest.TestCase):
    def test_timeframe_programs_without_fresh_are_unchanged(self):
        """Every digest of ``tests/fixtures/fresh_compat.json``, recorded on main before LUC-74: phase 1's and
        phase 2's random programs keep their saved text, IR text, fingerprint and outputs (one instrument and
        a panel) on both engines."""
        import fresh_compat
        with open(os.path.join(HERE, "fixtures", "fresh_compat.json")) as f:
            before = json.load(f)
        now = fresh_compat.digests()
        if test_calendars.xc is None:     # phase 2's draws depend on whether exchange_calendars is installed
            before = {k: v for k, v in before.items() if not k.startswith("cal_")}
            now = {k: v for k, v in now.items() if not k.startswith("cal_")}
        self.assertEqual(sorted(now), sorted(before))
        for name, d in before.items():
            got = {k: v for k, v in now[name].items() if k in d}
            if not HAS_RUST:
                d = {k: v for k, v in d.items() if "rust" not in k}
            self.assertEqual(got, d, name)


class Golden(unittest.TestCase):
    def test_the_golden_files_describe_their_program_and_data(self):
        """``tests/golden/v13_timeframes.*`` were written once from ``fresh_golden_program``; its program and
        data still give the files' text and inputs, and both engines the files' outputs."""
        import fresh_golden_program as g
        path = os.path.join(HERE, "golden", "v13_timeframes")
        with open(path + ".weir-ir") as f:
            text = "".join(line for line in f if not line.startswith("#"))
        self.assertEqual(text.split("\n", 2)[2], g.v13_timeframes.saved_ir().split("\n", 2)[2])  # past `writer`
        t, x, presence = g.data()
        cells = []
        with open(path + ".panel-golden") as f:
            lines = [ln for ln in f if not ln.startswith("#")]
        self.assertEqual(lines[0].split(), ["lanes", str(g.LANES), "rows", str(g.ROWS)])
        for ln in lines[1:]:
            at, rest = ln.split(":")
            ins, outs = rest.split("->")
            r, j = map(int, at.split())
            hexes = lambda s: np.array([int(h, 16) for h in s.split()], dtype=np.uint64).view(np.float64)  # noqa
            self.assertTrue(same(hexes(ins), [t[r, j], x[r, j]]))
            cells.append((r, j, hexes(outs)))
        self.assertEqual(len(cells), int(presence.sum()))
        want = np.array([c[2] for c in cells]).T
        for engine, prog in programs(g.v13_timeframes).items():
            out = np.asarray(prog.batch_panel([t, x], presence))
            got = np.array([out[:, r, j] for r, j, _ in cells]).T
            self.assertTrue(same(got, want), engine)


# --- planted bugs ----------------------------------------------------------------------------------------
def first_cases(n=6, calendar=False):
    out = []
    for name, sig, lanes in random_panel_cases():
        if name.startswith("cal") == calendar:
            out.append((name, sig, lanes))
        if len(out) == n:
            break
    return out


def plant_across_lanes():
    """`fresh` against the newest bucket any lane has completed (state shared across lanes)."""
    shared = {"newest": -math.inf}
    real = engine_py.Tf._output

    def output(self, developing):
        if self.fresh and not self.so_far:
            if self.done_end == self.done_end and self.done_end > shared["newest"]:
                shared["newest"] = self.done_end
            return 1.0 if self.done_end == shared["newest"] else 0.0
        return real(self, developing)
    return mock.patch.object(engine_py.Tf, "_output", output)


def plant_only_on_closing_row():
    """`fresh` only where the lane had the closing row: a bucket finished by the gap rule isn't fresh."""
    real_step, real_finish = engine_py.Tf.step, engine_py.Tf._finish

    def step(self, x, t):
        self._gap = self.open and t == t and t >= self.end
        return real_step(self, x, t)

    def finish(self):
        real_finish(self)
        if getattr(self, "_gap", False):
            self._gap = False
            self.next_end = math.nan
    return mock.patch.multiple(engine_py.Tf, step=step, _finish=finish)


def plant_not_restored():
    """A restored `fresh` kernel doesn't find the bucket after its completed one again."""
    real = engine_py.Tf.load

    def load(self, r):
        real(self, r)
        self.next_cur, self.next_end = None, math.nan
    return mock.patch.object(engine_py.Tf, "load", load)


def plant_row_start():
    """`fresh` compared at the row's start `t` instead of its end `t + bar`."""
    real = engine_py.Tf._output

    def output(self, developing):
        if self.fresh and not self.so_far:
            return 1.0 if self.row_end - self.bar < self.next_end else 0.0
        return real(self, developing)
    return mock.patch.object(engine_py.Tf, "_output", output)


def plant_by_bucket_length():
    """`fresh` for one bucket length after the completed bucket's end."""
    def find_next(self):
        self.next_end = self.done_end + (self.done_end - self.done_start)
    return mock.patch.object(engine_py.Tf, "_find_next", find_next)


class PlantedBugs(unittest.TestCase):
    """Planted in the Python reference engine, so they run there (Rust's own are in `engine/src/tf_tests.rs`)."""

    def setUp(self):
        quiet(self)
        p = mock.patch.object(weir.engine_rust, "available", lambda: False)
        p.start()
        self.addCleanup(p.stop)

    def assert_caught(self, plant, check, cases):
        for _, sig, lanes in cases:
            check(sig, lanes)                     # passes before planting
        with plant():
            caught = 0
            for _, sig, lanes in cases:
                try:
                    check(sig, lanes)
                except AssertionError:
                    caught += 1
        self.assertGreater(caught, 0, "the planted bug went unnoticed")
        for _, sig, lanes in cases:
            check(sig, lanes)                     # and passes again once reverted

    def test_fresh_from_another_lanes_rows(self):
        self.assert_caught(plant_across_lanes, check_lanes_alone, first_cases())
        self.assert_caught(plant_across_lanes, check_oracle, first_cases())

    def test_fresh_only_on_the_lane_with_the_closing_row(self):
        self.assert_caught(plant_only_on_closing_row, check_oracle, first_cases())
        case = HandCases("test_lanes_on_their_own_rows")
        case.setUp()
        with plant_only_on_closing_row(), self.assertRaises(AssertionError):
            case.test_lanes_on_their_own_rows()

    def test_fresh_left_out_of_a_snapshot(self):
        def check(sig, lanes):
            p = Panel(lanes)
            ref = run(sig, p)
            for k in (len(p.times) // 3, 2 * len(p.times) // 3):
                n = int((p.cells[:, 0] < k).sum())
                live = sig.live(universe=p.names)
                live.warmup(p.frame(k))
                again = weir.load_state(sig, live.state_bytes(), universe=p.names, instruments=live.instruments,
                                        t=pd.Timestamp(int(p.times[k - 1]), unit="us"))
                assert same(outputs(again.warmup(p.frame()[n:])), ref[:, n:]), f"restored at row {k}"
        self.assert_caught(plant_not_restored, check, first_cases(4))

    def test_fresh_at_the_rows_start(self):
        # identical wherever a row's bar ends inside a bucket it can close: only a bucket shorter than the bar
        # (or a bar into a break) tells `t` from `t + bar`
        case = ShortBuckets("test_a_session_calendar")
        case.setUp()
        case.test_a_session_calendar()
        with plant_row_start(), self.assertRaises(AssertionError):
            case.test_a_session_calendar()

    def test_fresh_for_one_bucket_length(self):
        # the same on `fmod` buckets; on calendars, wrong across nights, weekends and holidays
        self.assert_caught(plant_by_bucket_length, check_oracle, first_cases(8, calendar=True))
        case = HandCases("test_sessions_holidays_and_weekends")
        case.setUp()
        with plant_by_bucket_length(), self.assertRaises(AssertionError):
            case.test_sessions_holidays_and_weekends()


if __name__ == "__main__":
    unittest.main()
