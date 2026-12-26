"""The bucket a stream starts partway through (design 0018, D5) when the stream starts in a gap of it: a lunch break, or
the night between two sessions of a week. Only that bucket is left out, also if no later row falls in it. Checked
against a slow model written from the design, row by row, on random calendars, starts and gaps."""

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
from weir import Calendar, Ratio, Time, WeirWarning, engine_py, load_state, timeframe  # noqa: E402
from weir.compiler import Signal  # noqa: E402

from test_calendars import (Buckets, D, MIN, describe, oracle_local_buckets, oracle_session_buckets,  # noqa: E402
                            oracle_sessions, random_desc, us)
from test_timeframes import ENGINES, close_enough, python_only, same  # noqa: E402

N = int(os.environ.get("WEIR_FIRST_BUCKET_N", "60"))
OUT = ("first", "last", "max", "min", "sum", "count", "closed", "fresh", "start", "end", "sf_first", "sf_last",
       "sf_max", "sf_min", "sf_sum", "sf_count")


def everything(spec, bar, **kw):
    def fn(t: Time, x: Ratio):
        tf = timeframe(spec, bar=f"{bar // MIN}min", **kw)
        flag = lambda c: weir.where(c, 1.0, 0.0)  # noqa: E731
        out = {k: getattr(tf, k)(x) for k in OUT[:6]}
        out |= {"closed": flag(tf.closed), "fresh": flag(tf.fresh)}
        epoch = weir.lag(t, 1) - weir.lag(t, 1)  # a duration of 0
        out |= {"start": (tf.start - t + epoch) / weir.minutes(1), "end": (tf.end - t + epoch) / weir.minutes(1)}
        return out | {f"sf_{k}": getattr(tf.so_far, k)(x) for k in OUT[:6]}
    return Signal(fn, "everything")


def model(t, x, buckets, bar):
    """Every output of ``everything``, from the design's words and nothing of the engine's."""
    if not isinstance(buckets, Buckets):
        buckets = Buckets(*buckets)
    starts, ends, _ = buckets
    ps, pe, pb = buckets.parts

    def stats(v):
        v = [a for a in v if a == a]
        return [v[0], v[-1], max(v), min(v), sum(v), len(v)] if v else [np.nan] * 5 + [0.0]
    # the bucket the stream starts partway through: it has begun, and part of it is still to come
    partial = [j for j in range(len(starts)) if starts[j] < t[0] < ends[j] and pe[pb == j].max() > t[0]]
    rows = {j: [] for j in range(len(starts))}
    where = np.full(len(t), -1)
    for i, u in enumerate(t):
        for q in np.flatnonzero((ps <= u) & (u < pe)):
            rows[int(pb[q])].append(i)
            where[i] = pb[q]
    done = {}  # the row a bucket completes on -> the bucket (the later one, if two do)
    for j, mine in rows.items():
        if mine and j not in partial:
            after = [i for i in range(mine[0], len(t)) if t[i] + bar >= ends[j]]
            if after:
                done.setdefault(after[0], []).append(j)
    out = np.full((len(t), len(OUT)), np.nan)
    last = None
    for i, u in enumerate(t):
        closed = done.get(i, [])
        if closed:
            last = max(closed)
        out[i, 6] = float(bool(closed))
        out[i, 7] = 0.0
        if last is not None:
            upto = [k for k in rows[last] if k <= i]
            out[i, :6] = stats([x[k] for k in upto])
            later = ends[ends > ends[last]]
            out[i, 7] = float(not len(later) or u + bar < later[0])
            if i:
                out[i, 8], out[i, 9] = (starts[last] - u) / MIN, (ends[last] - u) / MIN
        j = int(where[i])
        if j >= 0 and j not in partial:
            out[i, 10:] = stats([x[k] for k in rows[j] if k <= i])
    return out


def in_gaps(buckets, bar):
    """The bar times in the gaps inside buckets: begun, not ended, and in no part."""
    starts, ends, _ = buckets
    ps, pe, pb = buckets.parts
    out = []
    for j in range(len(starts)):
        mine = pb == j
        for a, b in zip(pe[mine][:-1], ps[mine][1:]):
            out += list(np.arange(a, b, bar))
    return np.array(out)


def quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        return f(*a, **k)


def case(seed):
    """``(t, x, buckets, spec, bar, calendar arguments)``: most streams start in a gap, half of those with nothing more
    in that bucket."""
    g, rng = np.random.default_rng(seed), random.Random(seed)
    d0 = pd.Timestamp("2023-01-02") + pd.Timedelta(days=int(g.integers(0, 700)))
    bar = int(g.choice([15, 30, 60])) * MIN
    spec = ("1D", "1W", "month", "2h")[seed % 4]
    span = 70 if spec == "month" else 24
    desc = random_desc(rng, d0, d0 + pd.Timedelta(days=span))
    sessions = oracle_sessions(desc, d0 - pd.Timedelta(days=70), d0 + pd.Timedelta(days=span + 70))
    buckets = oracle_session_buckets(sessions, 120 * MIN if spec == "2h" else spec)
    lo = us(d0) + int(g.integers(0, 5 * 24 * 60 // 15)) * 15 * MIN
    t = np.arange(lo - lo % bar, lo + span * D, bar, dtype=np.float64)
    t = t[g.random(len(t)) < g.choice([1.0, 0.7, 0.2])]
    gaps = in_gaps(buckets, bar)
    gaps = gaps[(gaps >= lo) & (gaps < lo + 9 * D)]
    if len(gaps) and seed % 5:
        first = gaps[g.integers(len(gaps))]
        end = buckets[1][np.flatnonzero((buckets[0] < first) & (first < buckets[1]))[0]]
        hole = end + int(g.integers(0, 40)) * bar if g.random() < 0.6 else first
        some = gaps[(gaps > first) & (gaps < end)]  # maybe more rows in the gaps, still none in a session
        t = np.unique(np.r_[first, some[g.random(len(some)) < 0.2], t[t >= max(hole, first + bar)]])
    kept = [t[0]]
    for u in t[1:]:  # bars don't overlap
        if u - kept[-1] >= bar:
            kept.append(u)
    t = np.array(kept[:700])
    x = np.round(100.0 + np.cumsum(g.normal(0.0, 1.0, len(t))), 1)
    x[g.random(len(t)) < 0.05] = np.nan
    return t, x, buckets, "120min" if spec == "2h" else spec, bar, dict(calendar=describe(desc))


def old_step():
    """The kernel before the fix: the first row's verdict stays with whichever bucket opens first."""
    real = engine_py.Tf.step

    def step(self, x, t):
        waiting = self.started and not self.counting and not self.open
        before = self.cursor_t
        if waiting:
            self.cursor_t = np.inf  # no row is before any bucket's start
        out = real(self, x, t)
        if waiting and t != t:
            self.cursor_t = before
        return out
    return mock.patch.object(engine_py.Tf, "step", step)


class Model(unittest.TestCase):
    def agree(self, got, want, what=""):
        got = got.to_numpy(dtype=float)
        for m, name in enumerate(OUT):
            ok = close_enough if name.endswith("sum") else same
            self.assertTrue(ok(got[:, m], want[:, m]), (name, what))

    def test_random_calendars_starts_and_gaps(self):
        fixed = 0
        for seed in range(N):
            t, x, buckets, spec, bar, kw = case(seed)
            want, s = model(t, x, buckets, bar), everything(spec, bar, **kw)
            with self.subTest(seed=seed, spec=spec):
                for engine in ENGINES:
                    self.agree(quiet(s.backtest, t=t, x=x, engine=engine), want, engine)
                    live = s.live(engine=engine)
                    cut = 1 + seed % 3  # restored while still in the gap, most often
                    parts = [quiet(live.warmup, t=t[:cut], x=x[:cut])]
                    for other in ENGINES:
                        again = load_state(s, live.state_bytes(), engine=other)
                        rest = quiet(again.warmup, t=t[cut:], x=x[cut:])
                        self.agree(pd.concat([*parts, rest]), want, (engine, other))
                with old_step():
                    was = quiet(s.backtest, t=t, x=x, engine="python").to_numpy(dtype=float)
                fixed += not close_enough(was, want, 1e-12)
        self.assertGreater(fixed, N // 6)  # the cases hit what was wrong

    def test_nothing_else_changes(self):
        """Bit for bit: the kernel gives something else only where the stream starts in a gap of a bucket that then has
        no row."""
        changed = 0
        for seed in range(N):
            t, x, buckets, spec, bar, kw = case(1000 + seed)
            s = everything(spec, bar, **kw)
            now = quiet(s.backtest, t=t, x=x, engine="python").to_numpy()
            with old_step():
                was = quiet(s.backtest, t=t, x=x, engine="python").to_numpy()
            ps, pe, pb = buckets.parts
            inside = [j for j in range(len(buckets[0])) if buckets[0][j] < t[0] < buckets[1][j]]
            empty = any(not ((t[:, None] >= ps[pb == j]) & (t[:, None] < pe[pb == j])).any() for j in inside)
            if not empty:
                self.assertEqual(now.tobytes(), was.tobytes(), seed)
            changed += now.tobytes() != was.tobytes()
        self.assertGreater(changed, 0)

    def test_buckets_without_gaps(self):
        """24/7, in UTC and in a zone, and sessions cut into hours: no gap to start in, and the model holds."""
        g = np.random.default_rng(5)
        for tz in ("UTC", "America/New_York", "Australia/Lord_Howe"):
            for spec in ("1h", "1D", "1W", "month"):
                lo = us("2024-03-29 07:00") + int(g.integers(0, 90)) * 30 * MIN
                t = np.arange(lo, lo + 40 * D, 30 * MIN, dtype=np.float64)
                t = t[g.random(len(t)) < 0.3]
                x = g.normal(size=len(t))
                b = oracle_local_buckets(tz, 60 * MIN if spec == "1h" else spec, t[0], t[-1])
                s = everything(spec, 30 * MIN, tz=tz)
                for engine in ENGINES:
                    self.agree(quiet(s.backtest, t=t, x=x, engine=engine), model(t, x, b, 30 * MIN), (tz, spec))


TOKYO = Calendar.session("Asia/Tokyo", "09:00", "15:00", breaks=("11:30", "12:30"), start="2023-01-01",
                         end="2025-12-31")


def daily(spec, **kw):
    def fn(t: Time, x: Ratio):
        tf = timeframe(spec, bar="30min", **kw)
        return {"last": tf.last(x), "closed": weir.where(tf.closed, 1.0, 0.0), "count": tf.so_far.count(x)}
    return Signal(fn, "daily")


class ByHand(unittest.TestCase):
    def closes(self, s, stamps, tz):
        index = pd.DatetimeIndex(stamps).tz_localize(tz)
        frame = pd.DataFrame({"x": np.arange(1.0, len(index) + 1.0)}, index=index)
        out = [quiet(s.backtest, frame, engine=e) for e in ENGINES]
        for o in out[1:]:
            self.assertTrue(same(o.to_numpy(), out[0].to_numpy()))
        closed = out[0]["closed"].to_numpy() == 1.0
        return [x.strftime("%a %H:%M") for x in index[closed]], out[0]

    def test_a_row_in_mondays_lunch_break(self):
        days = [list(pd.date_range(f"{d} 09:00", f"{d} 11:00", freq="30min"))
                + list(pd.date_range(f"{d} 12:30", f"{d} 14:30", freq="30min")) for d in ("2024-06-04", "2024-06-05")]
        s = daily("1D", calendar=TOKYO)
        for lead in (["2024-06-03 11:30"], ["2024-06-03 11:30", "2024-06-03 12:00"],
                     ["2024-06-03 12:00", "2024-06-03 18:00"]):
            when, out = self.closes(s, [*map(pd.Timestamp, lead), *days[0], *days[1]], "Asia/Tokyo")
            self.assertEqual(when, ["Tue 14:30", "Wed 14:30"], lead)
            self.assertEqual(out["count"].iloc[len(lead)], 1.0)
        # with a row in Monday's afternoon it is Monday that is left out, as before
        lead = [pd.Timestamp("2024-06-03 11:30"), pd.Timestamp("2024-06-03 13:00")]
        when, _ = self.closes(s, [*lead, *days[0], *days[1]], "Asia/Tokyo")
        self.assertEqual(when, ["Tue 14:30", "Wed 14:30"])

    def test_a_row_on_thursday_night_then_a_whole_week(self):
        ny = Calendar.session("America/New_York", "09:30", "16:00", start="2023-01-01", end="2025-12-31")
        week = [x for d in pd.bdate_range("2024-06-10", "2024-06-21")
                for x in pd.date_range(f"{d.date()} 09:30", f"{d.date()} 15:30", freq="30min")]
        when, _ = self.closes(daily("1W", calendar=ny), [pd.Timestamp("2024-06-06 18:00"), *week], "America/New_York")
        self.assertEqual(when, ["Fri 15:30", "Fri 15:30"])

    def test_one_instrument_of_a_panel(self):
        full = pd.DatetimeIndex([x for d in ("2024-06-03", "2024-06-04", "2024-06-05")
                                 for a, b in (("09:00", "11:00"), ("12:30", "14:30"))
                                 for x in pd.date_range(f"{d} {a}", f"{d} {b}", freq="30min")])
        full = full.tz_localize("Asia/Tokyo")
        late = full[full >= pd.Timestamp("2024-06-04", tz="Asia/Tokyo")].insert(
            0, pd.Timestamp("2024-06-03 11:30", tz="Asia/Tokyo"))
        long = pd.concat({"A": pd.DataFrame({"x": 1.0}, index=full), "B": pd.DataFrame({"x": 2.0}, index=late)},
                         names=["i", "t"]).swaplevel().sort_index()
        s = daily("1D", calendar=TOKYO)
        for engine in ENGINES:
            out = quiet(s.backtest, long, engine=engine)
            for name, n in (("A", 3), ("B", 2)):
                self.assertEqual(out.xs(name, level=1)["closed"].sum(), n, (name, engine))
            live = s.live(universe=["A", "B"], engine=engine)
            self.assertTrue(same(quiet(live.warmup, long).to_numpy(), out.to_numpy()))

    def test_a_snapshot_from_before_the_fix(self):
        """It loads, and goes on right: the state already held the last row's time."""
        s = daily("1D", calendar=TOKYO)
        stamps = [pd.Timestamp("2024-06-03 11:30")] + [
            x for d in ("2024-06-04", "2024-06-05") for a, b in (("09:00", "11:00"), ("12:30", "14:30"))
            for x in pd.date_range(f"{d} {a}", f"{d} {b}", freq="30min")]
        t = pd.DatetimeIndex(stamps).tz_localize("Asia/Tokyo").as_unit("us").asi8.astype(float)
        x = np.arange(float(len(t)))
        want = quiet(s.backtest, t=t, x=x)
        with old_step():
            old = s.live(engine="python")
            old.warmup(t=t[:1], x=x[:1])
            data = old.state_bytes()
        for engine in ENGINES:
            new = s.live(engine=engine)
            new.warmup(t=t[:1], x=x[:1])
            self.assertEqual(new.state_bytes(), data)  # the same bytes: the format and the state didn't change
            again = load_state(s, data, engine=engine)
            self.assertTrue(same(again.warmup(t=t[1:], x=x[1:]).to_numpy(), want.to_numpy()[1:]))


class PlantedBug(unittest.TestCase):
    def test_the_model_catches_the_old_kernel(self):
        python_only(self)
        with old_step(), self.assertRaises(AssertionError):
            ByHand("test_a_row_in_mondays_lunch_break").test_a_row_in_mondays_lunch_break()


if __name__ == "__main__":
    unittest.main()
