"""Event inputs, joined as of the time they became known (design 0023, phase 1: Python backtests).

`eps: Events(actual=Price, bar="1h")`: row `t` sees exactly the events with
`e = known_at + delay <= end(t)` (`t + bar`, or the session's close), in
(`e`, sequence) order; `eps.at_open` sees those with `e <= t`. Fields are values
on the event clock, which ticks once per event.

Checked against an independent pandas oracle (§6): event-level columns built
from the table with pandas (`shift` for `lag`, `ffill`, the newest period's
first and latest prints, every period's prints for `period_ago`, cumulative
counts), joined with `merge_asof(rows, events, left_on=end(t), right_on=e,
direction="backward")` with the events sorted by (`e`, sequence); `new_sum`
against an event-order Neumaier sum. Stateful ops on the event clock against
the same op run by the engine as an ordinary program over the sorted event
rows.

With the guarantees on random programs and random event tables (ties, events
exactly on bar ends and starts, bursts in one bar, events before the first row
and after the last, NaN fields, revisions): the row schedule equals the column
schedule bit for bit; causality on events (changing an event, moving it later
or deleting it never changes an output at a row whose end is before its `e`,
nor an `at_open` output at a row starting before it); prefix equality; a panel
equals each instrument run alone, with per-instrument and global tables.
Plus the hand cases of §6, the diagnostics of §3.7, routing, the planted bugs
phase 1 can hold, and compatibility (`events_compat.py`)."""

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

os.environ["NO_COLOR"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from test_guarantees import same  # noqa: E402
from weir import (Bool, Category, Duration, Orders, Price, Ratio, Time, WeirError, WeirWarning, cs_mean,  # noqa: E402
                  cs_rank, cumsum, diff, either, ema, engine_py, ffill, fillna, hours, isnan, lag, rolling_max,
                  rolling_mean, rolling_std, scan, signal, strategy, timeframe, units, where)
from weir import events as wev  # noqa: E402
from weir.compiler import Signal  # noqa: E402
from weir.events import Events  # noqa: E402

MIN = 60_000_000.0
H = 60 * MIN
D = 24 * H
T0 = 1_704_067_200_000_000.0  # 2024-01-01 00:00 UTC
N_RANDOM = int(os.environ.get("WEIR_EVENTS_N", "150"))
NAN = float("nan")


def python_engine(case: unittest.TestCase) -> None:
    """Run ``case`` on the Python reference engine, whatever ``engine=`` says: its planted bugs are planted there
    (since phase 3, ``engine="auto"`` runs event programs on Rust)."""
    from weir import compiler
    patcher = mock.patch.object(compiler, "_engine", lambda engine=None, ir=None: None)
    patcher.start()
    case.addCleanup(patcher.stop)


def codes(fn, **kw) -> list:
    try:
        Signal(fn, **kw)
    except WeirError as e:
        return e.codes
    return []


def mat(out) -> np.ndarray:
    if isinstance(out, pd.DataFrame):
        return out.to_numpy(dtype=np.float64).T
    return np.asarray(out, dtype=np.float64).reshape(1, -1)


def quiet(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        return fn(*args, **kw)


def bar_name(bar: float) -> str:
    return f"{int(bar // MIN)}min"


# --- data ------------------------------------------------------------------------------------------------------
def random_rows(rng, bar, n):
    """``n`` slots of regular bars from T0 with random gaps, and a bar-clock column ``x`` (whole 1/1024ths)."""
    t = T0 + bar * np.arange(n)
    keep = rng.random(n) >= rng.choice([0.0, 0.1, 0.3])
    keep[0] = True
    t = t[keep]
    x = rng.integers(-4000, 4000, len(t)) / 1024.0
    x[rng.random(len(t)) < 0.05] = np.nan
    return t, x


def random_events(rng, t, bar, n=None, period=False, revisions=False):
    """A random event table over rows ``t`` (unsorted, as a vendor gives it): events exactly on bar ends and on
    bar starts, 1 µs after an end, inside bars, bursts of many in one bar, ties, before the first row and after
    the last; fields with NaN; with ``period``, quarters reported late, revised, sometimes out of order."""
    lo, hi = float(t[0]), float(t[-1]) + bar
    n = int(rng.integers(0, 80)) if n is None else n
    known = []
    for _ in range(n):
        k = rng.integers(9)
        r = float(t[rng.integers(len(t))])
        if k == 0:
            known.append(r + bar)                          # exactly on a bar's end
        elif k == 1:
            known.append(r)                                # exactly on a bar's start
        elif k == 2:
            known.append(r + bar + 1.0)                    # 1 µs after an end
        elif k == 3:
            known.append(lo - float(rng.integers(1, 5 * bar)))  # before the first row
        elif k == 4:
            known.append(hi + float(rng.integers(0, 3 * bar)))  # at or after the last row's end
        elif k == 5 and known:
            known.append(known[rng.integers(len(known))])  # a tie
        elif k == 6:
            base = r + float(rng.integers(0, bar))
            m = int(rng.integers(2, 7))                    # a burst in one bar
            known.extend(base + float(rng.integers(0, bar // 4 + 1)) for _ in range(m))
        else:
            known.append(lo + float(rng.integers(0, max(1, int(hi - lo)))))
    known = np.array(known[:max(n, 0)] if n else [], dtype=np.float64)
    E = len(known)
    a = rng.integers(-3000, 3000, E) / 1024.0
    b = rng.integers(1, 3000, E) / 512.0
    a[rng.random(E) < 0.1] = np.nan
    b[rng.random(E) < 0.1] = np.nan
    df = pd.DataFrame({"known_at": known.astype(np.int64), "a": a, "b": b})
    if period:
        # quarter p ends at q_end(p); reported weeks later; revised now and then, sometimes after the next is out
        order = np.argsort(known, kind="stable")
        p = np.zeros(E, dtype=np.int64)
        q = 0
        for i in order:
            u = rng.random()
            if u < 0.55 or q == 0:
                q += 1
                p[i] = q
            elif u < 0.85:
                p[i] = q                                   # a revision of the newest
            else:
                p[i] = max(1, q - int(rng.integers(1, 4)))  # a revision (or a late first print) of an older one
        df["period"] = (lo - 400 * D + p * 3 * D).astype(np.int64)
        if revisions:
            df["revision"] = 0
    return df.sample(frac=1.0, random_state=int(rng.integers(1 << 30))).reset_index(drop=True) if E else df


# --- the oracle: pandas, not the engine's event code --------------------------------------------------------------
def neumaier(values) -> float:
    s = c = 0.0
    seen = False
    for v in values:
        if math.isnan(v):
            continue
        seen = True
        tt = s + v
        c += (s - tt) + v if abs(s) >= abs(v) else (v - tt) + s
        s = tt
    return s + c if seen else NAN


def sorted_events(ev, delay=0.0) -> pd.DataFrame:
    E = ev.reset_index(drop=True).copy()
    E["pos"] = np.arange(len(E))
    E["e"] = E["known_at"].astype(np.float64) + delay
    return E.sort_values(["e", "pos"], kind="mergesort").reset_index(drop=True)


def visible(E, bound) -> np.ndarray:
    """How many events are visible at each bound: `merge_asof` backward on `e`, ties: the last."""
    if not len(E):
        return np.zeros(len(bound), dtype=np.int64)
    rows = pd.DataFrame({"b": np.asarray(bound, dtype=np.float64)})
    idx = E[["e"]].assign(idx=np.arange(len(E)))
    m = pd.merge_asof(rows, idx, left_on="b", right_on="e", direction="backward")
    return (m["idx"].fillna(-1).astype(np.int64) + 1).to_numpy()


def held(col, vis) -> np.ndarray:
    col = np.asarray(col, dtype=np.float64)
    if not len(col):
        return np.full(len(vis), NAN)
    return np.where(vis > 0, col[np.maximum(vis - 1, 0)], NAN)


def newest_period(E, x):
    """The newest period's first print and latest revision of ``x`` after each event (pandas)."""
    P = E["period"].cummax()
    first_of = E.drop_duplicates("period", keep="first").set_index("period")[x]
    first = P.map(first_of).to_numpy(dtype=np.float64)
    j = pd.Series(np.where(E["period"] == P, np.arange(len(E)), np.nan)).ffill().astype(np.int64)
    latest = E[x].to_numpy(dtype=np.float64)[j.to_numpy()]
    return first, latest


def periods_ago(E, x, n, which):
    """``x`` for the period ``n`` before the newest, over every period seen so far (equal to the kernel's ring,
    which keeps the n + 1 newest)."""
    out = np.full(len(E), NAN)
    for i in range(len(E)):
        seen = E.iloc[: i + 1]
        ps = np.sort(seen["period"].unique())[::-1]
        if len(ps) <= n:
            continue
        rows = seen[seen["period"] == ps[n]]
        out[i] = rows[x].iloc[0] if which == "first" else rows[x].iloc[-1]
    return out


def engine_over_events(op, values) -> np.ndarray:
    """A stateful op run by the engine as an ordinary program over the event rows."""
    sig = Signal(lambda x: op(x), name="over_events")
    sig.inputs[0] = ("x", Ratio)
    return np.asarray(sig.backtest(x=np.asarray(values, dtype=np.float64), engine="python"), dtype=np.float64)


def _over_events_signal(op):
    def prog(x: Ratio) -> Ratio:
        return op(x)
    return Signal(prog, name="over_events")


def over_events(op, values) -> np.ndarray:
    return np.asarray(_over_events_signal(op).backtest(x=np.asarray(values, dtype=np.float64), engine="python"),
                      dtype=np.float64)


ACCESSORS = ["a", "b", "lag_a", "age", "count", "count_w", "arrived", "new", "sum_a", "sum_ab", "known", "ff_b",
             "rm_a", "open_a", "open_new", "open_age", "open_sum", "first", "latest", "ago1", "ago2_latest"]


def accessor_signal(bar, delay="0s", period=False):
    """Every accessor of an event input, one output each."""
    def prog(t: Time, x: Ratio, ev: Events(a=Ratio, b=Ratio, bar=bar_name(bar), delay=delay, period=period,
                                           vintage="pit" if period else None)):
        out = {"a": ev.a, "b": ev.b, "lag_a": lag(ev.a, 2), "age": ev.age / hours(1), "count": ev.count(),
               "count_w": ev.count("5h"), "arrived": where(ev.arrived, 1.0, 0.0), "new": ev.new_count,
               "sum_a": ev.new_sum(ev.a), "sum_ab": ev.new_sum(ev.a * ev.b),
               "known": (ev.known_at - t) / hours(1), "ff_b": ffill(ev.b), "rm_a": rolling_mean(ev.a, 3),
               "open_a": ev.at_open.a, "open_new": ev.at_open.new_count, "open_age": ev.at_open.age / hours(1),
               "open_sum": ev.at_open.new_sum(ev.at_open.b)}
        if period:
            out.update({"first": ev.first(ev.a), "latest": ev.latest(ev.a), "ago1": ev.period_ago(ev.a, 1),
                        "ago2_latest": ev.period_ago(ev.a, 2, "latest")})
        return out
    return Signal(prog, name="accessors")


def oracle(t, bar, ev, delay_us=0.0, period=False) -> dict:
    E = sorted_events(ev, delay_us)
    end = t + bar
    vis, vis_open = visible(E, end), visible(E, t)
    prev = np.r_[0, vis[:-1]]
    prev_open = np.r_[0, vis_open[:-1]]
    a, b, e = (E[c].to_numpy(dtype=np.float64) for c in ("a", "b", "e"))

    def sums(col, v, p):
        return np.array([neumaier(col[lo:hi]) for lo, hi in zip(p, v)])

    out = {"a": held(a, vis), "b": held(b, vis), "lag_a": held(E["a"].shift(2), vis),
           "age": (end - held(e, vis)) / H, "count": vis.astype(float),
           "count_w": (vis - visible(E, end - 5 * H)).astype(float), "arrived": (vis > prev).astype(float),
           "new": (vis - prev).astype(float), "sum_a": sums(a, vis, prev), "sum_ab": sums(a * b, vis, prev),
           "known": (held(e, vis) - t) / H, "ff_b": held(E["b"].ffill(), vis),
           "rm_a": held(over_events(lambda x: rolling_mean(x, 3), a), vis),
           "open_a": held(a, vis_open), "open_new": (vis_open - prev_open).astype(float),
           "open_age": (t - held(e, vis_open)) / H, "open_sum": sums(b, vis_open, prev_open)}
    if period:
        first, latest = newest_period(E, "a") if len(E) else (np.zeros(0), np.zeros(0))
        out.update({"first": held(first, vis), "latest": held(latest, vis),
                    "ago1": held(periods_ago(E, "a", 1, "first"), vis),
                    "ago2_latest": held(periods_ago(E, "a", 2, "latest"), vis)})
    return out


BARS = [H, 15 * MIN, D]


def oracle_case(seed):
    rng = np.random.default_rng(seed)
    bar = BARS[seed % len(BARS)]
    t, x = random_rows(rng, bar, int(rng.integers(1, 120)))
    period = seed % 2 == 1
    ev = random_events(rng, t, bar, period=period)
    delay = ["0s", "5min", "1h"][seed % 3]
    return bar, t, x, ev, delay, {"0s": 0.0, "5min": 5 * MIN, "1h": H}[delay], period


class Oracle(unittest.TestCase):
    def test_every_accessor_equals_the_pandas_oracle(self):
        for seed in range(N_RANDOM):
            bar, t, x, ev, delay, delay_us, period = oracle_case(seed)
            sig = accessor_signal(bar, delay, period)
            got = quiet(sig.backtest, t=t, x=x, ev=ev)
            want = oracle(t, bar, ev, delay_us, period)
            for name in sig.output_names:
                with self.subTest(seed=seed, accessor=name):
                    self.assertTrue(same(got[name].to_numpy(), want[name]),
                                    f"{name}: {got[name].to_numpy()[:12]} != {want[name][:12]}")

    def test_the_oracle_cases_cover_the_edges(self):
        """Ties, events exactly on ends and starts, bursts, before the first row and after the last."""
        seen = set()
        for seed in range(N_RANDOM):
            bar, t, x, ev, delay, delay_us, period = oracle_case(seed)
            k = ev["known_at"].to_numpy(dtype=np.float64) + delay_us
            ends = set((t + bar).tolist())
            starts = set(t.tolist())
            seen.update(name for name, hit in (
                ("tie", len(k) != len(set(k.tolist()))), ("on_end", any(v in ends for v in k)),
                ("on_start", any(v in starts for v in k)), ("before", bool(len(k)) and k.min() < t[0]),
                ("after", bool(len(k)) and k.max() > t[-1] + bar),
                ("burst", (np.bincount(np.searchsorted(t + bar, k)) >= 3).any() if len(k) else False),
                ("nan", ev[["a", "b"]].isna().to_numpy().any())) if hit)
        self.assertEqual(seen, {"tie", "on_end", "on_start", "before", "after", "burst", "nan"})


# --- hand cases (§6) ---------------------------------------------------------------------------------------------
def hourly(n, start=T0):
    return start + H * np.arange(n)


@signal
def plain(t: Time, x: Ratio, ev: Events(rate=Ratio, bar="1h")) -> {"rate": Ratio, "lag": Ratio, "new": Ratio,
                                                                   "open": Ratio, "sum": Ratio}:
    return {"rate": ev.rate, "lag": lag(ev.rate, 1), "new": ev.new_count, "open": ev.at_open.rate,
            "sum": ev.new_sum(ev.rate)}


@signal
def daily_funding(t: Time, x: Ratio, f: Events(rate=Ratio, bar="1D")) -> {"new": Ratio, "lag1": Ratio, "lag2": Ratio,
                                                                          "sum": Ratio}:
    return {"new": f.new_count, "lag1": lag(f.rate, 1), "lag2": lag(f.rate, 2), "sum": f.new_sum(f.rate)}


class HandCases(unittest.TestCase):
    def test_an_event_on_a_bar_end_is_visible_and_one_microsecond_later_is_not(self):
        t = hourly(4)
        ev = pd.DataFrame({"known_at": [T0 + H, T0 + 2 * H + 1], "rate": [1.0, 2.0]})
        out = plain.backtest(t=t, x=np.zeros(4), ev=ev)
        self.assertTrue(same(out["rate"], [1.0, 1.0, 2.0, 2.0]))   # on row 0's end; 1 µs after row 1's end
        self.assertTrue(same(out["new"], [1.0, 0.0, 1.0, 0.0]))
        self.assertTrue(same(out["open"], [NAN, 1.0, 1.0, 2.0]))   # at_open: from the next bar's open

    def test_three_settlements_in_one_daily_bar(self):
        t = T0 + D * np.arange(3)
        ev = pd.DataFrame({"known_at": T0 + D + np.array([0.0, 8 * H, 16 * H]), "rate": [1.0, 2.0, 4.0]})
        out = daily_funding.backtest(t=t, x=np.zeros(3), f=ev)
        # the 00:00 settlement of day 1 is on day 0's end; 08:00 and 16:00 on day 1
        self.assertTrue(same(out["new"], [1.0, 2.0, 0.0]))
        self.assertTrue(same(out["lag1"], [NAN, 2.0, 2.0]))         # lag steps per event: three steps
        self.assertTrue(same(out["lag2"], [NAN, 1.0, 1.0]))
        self.assertTrue(same(out["sum"], [1.0, 6.0, NAN]))

    def test_a_report_after_the_close_on_a_session_bar(self):
        """Daily bars stamped at the session's open, `bar="session"`: a report at 16:05 New York is visible on
        the next session's row (and to `at_open` the row after), never on its own day."""
        @signal
        def pead(t: Time, close: Price, eps: Events(actual=Ratio, bar="session", calendar=weir.Calendar.session(
                "America/New_York", "09:30", "16:00"))) -> {"seen": Ratio, "open": Ratio}:
            return {"seen": eps.actual, "open": eps.at_open.actual}
        opens = pd.DatetimeIndex(["2024-03-04 09:30", "2024-03-05 09:30", "2024-03-06 09:30"],
                                 tz="America/New_York")
        ev = pd.DataFrame({"known_at": pd.DatetimeIndex(["2024-03-04 16:05", "2024-03-05 15:00"],
                                                        tz="America/New_York"), "actual": [1.0, 2.0]})
        out = pead.backtest(pd.DataFrame({"close": [1.0, 2.0, 3.0]}, index=opens.rename("t")), eps=ev)
        self.assertTrue(same(out["seen"], [NAN, 2.0, 2.0]))   # 16:05 after the 16:00 close: row 1; 15:00: row 1
        self.assertTrue(same(out["open"], [NAN, 1.0, 2.0]))   # known at row 1's open: only the 16:05 report

    def test_restamp_daily_moves_date_labels_to_session_opens(self):
        """`restamp_daily`: date-labelled daily bars stamped at their session's open, for `bar="session"`."""
        from weir.calendars import restamp_daily
        cal = weir.Calendar.session("America/New_York", "09:30", "16:00", early_closes={"2024-11-29": "13:00"})
        df = pd.DataFrame({"close": [1.0, 2.0]}, index=pd.DatetimeIndex(["2024-11-29", "2024-12-02"], name="t"))
        out = restamp_daily(df, cal)
        self.assertEqual(list(out.index), [pd.Timestamp("2024-11-29 14:30", tz="UTC"),
                                           pd.Timestamp("2024-12-02 14:30", tz="UTC")])
        with self.assertRaisesRegex(ValueError, "not a session"):
            restamp_daily(pd.DataFrame({"close": [1.0]}, index=pd.DatetimeIndex(["2024-11-30"])), cal)

        @signal
        def s(t: Time, close: Price, eps: Events(v=Ratio, bar="session", calendar=cal)) -> Ratio:
            return eps.v
        ev = pd.DataFrame({"known_at": pd.DatetimeIndex(["2024-11-29 13:30"], tz="America/New_York"), "v": [1.0]})
        self.assertTrue(same(s.backtest(out, eps=ev), [NAN, 1.0]))  # after the half day's 13:00 close

    def test_a_timeframe_reads_held_event_values(self):
        @signal
        def s(t: Time, x: Ratio, eps: Events(v=Ratio, bar="1h")) -> {"daily": Ratio, "close": Ratio}:
            day = timeframe("1D", bar="1h")
            return {"daily": rolling_mean(eps.v, 2, on=day), "close": day.last(x) + eps.v}
        t = hourly(72)
        ev = pd.DataFrame({"known_at": T0 + H * np.array([5.0, 30.0, 50.0]), "v": [1.0, 3.0, 5.0]})
        out = s.backtest(t=t, x=np.ones(72), eps=ev)
        daily = out["daily"].to_numpy()
        # once per day, on the row whose end closes it (rows 23, 47, 71), reading v then: 1, 3, 5
        self.assertTrue(np.isnan(daily[46]) and daily[47] == 2.0 and daily[70] == 2.0 and daily[71] == 4.0)

    def test_a_half_day_session_ends_at_its_early_close(self):
        cal = weir.Calendar.session("America/New_York", "09:30", "16:00", early_closes={"2024-11-29": "13:00"})

        @signal
        def s(t: Time, x: Ratio, ev: Events(v=Ratio, bar="session", calendar=cal)) -> Ratio:
            return ev.v
        idx = pd.DatetimeIndex(["2024-11-29 09:30", "2024-12-02 09:30"], tz="America/New_York").rename("t")
        ev = pd.DataFrame({"known_at": pd.DatetimeIndex(["2024-11-29 13:00", "2024-11-29 13:00:00.000001"],
                                                        tz="America/New_York"), "v": [1.0, 2.0]})
        out = s.backtest(pd.DataFrame({"x": [0.0, 0.0]}, index=idx), ev=ev)
        self.assertTrue(same(out, [1.0, 2.0]))  # 13:00 is on the half day's end; 1 µs later, the next session

    def test_session_rows_outside_a_session_or_two_in_one_are_errors(self):
        cal = weir.Calendar.session("America/New_York", "09:30", "16:00")

        @signal
        def s(t: Time, x: Ratio, ev: Events(v=Ratio, bar="session", calendar=cal)) -> Ratio:
            return ev.v
        ev = pd.DataFrame({"known_at": [T0], "v": [1.0]})
        night = pd.DatetimeIndex(["2024-03-04 00:00"], tz="America/New_York").rename("t")
        with self.assertRaisesRegex(ValueError, "outside every session"):
            s.backtest(pd.DataFrame({"x": [0.0]}, index=night), ev=ev)
        twice = pd.DatetimeIndex(["2024-03-04 09:30", "2024-03-04 12:00"], tz="America/New_York").rename("t")
        with self.assertRaisesRegex(ValueError, "same session"):
            s.backtest(pd.DataFrame({"x": [0.0, 0.0]}, index=twice), ev=ev)

    def test_dates_read_as_the_end_of_the_local_day_across_dst(self):
        """`dates="end", tz=...`: a date is visible from the first row whose end reaches the next local midnight,
        which is 04:00 UTC in summer and 05:00 UTC in winter."""
        @signal
        def s(t: Time, x: Ratio, ev: Events(v=Ratio, bar="1h", dates="end", tz="America/New_York")) -> Ratio:
            return ev.v
        for day, utc_end in (("2024-03-09", "2024-03-10 05:00"), ("2024-03-10", "2024-03-11 04:00"),
                             ("2024-11-02", "2024-11-03 04:00"), ("2024-11-03", "2024-11-04 05:00")):
            end = pd.Timestamp(utc_end).value // 1000
            t = end - H * np.arange(3, -3, -1)  # rows ending 2h before .. 3h after the local midnight
            t = t + 0.0
            ev = pd.DataFrame({"known_at": [pd.Timestamp(day).date()], "v": [7.0]})
            out = s.backtest(t=t - H, x=np.zeros(6), ev=ev)
            with self.subTest(day=day):
                # row i ends at t[i]; visible once its end reaches the local midnight
                self.assertTrue(same(out, np.where(t >= end, 7.0, NAN)))

    def test_a_date_without_dates_is_refused_and_so_are_midnights(self):
        dates = pd.DataFrame({"known_at": [pd.Timestamp("2024-01-02").date()], "rate": [1.0]})
        with self.assertRaisesRegex(ValueError, "holds dates, not times"):
            plain.backtest(t=hourly(3), x=np.zeros(3), ev=dates)
        days64 = {"known_at": np.array(["2024-01-02"], dtype="datetime64[D]"), "rate": np.array([1.0])}
        with self.assertRaisesRegex(ValueError, "holds dates, not times"):
            plain.backtest(t=hourly(3), x=np.zeros(3), ev=days64)
        midnights = pd.DataFrame({"known_at": pd.to_datetime(["2024-01-02", "2024-01-03"]), "rate": [1.0, 2.0]})
        with self.assertRaisesRegex(ValueError, "every one of its 2 times is at midnight"):  # LUC-134
            plain.backtest(t=hourly(3), x=np.zeros(3), ev=midnights)

    def test_a_revision_of_the_previous_quarter_after_the_new_one_is_out(self):
        @signal
        def s(t: Time, x: Ratio, eps: Events(actual=Ratio, bar="1h", period=True, vintage="pit")) -> {
                "first": Ratio, "latest": Ratio, "prev_first": Ratio, "prev_latest": Ratio, "raw": Ratio}:
            return {"first": eps.first(eps.actual), "latest": eps.latest(eps.actual),
                    "prev_first": eps.period_ago(eps.actual, 1), "prev_latest": eps.period_ago(eps.actual, 1, "latest"),
                    "raw": eps.actual}
        q1, q2 = T0 - 60 * D, T0 - 30 * D
        ev = pd.DataFrame({"known_at": T0 + H * np.array([0.5, 1.5, 2.5, 3.5]), "actual": [1.0, 2.0, 1.5, 2.5],
                           "period": [q1, q2, q1, q2]})
        out = s.backtest(t=hourly(5), x=np.zeros(5), eps=ev)
        self.assertTrue(same(out["first"], [1.0, 2.0, 2.0, 2.0, 2.0]))
        self.assertTrue(same(out["latest"], [1.0, 2.0, 2.0, 2.5, 2.5]))   # Q1's revision leaves the newest alone
        self.assertTrue(same(out["prev_first"], [NAN, 1.0, 1.0, 1.0, 1.0]))
        self.assertTrue(same(out["prev_latest"], [NAN, 1.0, 1.5, 1.5, 1.5]))
        self.assertTrue(same(out["raw"], [1.0, 2.0, 1.5, 2.5, 2.5]))      # the raw field is the latest event

    def test_revisions_must_not_go_down_within_a_period(self):
        @signal
        def s(t: Time, x: Ratio, eps: Events(actual=Ratio, bar="1h", period=True, revision=True,
                                             vintage="pit")) -> Ratio:
            return eps.latest(eps.actual)
        ev = pd.DataFrame({"known_at": T0 + H * np.array([0.5, 1.5]), "actual": [1.0, 2.0], "period": [T0, T0],
                           "revision": [1, 0]})
        with self.assertRaisesRegex(ValueError, "goes down within a period at row 1"):
            s.backtest(t=hourly(3), x=np.zeros(3), eps=ev)
        ok = s.backtest(t=hourly(3), x=np.zeros(3), eps=ev.assign(revision=[0, 1]))
        self.assertTrue(same(ok, [1.0, 2.0, 2.0]))

    def test_a_known_at_that_is_missing_or_before_its_period(self):
        bad = pd.DataFrame({"known_at": pd.to_datetime(["2024-01-01 00:30", None]), "rate": [1.0, 2.0]})
        with self.assertRaisesRegex(ValueError, "row 1"):
            plain.backtest(t=hourly(3), x=np.zeros(3), ev=bad)

        @signal
        def s(t: Time, x: Ratio, eps: Events(actual=Ratio, bar="1h", period=True, vintage="pit")) -> Ratio:
            return eps.actual
        early = pd.DataFrame({"known_at": [T0 + 0.5 * H], "actual": [1.0], "period": [T0 + 10 * D]})
        with self.assertWarnsRegex(WeirWarning, "W0918.*before their period ended"):
            s.backtest(t=hourly(3), x=np.zeros(3), eps=early)

    def test_nan_fields_are_data(self):
        """An event with a NaN field still counts, steps `lag`, and reads NaN; `ffill` on the event clock skips it."""
        @signal
        def s(t: Time, x: Ratio, ev: Events(v=Ratio, bar="1h")) -> {"v": Ratio, "n": Ratio, "lag": Ratio,
                                                                     "ff": Ratio}:
            return {"v": ev.v, "n": ev.count(), "lag": lag(ev.v, 1), "ff": ffill(ev.v)}
        ev = pd.DataFrame({"known_at": T0 + H * np.array([0.5, 1.5]), "v": [1.0, NAN]})
        out = s.backtest(t=hourly(3), x=np.zeros(3), ev=ev)
        self.assertTrue(same(out["v"], [1.0, NAN, NAN]))
        self.assertTrue(same(out["n"], [1.0, 2.0, 2.0]))
        self.assertTrue(same(out["lag"], [NAN, 1.0, 1.0]))
        self.assertTrue(same(out["ff"], [1.0, 1.0, 1.0]))

    def test_before_the_first_event(self):
        @signal
        def s(t: Time, x: Ratio, ev: Events(v=Ratio, bar="1h")) -> {"v": Ratio, "age": Duration, "n": Ratio,
                                                                     "arr": Bool, "new": Ratio}:
            return {"v": ev.v, "age": ev.age, "n": ev.count(), "arr": ev.arrived, "new": ev.new_count}
        out = s.backtest(t=hourly(2), x=np.zeros(2), ev=pd.DataFrame({"known_at": [T0 + 5 * H], "v": [1.0]}))
        self.assertTrue(same(out.to_numpy().T, [[NAN, NAN], [NAN, NAN], [0, 0], [0, 0], [0, 0]]))

    def test_a_missing_value_has_its_answer_before_the_first_event_too(self):
        """`fillna`, `isnan`, `either` and the like answer for a missing field on every row, not only once an event
        came: on both engines, live with a restart, inside bar-clock operators, and with an empty table."""
        E = Events(v=Ratio, bar="1h")

        @signal
        def s(t: Time, x: Ratio, ev: E):
            known = ~isnan(ev.v)
            return {"filled": fillna(ev.v, 7.0), "missing": isnan(ev.v), "either": either(ev.v > 0, isnan(ev.v)),
                    "picked": where(known, ev.v, -1.0), "lagged": fillna(lag(ev.v, 1), 9.0), "power": ev.v ** 0,
                    "mean": rolling_mean(fillna(ev.v, 0.0), 2, on="bar"), "open": fillna(ev.at_open.v, 3.0),
                    "sum": fillna(ev.new_sum(ev.v), 0.0), "plain": ev.v + 1.0,
                    "stateful": rolling_mean(fillna(ev.v, 0.0), 2, on=ev)}
        want = {"filled": [7, 7, 5, 7, 6], "missing": [1, 1, 0, 1, 0], "either": [1, 1, 1, 1, 1],
                "picked": [-1, -1, 5, -1, 6], "lagged": [9, 9, 9, 5, 9], "power": [1, 1, 1, 1, 1],
                "mean": [NAN, 0, 2.5, 2.5, 3], "open": [3, 3, 3, 5, 3], "sum": [0, 0, 5, 0, 6],
                "plain": [NAN, NAN, 6, NAN, 7], "stateful": [NAN, NAN, NAN, 2.5, 3]}
        ev = pd.DataFrame({"known_at": T0 + H * np.array([2.5, 3.5, 4.5]), "v": [5.0, NAN, 6.0]})
        for engine in ("python", "rust") if weir.engine() == "rust" else ("python",):
            out = s.backtest(t=hourly(5), x=np.zeros(5), ev=ev, engine=engine)
            for name, values in want.items():
                self.assertTrue(same(out[name], np.array(values, dtype=float)), (engine, name, list(out[name])))
            live, rows = s.live(engine=engine), []
            for i in range(5):
                if i >= 2:
                    live.event("ev", known_at=T0 + H * (i + 0.5), v=float(ev["v"][i - 2]))
                if i in (1, 3):
                    live = weir.load_state(s, live.state_bytes(), engine=engine)
                rows.append(live.update(t=T0 + i * H, x=0.0))
            for name in want:
                self.assertTrue(same([r[name] for r in rows], out[name]), (engine, name))
            none = s.backtest(t=hourly(3), x=np.zeros(3), ev=ev.iloc[:0], engine=engine)
            self.assertTrue(same(none["filled"], [7.0, 7.0, 7.0]) and same(none["missing"], [1.0, 1.0, 1.0]))

    def test_a_constant_condition_answers_for_a_missing_field(self):
        """`where` with a constant condition gives the branch it picks, whatever the other holds: an on/off flag."""
        E = Events(v=Ratio, bar="1h")
        ev = pd.DataFrame({"known_at": [T0 + 2.5 * H], "v": [5.0]})
        for engine in ("python", "rust") if weir.engine() == "rust" else ("python",):
            @signal
            def s(t: Time, x: Ratio, ev: E):
                return {"off": where(False, ev.v, 0.0), "on": where(True, ev.v, 0.0),
                        "inside": where(True, 2.0, ev.v) + 1.0, "field": where(ev.v > 0, 1.0, 0.0)}
            out = s.backtest(t=hourly(5), x=np.zeros(5), ev=ev, engine=engine)
            self.assertTrue(same(out["off"], [0.0] * 5))
            self.assertTrue(same(out["on"], [NAN, NAN, 5.0, 5.0, 5.0]))
            self.assertTrue(same(out["inside"], [3.0] * 5))
            self.assertTrue(same(out["field"], [NAN, NAN, 1.0, 1.0, 1.0]))  # a missing condition stays missing
            for use_ev, trades in ((False, 1), (True, 0)):
                @strategy(size=units(1))
                def flag(t: Time, open: Price, high: Price, low: Price, close: Price, ev: E):
                    return Orders(entry=where(where(use_ev, ev.v, 0.0) < 1.0, 1.0, 0.0), exit=close < 0)
                c = np.full(5, 100.0)
                res = quiet(flag.backtest, t=hourly(5), open=c, high=c, low=c, close=c, engine=engine,
                            ev=ev.assign(known_at=T0 + 50 * H))
                self.assertEqual(int(res.bars["entry_price"].notna().sum()), trades)

    def test_only_these_operations_answer_for_a_missing_value(self):
        """Every operation without memory, on every mix of missing and ordinary values: `isnan`, `x ** 0`, and
        `where` when its condition is known. A new one that does must be added to `_knows_missing`."""
        from itertools import product
        from weir import compiler
        values = [NAN, 0.0, -0.0, 1.0, -1.0, 2.0, math.inf, -math.inf]
        params = {"pow": [(0.0,), (1.0,), (2.0,), (-1.0,)], "round": [(0.0,), (2.0,)]}
        found = set()
        for op in sorted(compiler.STATELESS - {"const", "input"}):
            for p in params.get(op, [()]):
                fn = engine_py._node_fn(op, p)
                for args in product(values, repeat=compiler.ARITY[op]):
                    if any(x != x for x in args) and fn(*args) == fn(*args):
                        found.add((op, p))
                        if op == "where":
                            self.assertEqual(args[0], args[0])
        self.assertEqual(found, {("isnan", ()), ("pow", (0.0,)), ("where", ())})

    def test_a_long_expression_compiles(self):
        """5,000 steps, with and without `fillna`: the search for one doesn't recurse."""
        @signal
        def s(t: Time, x: Ratio, ev: Events(v=Ratio, bar="1h")):
            plain = filled = ev.v
            filled = fillna(filled, 0.0)
            for _ in range(5000):
                plain, filled = plain + 1.0, filled + 1.0
            return {"plain": plain, "filled": filled}
        ev = pd.DataFrame({"known_at": [T0 + 1.5 * H], "v": [5.0]})
        out = s.backtest(t=hourly(3), x=np.zeros(3), ev=ev)
        self.assertTrue(same(out["plain"], [NAN, 5005.0, 5005.0]))
        self.assertTrue(same(out["filled"], [5000.0, 5005.0, 5005.0]))

    def test_operations_with_memory_over_bars_start_on_the_first_bar(self):
        @signal
        def s(t: Time, x: Ratio, ev: Events(v=Ratio, bar="1h")):
            filled = fillna(ev.v, 1.0)
            return {"sum": cumsum(filled, on="bar"), "mean": rolling_mean(filled, 2, on="bar"),
                    "per_event": rolling_mean(filled, 1)}
        ev = pd.DataFrame({"known_at": [T0 + 2.5 * H], "v": [5.0]})
        for engine in ("python", "rust") if weir.engine() == "rust" else ("python",):
            out = s.backtest(t=hourly(5), x=np.zeros(5), ev=ev, engine=engine)
            self.assertTrue(same(out["sum"], [1.0, 2.0, 7.0, 12.0, 17.0]))
            self.assertTrue(same(out["mean"], [NAN, 1.0, 3.0, 5.0, 5.0]))
            self.assertTrue(same(out["per_event"], [NAN, NAN, 5.0, 5.0, 5.0]))  # it steps once per event

    def test_an_instrument_still_without_an_event_counts_in_a_cross_section(self):
        """B's first event comes three bars after A's: until then `fillna` gives B a value, so B is in the mean."""
        @signal
        def s(t: Time, x: Ratio, ev: Events(v=Ratio, bar="1h")):
            return {"filled": cs_mean(fillna(ev.v, 0.0)), "plain": cs_mean(ev.v)}
        t = pd.to_datetime(T0 + H * np.arange(5), unit="us", utc=True)
        data = pd.DataFrame({"x": 0.0}, index=pd.MultiIndex.from_product([t, ["A", "B"]]))
        ev = pd.DataFrame({"known_at": T0 + H * np.array([1.5, 4.5]), "instrument": ["A", "B"], "v": [4.0, 2.0]})
        for engine in ("python", "rust") if weir.engine() == "rust" else ("python",):
            out = s.backtest(data, ev=ev, engine=engine).xs("A", level=1)
            self.assertTrue(same(out["filled"], [0.0, 2.0, 2.0, 2.0, 3.0]))
            self.assertTrue(same(out["plain"], [NAN, 4.0, 4.0, 4.0, 3.0]))

    def test_a_condition_on_a_missing_field_does_not_block_trades(self):
        @strategy(size=units(1))
        def s(t: Time, open: Price, high: Price, low: Price, close: Price, ev: Events(v=Ratio, bar="1h")):
            return Orders(entry=where(fillna(ev.v, 0.0) < 1.0, 1.0, 0.0), exit=close < 0)
        c = np.full(5, 100.0)
        res = quiet(s.backtest, t=hourly(5), open=c, high=c, low=c, close=c,
                    ev=pd.DataFrame({"known_at": [T0 + 50 * H], "v": [2.0]}))
        self.assertEqual(int(res.bars["entry_price"].notna().sum()), 1)  # it never traded before

    def test_ties_keep_the_tables_order_or_seq(self):
        ev = pd.DataFrame({"known_at": [T0 + 0.5 * H] * 3, "rate": [1.0, 2.0, 3.0]})
        out = plain.backtest(t=hourly(2), x=np.zeros(2), ev=ev)
        self.assertTrue(same(out["rate"], [3.0, 3.0]))
        self.assertTrue(same(out["lag"], [2.0, 2.0]))
        out = plain.backtest(t=hourly(2), x=np.zeros(2), ev=ev.assign(seq=[2, 1, 0]))
        self.assertTrue(same(out["rate"], [1.0, 1.0]))
        self.assertTrue(same(out["lag"], [2.0, 2.0]))

    def test_delay_moves_visibility(self):
        @signal
        def s(t: Time, x: Ratio, ev: Events(v=Ratio, bar="1h", delay="1min")) -> {"v": Ratio, "k": Time}:
            return {"v": ev.v, "k": ev.known_at}
        ev = pd.DataFrame({"known_at": [T0 + H, T0 + H - MIN], "v": [1.0, 2.0]})
        out = s.backtest(t=hourly(3), x=np.zeros(3), ev=ev)
        self.assertTrue(same(out["v"], [2.0, 1.0, 1.0]))          # 01:00 + 1min is past row 0's end
        self.assertTrue(same(out["k"], [T0 + H, T0 + H + MIN, T0 + H + MIN]))

    def test_event_clock_ops_step_per_event(self):
        @signal
        def s(t: Time, x: Ratio, eps: Events(actual=Ratio, estimate=Ratio, bar="1h")) -> {"m": Ratio, "sc": Ratio,
                                                                                         "tw": Ratio}:
            surprise = eps.actual - eps.estimate
            run = scan(0.0, lambda p: p + surprise)
            return {"m": rolling_mean(surprise, 2), "sc": run, "tw": rolling_max(eps.actual, "2h")}
        ev = pd.DataFrame({"known_at": T0 + H * np.array([0.2, 0.4, 0.6, 3.0]), "actual": [1.0, 2.0, 4.0, 8.0],
                           "estimate": [0.0, 0.0, 0.0, 0.0]})
        out = s.backtest(t=hourly(4), x=np.zeros(4), eps=ev)
        self.assertTrue(same(out["m"], [3.0, 3.0, 6.0, 6.0]))
        self.assertTrue(same(out["sc"], [7.0, 7.0, 15.0, 15.0]))
        self.assertTrue(same(out["tw"], [4.0, 4.0, 8.0, 8.0]))   # a time window on the events' times

    def test_the_funding_charge_equals_margins_interim_funding_per_bar(self):
        """0022 §7.2: `fillna(new_sum(rate * mark), 0)` equals `weir.margin.funding_per_bar`, bit for bit."""
        @signal
        def charge(t: Time, x: Ratio, funding: Events(rate=Ratio, mark=Price, bar="1h")) -> Price:
            return fillna(funding.new_sum(funding.rate * funding.mark), 0.0)
        for seed in range(12):
            rng = np.random.default_rng(seed)
            t, x = random_rows(rng, H, 200)
            n = int(rng.integers(0, 60))
            known = T0 + rng.integers(-3, 210, n) * H + np.where(rng.random(n) < 0.3, rng.integers(0, 30_000, n), 0)
            ev = pd.DataFrame({"known_at": pd.to_datetime(known.astype(np.int64), unit="us"),
                               "rate": rng.integers(-40, 60, n) / 1e4, "mark": rng.integers(90_000, 110_000, n) / 7.0})
            ev.loc[rng.random(n) < 0.1, "rate"] = np.nan
            bars = pd.DataFrame({"x": x}, index=pd.to_datetime(t.astype(np.int64), unit="us").rename("t"))
            want = weir.margin.funding_per_bar(ev, bars, bar="1h").to_numpy()
            got = charge.backtest(bars, funding=ev).to_numpy()
            with self.subTest(seed=seed):
                self.assertTrue(same(got, want))


# --- the guarantees on random programs ----------------------------------------------------------------------------
def random_program(seed: int) -> Signal:
    """A random program over an event input: random event-clock programs (stateful ops, scans and time windows on
    the event clock) read on the bar clock, mixed with bar values, the bar-clock accessors, `at_open` (outputs
    `open*` read only `at_open` values and the bar), and the per-period accessors."""
    from test_guarantees import gen_num
    rng0 = random.Random(seed)
    bar = rng0.choice(BARS)
    period = rng0.random() < 0.4
    delay = rng0.choice(["0s", "0s", "7min", "1h"])

    def prog(t: Time, x: Ratio, ev: Events(a=Ratio, b=Ratio, bar=bar_name(bar), delay=delay, period=period,
                                           vintage="pit" if period else None)):
        rng = random.Random(seed * 1000 + attempt)
        ea = gen_num(rng, [ev.a, ev.b], rng.randint(1, 4), t)               # on the event clock
        eb = gen_num(rng, [ev.a, ev.b, ea], rng.randint(1, 3))
        oa = gen_num(rng, [ev.at_open.a, ev.at_open.b], rng.randint(1, 4), t)  # on at_open's clock

        def on(y, clock_of, fallback):  # a scan whose step reads only its state ticks on the bars: not an event value
            return y if wev.event_clock(y) == clock_of._clock else fallback
        ea, eb, oa = on(ea, ev, ev.a), on(eb, ev, ev.b), on(oa, ev.at_open, ev.at_open.a)
        out = {"ea": ea, "mix": ea * x + eb, "sum": ev.new_sum(eb), "age": ev.age / hours(1),
               "cnt": ev.count(rng.choice(["30min", "3h", "2d"])) + ev.count(),
               "bar": rolling_mean(ea, rng.randint(1, 4), on="bar") + where(ev.arrived, 1.0, 0.0),
               "open": oa + x, "open_n": ev.at_open.new_count + ev.at_open.new_sum(oa),
               "open_age": ev.at_open.age / hours(1)}
        if period:
            out["per"] = ev.first(ea) - ev.period_ago(ev.a, rng.randint(1, 3), rng.choice(["first", "latest"]))
            out["open_per"] = ev.at_open.latest(oa)
        return out

    for attempt in range(50):  # a scan whose step reads only its state is on the bars: mixed in a stateful op, W0211
        try:
            return Signal(prog, f"events_random_{seed}")
        except WeirError as e:
            if set(e.codes) != {"W0211"}:
                raise
    raise AssertionError("no random program compiled")


def program_bar(sig) -> float:
    return sig.ir.events[0].decl.bar


def program_delay(sig) -> float:
    return sig.ir.events[0].decl.delay


def random_case(seed):
    sig = random_program(seed)
    bar = program_bar(sig)
    rng = np.random.default_rng(seed + 1000)
    t, x = random_rows(rng, bar, int(rng.integers(2, 150)))
    ev = random_events(rng, t, bar, period=sig.ir.events[0].decl.period)
    return sig, t, x, ev


def run(sig, t, x, ev) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return mat(sig.backtest(t=t, x=x, ev=ev))


def run_rows(sig, t, x, ev) -> np.ndarray:
    """The row schedule: each row, the cursors take the visible events, then the row's nodes run."""
    prog = sig._program(None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        table = wev.prepare(sig.event_inputs[0][1], ev, single=True)
        return prog.feed_events([np.asarray(t, dtype=np.float64), np.asarray(x, dtype=np.float64)],
                                [("global", table)])


def effective(sig, ev) -> np.ndarray:
    return ev["known_at"].to_numpy(dtype=np.float64) + program_delay(sig)


class Guarantees(unittest.TestCase):
    def test_row_schedule_equals_column_schedule(self):
        for seed in range(N_RANDOM):
            sig, t, x, ev = random_case(seed)
            with self.subTest(seed=seed):
                self.assertTrue(same(run(sig, t, x, ev), run_rows(sig, t, x, ev)))

    def test_no_lookahead_on_events(self):
        """Changing an event's values, moving it later, or deleting it never changes an output at a row whose end
        is before its effective time, nor an `at_open` output at a row starting before it."""
        for seed in range(N_RANDOM):
            sig, t, x, ev = random_case(seed)
            if not len(ev):
                continue
            full = run(sig, t, x, ev)
            names = sig.output_names
            opens = [j for j, n in enumerate(names) if n.startswith("open")]
            rng = np.random.default_rng(seed)
            for trial in range(4):
                i = int(rng.integers(len(ev)))
                e = effective(sig, ev)[i]
                ev2 = ev.copy()
                if trial == 0:
                    ev2.loc[i, ["a", "b"]] = rng.integers(-9000, 9000, 2) / 256.0
                elif trial == 1:
                    ev2.loc[i, "known_at"] = int(ev2.loc[i, "known_at"]) + int(rng.integers(1, 5 * program_bar(sig)))
                elif trial == 2:  # delete it and every later event
                    ev2 = ev2[effective(sig, ev) < e].reset_index(drop=True)
                else:
                    ev2 = ev2.drop(index=i).reset_index(drop=True)
                out = run(sig, t, x, ev2)
                before = (t + program_bar(sig)) < e
                with self.subTest(seed=seed, trial=trial):
                    self.assertTrue(same(out[:, before], full[:, before]),
                                    f"an output at a row ending before e={e:.0f} changed")
                    early = t < e
                    self.assertTrue(same(out[opens][:, early], full[opens][:, early]),
                                    "an at_open output at a row starting before e changed")

    def test_prefixes_equal_the_full_backtest(self):
        """Rows [0, k] with the events published by row k's end equal the full backtest's first k + 1 rows."""
        for seed in range(N_RANDOM):
            sig, t, x, ev = random_case(seed)
            full = run(sig, t, x, ev)
            rng = random.Random(seed)
            for k in rng.sample(range(len(t)), min(3, len(t))):
                pub = ev[effective(sig, ev) <= t[k] + program_bar(sig)].reset_index(drop=True)
                with self.subTest(seed=seed, k=k):
                    self.assertTrue(same(run(sig, t[:k + 1], x[:k + 1], pub), full[:, :k + 1]))

    def test_generator_covers_the_event_clock(self):
        ops = set()
        for seed in range(N_RANDOM):
            sig = random_program(seed)
            for spec in sig.ir.events:
                ops.update(("event", n.op) for n in spec.nodes)
            ops.update(("ev", int(n.params[1]), int(n.params[4])) for n in sig.ir.nodes if n.op == "ev")
        for want in [("event", "lag"), ("event", "rmean"), ("event", "scan"), ("event", "tema"), ("event", "evper"),
                     ("event", "ema"), ("ev", 0, 0), ("ev", 0, 1), ("ev", 1, 0), ("ev", 1, 1), ("ev", 2, 0),
                     ("ev", 3, 0), ("ev", 4, 1), ("ev", 5, 0), ("ev", 5, 1)]:
            self.assertIn(want, ops)


# --- panels (D7) ---------------------------------------------------------------------------------------------------
def random_panel(seed, bar=H):
    """A long panel: instruments listing late and delisting early, with gaps; a bar-clock `x`."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 6))
    T = int(rng.integers(5, 80))
    keys, xs = [], []
    for j in range(n):
        a, b = sorted(int(v) for v in rng.integers(0, T + 1, 2))
        a = 0 if rng.random() < 0.3 else a
        b = T if rng.random() < 0.3 else max(b, a + 1)
        for i in range(a, min(b, T)):
            if i != a and rng.random() < 0.2:
                continue
            keys.append((T0 + i * bar, f"S{j}"))
            xs.append(float(rng.integers(-1000, 1000)) / 64.0)
    order = sorted(range(len(keys)), key=lambda k: keys[k][0])
    idx = pd.MultiIndex.from_tuples([(pd.Timestamp(int(keys[k][0]), unit="us"), keys[k][1]) for k in order],
                                    names=["t", "inst"])
    return pd.DataFrame({"x": [xs[k] for k in order]}, index=idx), [f"S{j}" for j in range(n)]


def panel_program(seed, scope):
    sig = random_program(seed)
    if scope == "instrument":
        return sig
    bar, period, delay = program_bar(sig), sig.ir.events[0].decl.period, sig.ir.events[0].decl.delay

    def prog(t: Time, x: Ratio, ev: Events(a=Ratio, b=Ratio, bar=bar_name(bar), delay=f"{int(delay)}us",
                                           period=period, vintage="pit" if period else None, scope="global")):
        return sig.fn(t, x, ev)
    return Signal(prog, f"events_global_{seed}")


def alone(sig, df, ev, name):
    """Instrument ``name`` run alone: its rows, and its events (all of a global table's)."""
    rows = df.xs(name, level=1)
    t = rows.index.to_numpy().astype("datetime64[us]").astype(np.int64).astype(np.float64)
    mine = ev if "instrument" not in ev else ev[ev["instrument"] == name].drop(columns="instrument")
    return run(sig, t, rows["x"].to_numpy(), mine.reset_index(drop=True))


class Panels(unittest.TestCase):
    def check(self, scope):
        for seed in range(max(4, N_RANDOM // 3)):
            sig = panel_program(seed, scope)
            bar = program_bar(sig)
            df, names = random_panel(seed + 7, bar)
            rng = np.random.default_rng(seed)
            t_all = df.index.get_level_values(0).to_numpy().astype("datetime64[us]").astype(np.int64).astype(float)
            grid = np.unique(t_all)
            ev = random_events(rng, grid, bar, period=sig.ir.events[0].decl.period)
            if scope == "instrument":
                ev["instrument"] = rng.choice(names, len(ev)) if len(ev) else []
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", WeirWarning)
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                out = sig.backtest(df, ev=ev)
            for name in names:
                if name not in df.index.get_level_values(1):
                    continue
                with self.subTest(seed=seed, instrument=name):
                    got = out.xs(name, level=1).to_numpy(dtype=np.float64).T
                    self.assertTrue(same(got, alone(sig, df, ev, name)))

    def test_each_instrument_steps_its_own_events(self):
        self.check("instrument")

    def test_a_global_table_is_one_state_read_by_every_lane(self):
        self.check("global")

    def test_a_listing_starts_with_its_history(self):
        """Events before an instrument's first row are all visible on that row, in order (D7)."""
        @signal
        def s(t: Time, x: Ratio, eps: Events(actual=Ratio, bar="1h")) -> {"l4": Ratio, "new": Ratio}:
            return {"l4": lag(eps.actual, 3), "new": eps.new_count}
        idx = pd.MultiIndex.from_tuples([(pd.Timestamp(int(T0 + i * H), unit="us"), n) for i, n in
                                         [(0, "A"), (1, "A"), (2, "A"), (2, "B"), (3, "A"), (3, "B")]],
                                        names=["t", "inst"])
        df = pd.DataFrame({"x": np.zeros(6)}, index=idx)
        ev = pd.DataFrame({"known_at": T0 + H * np.array([0.5, 0.6, 0.7, 0.8, 3.5]),
                           "actual": [1.0, 2.0, 3.0, 4.0, 5.0], "instrument": ["B", "B", "B", "B", "A"]})
        out = s.backtest(df, eps=ev)
        b = out.xs("B", level=1)
        self.assertTrue(same(b["new"], [4.0, 0.0]))
        self.assertTrue(same(b["l4"], [1.0, 1.0]))

    def test_a_global_table_on_a_panel_with_gaps(self):
        """A CPI print seen by every instrument at its own next row; `new_count` counts since each lane's last
        row, so an instrument absent when it came out sees it arrive on its next row."""
        @signal
        def s(t: Time, x: Ratio, cpi: Events(v=Ratio, bar="1h", scope="global")) -> {"v": Ratio, "new": Ratio,
                                                                                      "rank": Ratio}:
            return {"v": cpi.v, "new": cpi.new_count, "rank": cs_rank(x * cpi.v)}
        idx = pd.MultiIndex.from_tuples([(pd.Timestamp(int(T0 + i * H), unit="us"), n) for i, n in
                                         [(0, "A"), (0, "B"), (1, "A"), (2, "A"), (2, "B")]], names=["t", "inst"])
        df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=idx)
        cpi = pd.DataFrame({"known_at": [T0 + 1.5 * H], "v": [2.0]})
        out = s.backtest(df, cpi=cpi)
        self.assertTrue(same(out["v"], [NAN, NAN, 2.0, 2.0, 2.0]))
        self.assertTrue(same(out["new"], [0.0, 0.0, 1.0, 0.0, 1.0]))
        self.assertTrue(same(out["rank"], [NAN, NAN, 1.0, 1.0, 2.0]))

    def test_events_for_an_instrument_with_no_rows_warn(self):
        df, _ = random_panel(1)
        ev = pd.DataFrame({"known_at": [T0], "a": [1.0], "b": [1.0], "instrument": ["NOPE"]})
        with self.assertWarnsRegex(WeirWarning, "W0918.*NOPE"):
            quiet_except_w0918(random_program(0).backtest, df, ev=ev)

    def test_a_per_instrument_table_needs_instruments(self):
        df, _ = random_panel(1)
        with self.assertRaisesRegex(KeyError, "instrument"):
            quiet(random_program(0).backtest, df, ev=pd.DataFrame({"known_at": [T0], "a": [1.0], "b": [1.0]}))


def quiet_except_w0918(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return fn(*args, **kw)


# --- strategies (D9) -------------------------------------------------------------------------------------------
class Strategies(unittest.TestCase):
    def test_a_funding_filter(self):
        @strategy
        def hot(t: Time, open: Price, high: Price, low: Price, close: Price, funding: Events(rate=Ratio, bar="1h")):
            on = funding.rate >= 0.0001
            return Orders(entry=where(on, 1.0, 0.0), exit=~on)
        t = hourly(48)
        px = 100.0 + np.arange(48) % 7
        bars = pd.DataFrame({"open": px, "high": px + 1, "low": px - 1, "close": px},
                            index=pd.to_datetime(t.astype(np.int64), unit="us").rename("t"))
        ev = pd.DataFrame({"known_at": pd.to_datetime((T0 + 8 * H * np.arange(6)).astype(np.int64), unit="us"),
                           "rate": [0.0002, 0.0, 0.0003, 0.0003, -0.0001, 0.0002]})
        res = hot.backtest(bars, funding=ev)
        self.assertGreater(len(res.trades), 0)
        # the first entry: decided on row 0 (the 00:00 settlement is on row 0's start, so visible), filled at row 1
        self.assertEqual(int(res.trades["entry_bar"].iloc[0]), 1)
        self.assertFalse(res.restated)

    def test_market_on_close_reads_only_at_open_values(self):
        def rules(t: Time, open: Price, high: Price, low: Price, close: Price, eps: Events(v=Ratio, bar="1h")):
            return Orders(entry=1.0, exit_on_close=eps.arrived)
        with self.assertRaises(WeirError) as cm:
            weir.Strategy(rules, "moc")
        self.assertEqual(cm.exception.codes, ["W0106"])
        self.assertIn("eps.at_open.arrived", str(cm.exception))

        def field(t: Time, open: Price, high: Price, low: Price, close: Price, eps: Events(v=Ratio, bar="1h")):
            return Orders(entry=1.0, exit_on_close=lag(eps.v, 1) > 0.0)
        with self.assertRaises(WeirError) as cm:
            weir.Strategy(field, "moc")
        self.assertEqual(cm.exception.codes, ["W0106"])

        def fine(t: Time, open: Price, high: Price, low: Price, close: Price, eps: Events(v=Ratio, bar="1h")):
            return Orders(entry=1.0, exit_on_close=eps.at_open.arrived | (eps.at_open.v > 0.0)
                          | (lag(eps.v, 1, on="bar") > 0.0))
        weir.Strategy(fine, "moc")


    def test_a_portfolio_reads_event_values(self):
        from weir import Weights, portfolio

        @portfolio
        def fresh(t: Time, open: Price, close: Price, eps: Events(v=Ratio, bar="1h")) -> Weights:
            w = where(eps.age < hours(3), 1.0, 0.0)
            return Weights(w / weir.maximum(weir.cs_sum(w), 1.0))
        idx = pd.MultiIndex.from_tuples([(pd.Timestamp(int(T0 + i * H), unit="us"), n) for i in range(6)
                                         for n in ("A", "B")], names=["t", "inst"])
        px = 100.0 + np.arange(12)
        df = pd.DataFrame({"open": px, "close": px}, index=idx)
        ev = pd.DataFrame({"known_at": [T0 + 0.5 * H, T0 + 2.5 * H], "v": [1.0, 2.0], "instrument": ["A", "B"]})
        res = fresh.backtest(df, eps=ev)
        weights = res.bars["weight"].unstack().to_numpy() if "weight" in res.bars else None
        self.assertIsNotNone(weights)
        one = fresh.backtest(df.xs("A", level=1), eps=ev[ev.instrument == "A"].drop(columns="instrument"))
        self.assertGreater(len(one.bars), 0)


# --- diagnostics (§3.7) -----------------------------------------------------------------------------------------
class Diagnostics(unittest.TestCase):
    def test_mixed_clocks_offer_on_eps(self):
        def prog(t: Time, close: Price, eps: Events(actual=Price, bar="1D")):
            return rolling_mean(eps.actual - close, 4)
        with self.assertRaises(WeirError) as cm:
            Signal(prog)
        self.assertEqual(cm.exception.codes, ["W0211"])
        self.assertIn("on=eps", str(cm.exception))

    def test_an_event_clock_op_reading_a_price_is_w0224(self):
        def prog(t: Time, close: Price, eps: Events(actual=Price, bar="1D")):
            return rolling_mean(eps.actual / close, 4, on=eps)
        self.assertEqual(codes(prog), ["W0224"])

        def new_sum(t: Time, close: Price, eps: Events(actual=Price, bar="1D")):
            return eps.new_sum(eps.actual / close)
        self.assertEqual(codes(new_sum), ["W0224"])

        def other(t: Time, close: Price, eps: Events(actual=Price, bar="1D")):
            return eps.first(eps.at_open.actual)
        self.assertEqual(codes(other), ["W0225"])  # no period: W0225 first

    def test_on_bar_and_on_eps(self):
        def prog(t: Time, close: Price, eps: Events(actual=Price, bar="1D")) -> {"bar": Price, "ev": Price}:
            return {"bar": rolling_mean(eps.actual, 2, on="bar"), "ev": rolling_mean(eps.actual, 2, on=eps)}
        sig = Signal(prog)
        ev = pd.DataFrame({"known_at": T0 + D * np.array([0.5, 0.6]), "actual": [1.0, 3.0]})
        out = sig.backtest(t=T0 + D * np.arange(3), close=np.ones(3), eps=ev)
        self.assertTrue(same(out["ev"], [2.0, 2.0, 2.0]))
        self.assertTrue(same(out["bar"], [NAN, 3.0, 3.0]))

    def test_declarations(self):
        def no_bar(t: Time, eps: Events(actual=Price)):
            return eps.actual
        self.assertEqual(codes(no_bar), ["W0222"])

        def no_time(close: Price, eps: Events(actual=Price, bar="1h")):
            return eps.actual
        self.assertEqual(codes(no_time), ["W0222"])

        def two_times(t: Time, u: Time, eps: Events(actual=Price, bar="1h")):
            return eps.actual
        self.assertEqual(codes(two_times), ["W0207"])

        def named(t: Time, u: Time, eps: Events(actual=Price, bar="1h", t="u")):
            return eps.actual
        self.assertEqual(codes(named), [])

        def tf_bar(t: Time, x: Ratio, eps: Events(actual=Ratio, bar="1h")):
            day = timeframe("1D", bar="15min")
            return eps.actual + day.last(x)
        self.assertEqual(codes(tf_bar), ["W0222"])

        def tf_same(t: Time, x: Ratio, eps: Events(actual=Ratio, bar="15min")):
            day = timeframe("1D", bar="15min")
            return eps.actual + day.last(x)
        self.assertEqual(codes(tf_same), [])

        def no_vintage(t: Time, eps: Events(actual=Price, bar="1h", period=True)):
            return eps.actual
        self.assertEqual(codes(no_vintage), ["W0223"])

        def no_period(t: Time, eps: Events(actual=Price, bar="1h")):
            return eps.first(eps.actual)
        self.assertEqual(codes(no_period), ["W0225"])

        def restated_first(t: Time, eps: Events(actual=Price, bar="1h", period=True, vintage="restated")):
            return eps.latest(eps.actual)
        self.assertEqual(codes(restated_first, restated="allow"), ["W0225"])

        def session_no_calendar(t: Time, eps: Events(actual=Price, bar="session")):
            return eps.actual
        self.assertEqual(codes(session_no_calendar), ["W0222"])

        def reserved(t: Time, eps: Events(count=Price, bar="1h")):
            return eps.age
        self.assertEqual(codes(reserved), ["W0222"])

        def dates_no_tz(t: Time, eps: Events(v=Ratio, bar="1h", dates="end")):
            return eps.v
        self.assertEqual(codes(dates_no_tz), ["W0222"])

    def test_every_invalid_declaration_is_w0222_and_says_why(self):
        ok = {"actual": Price, "bar": "1h"}
        cases = [
            ({"bar": "1h"}, "event input `eps` declares no fields"),
            ({"count": Price, "bar": "1h"}, "event field `count` of `eps` has a reserved name"),
            ({"actual": 42, "bar": "1h"}, "event field `actual` of `eps` has no unit"),
            ({"actual": Price}, "event input `eps` needs `bar=`, the base bar length"),
            ({"actual": Price, "bar": 3600}, "`bar=` of `eps` must be a duration or \"session\", found 3600"),
            ({"actual": Price, "bar": "session"}, "`bar=\"session\"` of `eps` needs `calendar=`"),
            ({"actual": Price, "bar": "session", "calendar": "24/7"},
             "`calendar=` of `eps`: a session calendar is needed: \"24/7\" has no sessions"),
            (dict(ok, calendar="XNYS"), "`calendar=` of `eps` needs `bar=\"session\"`"),
            (dict(ok, delay=5), "`delay=` of `eps` must be a duration, found 5"),
            (dict(ok, scope="panel"), "`scope=` of `eps` must be \"instrument\" or \"global\", found 'panel'"),
            (dict(ok, revision=True), "`revision=True` of `eps` needs `period=True`"),
            (dict(ok, dates="start", tz="UTC"), "`dates=` of `eps` must be \"end\", found 'start'"),
            (dict(ok, tz="UTC"), "`dates=` of `eps` must be \"end\", found None"),
            (dict(ok, dates="end"), "`dates=\"end\"` of `eps` needs `tz=`, a time zone"),
            (dict(ok, dates="end", tz="Mars/Olympus"), "`tz=` of `eps`: "),
            (dict(ok, real_midnights="yes"), "`real_midnights=` of `eps` must be True or False, found 'yes'"),
            (dict(ok, dates="end", tz="UTC", real_midnights=True),
             "`eps` declares both `dates=\"end\"` and `real_midnights=True`"),
            (dict(ok, t="close"), "`t=` of `eps` must name the signal's `Time` input, found 'close'"),
        ]
        for kw, message in cases:
            with self.subTest(message):
                def prog(t: Time, close: Price, eps: Events(**kw)):
                    return close
                with self.assertRaises(WeirError) as cm:
                    Signal(prog)
                self.assertEqual(cm.exception.codes, ["W0222"])  # that one and nothing else
                self.assertIn(message, str(cm.exception))

        def no_time(close: Price, eps: Events(**ok)):
            return close

        def two_bars(t: Time, a: Events(x=Ratio, bar="1h"), b: Events(x=Ratio, bar="15min")):
            return a.x + b.x
        for prog, message in ((no_time, "`eps` is an event input, but the signal has no `Time` input"),
                              (two_bars, "`a` declares `bar=` 1h but `b` declares 15min")):
            with self.subTest(message):
                with self.assertRaises(WeirError) as cm:
                    Signal(prog)
                self.assertEqual(cm.exception.codes, ["W0222"])
                self.assertIn(message, str(cm.exception))

    def test_restated_values_are_tainted_through_every_op(self):
        from test_guarantees import gen_num

        def make(seed):
            def prog(t: Time, x: Ratio, eps: Events(a=Ratio, b=Ratio, bar="1h", period=True, vintage="restated")):
                rng = random.Random(seed)
                y = gen_num(rng, [eps.a, eps.b], rng.randint(1, 5), t)
                return {"y": y + 0.0 * x, "held": rolling_mean(y, 2, on="bar"), "sum": eps.new_sum(eps.a)}
            return prog
        for seed in range(40):
            with self.subTest(seed=seed):
                self.assertEqual(set(codes(make(seed))), {"W0220"})

    def test_restated_allowed_is_marked_and_never_saved(self):
        def prog(t: Time, x: Ratio, eps: Events(a=Ratio, bar="1h", period=True, vintage="restated")) -> Ratio:
            return eps.a + x
        sig = Signal(prog, restated="allow")
        self.assertTrue(sig.restated)
        out = sig.backtest(pd.DataFrame({"x": [1.0]}, index=pd.to_datetime([int(T0)], unit="us").rename("t")),
                           eps=pd.DataFrame({"known_at": [T0], "a": [1.0], "period": [T0 - D]}))
        self.assertTrue(out.attrs.get("restated"))
        self.assertIn("restated", sig.explain())
        with self.assertRaises(WeirError) as cm:
            sig.saved_ir()
        self.assertEqual(cm.exception.codes, ["W0221"])
        # age and counts are not restated: only the values are
        def timing(t: Time, x: Ratio, eps: Events(a=Ratio, bar="1h", vintage="restated")) -> Ratio:
            return eps.count() + eps.age / hours(1)
        self.assertEqual(codes(timing), [])

    def test_a_restated_strategy_says_so(self):
        def rules(t: Time, open: Price, high: Price, low: Price, close: Price,
                  eps: Events(v=Ratio, bar="1h", vintage="restated")):
            return Orders(entry=where(eps.v > 0.0, 1.0, 0.0))
        with self.assertRaises(WeirError) as cm:
            weir.Strategy(rules, "r")
        self.assertEqual(cm.exception.codes, ["W0220"])
        s = weir.Strategy(rules, "r", restated="allow")
        t = hourly(4)
        bars = pd.DataFrame({"open": [1.0] * 4, "high": [1.0] * 4, "low": [1.0] * 4, "close": [1.0] * 4},
                            index=pd.to_datetime(t.astype(np.int64), unit="us").rename("t"))
        res = s.backtest(bars, eps=pd.DataFrame({"known_at": [T0], "v": [1.0]}))
        self.assertTrue(res.restated)
        self.assertEqual(list(res.stats())[0], "note")
        with self.assertRaises(WeirError) as cm:
            s.saved_ir()
        self.assertEqual(cm.exception.codes, ["W0221"])

    def test_missing_table_and_columns(self):
        with self.assertRaisesRegex(KeyError, "pass its table"):
            plain.backtest(t=hourly(2), x=np.zeros(2))
        with self.assertRaisesRegex(KeyError, "`rate` column"):
            plain.backtest(t=hourly(2), x=np.zeros(2), ev=pd.DataFrame({"known_at": [T0]}))
        with self.assertRaisesRegex(KeyError, "known_at"):
            plain.backtest(t=hourly(2), x=np.zeros(2), ev=pd.DataFrame({"rate": [1.0]}))
        with self.assertRaisesRegex(ValueError, "closer than the event input"):
            plain.backtest(t=T0 + 30 * MIN * np.arange(3), x=np.zeros(3), ev=pd.DataFrame({"known_at": [T0],
                                                                                          "rate": [1.0]}))
        with self.assertRaisesRegex(ValueError, "2 instruments"):
            plain.backtest(t=hourly(2), x=np.zeros(2), ev=pd.DataFrame({"known_at": [T0, T0], "rate": [1.0, 1.0],
                                                                        "instrument": ["A", "B"]}))

    def test_tables_in_every_frame_library(self):
        ev = pd.DataFrame({"known_at": pd.to_datetime([int(T0 + 0.5 * H)], unit="us"), "rate": [3.0]})
        want = plain.backtest(t=hourly(2), x=np.zeros(2), ev=ev)
        indexed = ev.set_index("known_at")
        self.assertTrue(same(mat(plain.backtest(t=hourly(2), x=np.zeros(2), ev=indexed)), mat(want)))
        as_dict = {"known_at": ev["known_at"].to_numpy(), "rate": ev["rate"].to_numpy()}
        self.assertTrue(same(mat(plain.backtest(t=hourly(2), x=np.zeros(2), ev=as_dict)), mat(want)))
        try:
            import polars as pl
        except ImportError:
            pl = None
        if pl is not None:
            got = plain.backtest(t=hourly(2), x=np.zeros(2), ev=pl.from_pandas(ev))
            self.assertTrue(same(mat(got), mat(want)))
        try:
            import pyarrow as pa
        except ImportError:
            pa = None
        if pa is not None:
            got = plain.backtest(t=hourly(2), x=np.zeros(2), ev=pa.Table.from_pandas(ev))
            self.assertTrue(same(mat(got), mat(want)))

    def test_category_bool_time_and_ticked_fields(self):
        @signal
        def s(t: Time, x: Ratio, ev: Events(sector=Category, flag=Bool, ex=Time, px=Price(tick="0.25"),
                                            bar="1h")) -> {"same": Bool, "flag": Bool, "wait": Duration, "px": Price}:
            return {"same": ev.sector == ev.sector, "flag": ev.flag, "wait": ev.ex - ev.known_at,
                    "px": weir.as_float(ev.px)}
        ev = pd.DataFrame({"known_at": T0 + H * np.array([0.5, 0.6]), "sector": ["tech", "tech"],
                           "flag": [True, False], "ex": pd.to_datetime([int(T0 + 5 * H), int(T0 + 6 * H)], unit="us"),
                           "px": [1.25, 1.5]})
        out = s.backtest(t=hourly(2), x=np.zeros(2), ev=ev)
        self.assertTrue(same(out["same"], [1.0, 1.0]))
        self.assertTrue(same(out["flag"], [0.0, 0.0]))
        self.assertTrue(same(out["wait"], [5.4 * H, 5.4 * H]))
        self.assertTrue(same(out["px"], [1.5, 1.5]))


class ReviewFixes(unittest.TestCase):
    """The first review of #142."""

    def test_a_sweep_refuses_event_inputs_up_front(self):
        for errors in ("raise", "record"):
            for engine in (None, "python"):
                with self.subTest(errors=errors, engine=engine):
                    with self.assertRaises(WeirError) as cm:
                        weir.sweep(_sweep_factory, pd.DataFrame({"x": np.zeros(3)}, index=pd.to_datetime(
                            hourly(3).astype(np.int64), unit="us")), grid={"n": [1, 2]}, score=lambda v: v,
                            engine=engine, errors=errors, workers=1)
                    self.assertEqual(cm.exception.codes, ["W0501"])
                    self.assertIn("doesn't take event inputs yet", str(cm.exception))

    def test_a_number_as_delay_is_w0222(self):
        def prog(t: Time, x: Ratio, ev: Events(v=Ratio, bar="1h", delay=-7_200_000_000)) -> Ratio:
            return ev.v
        self.assertEqual(codes(prog), ["W0222"])

    def test_a_period_of_date_objects(self):
        @signal
        def s(t: Time, x: Ratio, eps: Events(a=Ratio, bar="1h", period=True, vintage="pit")) -> Ratio:
            return eps.period_ago(eps.a, 1)
        import datetime as dt
        known = T0 + H * np.array([0.5, 1.5])
        objs = pd.DataFrame({"known_at": known, "a": [1.0, 2.0], "period": [dt.date(2023, 9, 30), dt.date(2023, 12, 31)]})
        days = {"known_at": known, "a": np.array([1.0, 2.0]),
                "period": np.array(["2023-09-30", "2023-12-31"], dtype="datetime64[D]")}
        want = s.backtest(t=hourly(3), x=np.zeros(3), eps=days)
        self.assertTrue(same(s.backtest(t=hourly(3), x=np.zeros(3), eps=objs), want))
        self.assertTrue(same(want, [NAN, 1.0, 1.0]))

    def test_category_codes_follow_event_order(self):
        """Labels are numbered in order of first appearance among the sorted events, so a prefix of the events
        keeps its codes: a later label that sorts earlier changes nothing before it. Returning those numbers is
        refused, as a column's are; codes come out as given."""
        @signal
        def s(t: Time, x: Ratio, ev: Events(c=Category, bar="1h")) -> Category:
            return ev.c
        ev = pd.DataFrame({"known_at": [T0 + 2.5 * H, T0 + 0.5 * H], "c": ["a", "b"]})
        prefix = weir.events.prepare(s.event_inputs[0][1], ev.iloc[[1]], single=True)
        table = weir.events.prepare(s.event_inputs[0][1], ev, single=True)
        self.assertEqual((table.columns[0], prefix.columns[0]), ([0.0, 1.0], [0.0]))
        with self.assertRaisesRegex(ValueError, "Category input `c` of `ev` holds labels such as 'b'"):
            s.backtest(t=hourly(4), x=np.zeros(4), ev=ev)
        ev = ev.assign(c=[1, 0])
        full = s.backtest(t=hourly(4), x=np.zeros(4), ev=ev)
        self.assertTrue(same(full, [0.0, 0.0, 1.0, 1.0]))
        self.assertTrue(same(s.backtest(t=hourly(1), x=np.zeros(1), ev=ev.iloc[[1]]), full[:1]))

    def test_restated_help_names_the_decorator_and_portfolios_allow_it(self):
        from weir import Weights, portfolio

        def weights(t: Time, open: Price, close: Price, eps: Events(v=Ratio, bar="1h", vintage="restated")):
            return Weights(where(eps.v > 0.0, 1.0, 0.0))
        with self.assertRaises(WeirError) as cm:
            portfolio(weights)
        self.assertEqual(cm.exception.codes, ["W0220"])
        self.assertIn('@portfolio(..., restated="allow")', str(cm.exception))
        pf = portfolio(weights, restated="allow")
        self.assertTrue(pf.restated)

        def rules(t: Time, open: Price, high: Price, low: Price, close: Price,
                  eps: Events(v=Ratio, bar="1h", vintage="restated")):
            return Orders(entry=where(eps.v > 0.0, 1.0, 0.0))
        with self.assertRaises(WeirError) as cm:
            weir.Strategy(rules, "r")
        self.assertIn('@strategy(..., restated="allow")', str(cm.exception))

    def test_explanations_mention_event_inputs(self):
        self.assertIn("event input", weir.explain_error("W0501"))
        self.assertIn("event input", weir.explain_error("W0404"))

    def test_restamp_daily_edges(self):
        from weir.calendars import restamp_daily
        cal = weir.Calendar.session("America/New_York", "09:30", "16:00")
        empty = restamp_daily(pd.DataFrame({"c": []}, index=pd.DatetimeIndex([])), cal)
        self.assertEqual(str(empty.index.tz), "UTC")
        with self.assertRaisesRegex(ValueError, "missing"):
            restamp_daily(pd.DataFrame({"c": [1.0, 2.0]}, index=pd.DatetimeIndex(["2024-03-04", None])), cal)


def _sweep_factory(n):
    def prog(t: Time, x: Ratio, ev: Events(v=Ratio, bar="1h")) -> Ratio:
        return lag(ev.v, n) + x
    return Signal(prog, f"sweep_{n}")


# --- routing (W0503's pattern) ------------------------------------------------------------------------------------
class Routing(unittest.TestCase):
    def test_both_engines_since_phase_3(self):
        """Phase 3: `engine="auto"` runs event programs on Rust, `save()` writes IR 17, and snapshots name the saved
        text's fingerprint, as every saved program's do (test_events_rust.py covers the engines)."""
        ev = pd.DataFrame({"known_at": [T0], "rate": [1.0]})
        auto = plain.backtest(t=hourly(2), x=np.zeros(2), ev=ev)
        py = plain.backtest(t=hourly(2), x=np.zeros(2), ev=ev, engine="python")
        self.assertTrue(same(mat(auto), mat(py)))
        if weir.engine() == "rust":
            rust = plain.backtest(t=hourly(2), x=np.zeros(2), ev=ev, engine="rust")
            self.assertTrue(same(mat(rust), mat(py)))
        self.assertTrue(plain.saved_ir().startswith("weir-ir 17\n"))
        self.assertTrue(plain.ir.to_text().startswith("weir-ir 17\n"))
        from weir.snapshot import fingerprint
        self.assertEqual(plain.program_text(), plain.saved_ir())
        self.assertEqual(fingerprint(plain.program_text()), fingerprint(plain.saved_ir()))
        plain.live()
        plain.live(universe=["A"])

    def test_explain_names_the_event_program(self):
        text = accessor_signal(H, "5min", True).explain()
        self.assertIn("events ev (a: ratio, b: ratio; bar 1h, delay 5min, per instrument, period, pit)", text)
        self.assertIn("ev[ev.at_open]", text)
        self.assertIn("period_ago(", text)

    def test_a_signal_with_events_inside_another_is_refused(self):
        def outer(t: Time, x: Ratio):
            return plain(t, x)
        self.assertEqual(codes(outer), ["W0404"])


# --- planted bugs, each caught by the test meant to catch it ------------------------------------------------------
class PlantedBugs(unittest.TestCase):
    """Planted in the Python reference engine; each makes the check that should catch it fail."""

    def setUp(self):
        python_engine(self)

    def caught(self, check) -> bool:
        try:
            check()
        except AssertionError:
            return True
        return False

    def oracle_holds(self, seeds=range(12)):
        for seed in seeds:
            bar, t, x, ev, delay, delay_us, period = oracle_case(seed)
            sig = accessor_signal(bar, delay, period)
            got = quiet(sig.backtest, t=t, x=x, ev=ev)
            want = oracle(t, bar, ev, delay_us, period)
            for name in sig.output_names:
                assert same(got[name].to_numpy(), want[name]), name

    def causality_holds(self, seeds=range(20)):
        g = Guarantees()
        for seed in seeds:
            sig, t, x, ev = random_case(seed)
            if not len(ev):
                continue
            full = run(sig, t, x, ev)
            for i in range(min(len(ev), 6)):
                e = effective(sig, ev)[i]
                ev2 = ev.copy()
                ev2.loc[i, ["a", "b"]] = [123.0, 7.0]
                out = run(sig, t, x, ev2)
                before = (t + program_bar(sig)) < e
                assert same(out[:, before], full[:, before])
        del g

    def test_visibility_one_bar_early_breaks_causality(self):
        real = wev.horizons
        with mock.patch.object(engine_py, "_lane_horizons",
                               lambda decl, t, labels=None: real(decl, t, "t", labels) + decl.bar):
            self.assertTrue(self.caught(self.causality_holds))
        self.causality_holds()

    def test_visibility_one_bar_late_fails_the_oracle_only(self):
        real = wev.horizons
        with mock.patch.object(engine_py, "_lane_horizons",
                               lambda decl, t, labels=None: real(decl, t, "t", labels) - decl.bar):
            self.assertTrue(self.caught(self.oracle_holds))
            self.causality_holds()  # one bar late is causal: only the oracle sees it
        self.oracle_holds()

    def test_two_events_in_one_bar_counted_once(self):
        real_reads = engine_py.EventReads.column

        def once(self, params):
            if int(params[1]) == 4:  # new_count reports at most one
                return [min(v, 1.0) for v in real_reads(self, params)]
            return real_reads(self, params)
        with mock.patch.object(engine_py.EventReads, "column", once):
            self.assertTrue(self.caught(self.oracle_holds))
        self.oracle_holds()

    def test_new_sum_in_another_order(self):
        real = engine_py._new_sum

        def backwards(col, lo, hi):
            return real(list(reversed(col[lo:hi])), 0, hi - lo)

        def check():
            # an order-sensitive sum (Neumaier's is exact in either order almost always): an overflow that the
            # other order cancels first
            @signal
            def s(t: Time, x: Ratio, ev: Events(v=Ratio, bar="1D")) -> Ratio:
                return ev.new_sum(ev.v)
            vals = [5.0, -1e308, 1e308, 1e308]
            ev = pd.DataFrame({"known_at": T0 + np.arange(len(vals)) * MIN, "v": vals})
            got = s.backtest(t=T0 + D * np.arange(1), x=np.zeros(1), ev=ev)
            assert same(got, [neumaier(vals)]), (got, neumaier(vals))
            assert neumaier(vals) != neumaier(vals[::-1])
        with mock.patch.object(engine_py, "_new_sum", backwards):
            self.assertTrue(self.caught(check))
        check()

    def test_the_period_join_breaks_causality(self):
        """Visibility on `period` instead of `known_at` (the leak this design makes impossible to write): planted
        by sorting and joining on the period column."""
        real = wev.prepare

        def by_period(decl, table, *, single):
            tb = real(decl, table, single=single)
            if decl.period:
                p = np.asarray(tb.columns[-1], dtype=np.float64)
                order = np.argsort(p, kind="stable")
                tb = tb.subset(order)
                tb.e = p[order]
            return tb

        def check():
            for seed in range(30):
                sig, t, x, ev = random_case(seed)
                if not sig.ir.events[0].decl.period or not len(ev):
                    continue
                full = run(sig, t, x, ev)
                for i in range(min(len(ev), 5)):
                    e = effective(sig, ev)[i]
                    ev2 = ev.copy()
                    ev2.loc[i, ["a", "b"]] = [99.0, 5.0]
                    out = run(sig, t, x, ev2)
                    before = (t + program_bar(sig)) < e
                    assert same(out[:, before], full[:, before])
        with mock.patch.object(wev, "prepare", by_period):
            self.assertTrue(self.caught(check))
        check()


# --- compatibility --------------------------------------------------------------------------------------------------
class Compatibility(unittest.TestCase):
    def test_programs_without_events_are_unchanged(self):
        """Every digest recorded on main before LUC-112 (``events_compat.py``): IR texts, fingerprints, outputs,
        trades and snapshots of programs without event inputs."""
        import calendar_fields_compat
        import events_compat
        with open(os.path.join(HERE, "fixtures", "events_compat.json")) as f:
            fixture = json.load(f)
        now = events_compat.digests()
        self.assertEqual(sorted(set(fixture) - set(now)), [])
        for name, d in fixture.items():
            for key, value in d.items():
                if key.endswith("_rust") and weir.engine() != "rust":
                    continue
                with self.subTest(case=name, key=key):
                    if calendar_fields_compat.newly_saved(self, name, key, value, now[name]):
                        continue  # LUC-119: a strategy with calendar fields saves as IR 24
                    self.assertEqual(now[name].get(key), value)


if __name__ == "__main__":
    unittest.main()
