"""Calendars for higher timeframes (design 0018, phase 2, Python engine).

`timeframe("1D", calendar="XNYS", bar="30min")`: NYSE sessions with holidays
and half days; `calendar="CMES"`: CME Globex days from 17:00 to 16:00 Chicago
time, labelled by the day they end; `"FX"`; `"24/7"` in any time zone; and
`Calendar(...)` objects. A calendar compiles into a table of `[start, end)`
instants (`weir.calendars`), read by the engine with a forward cursor.

Checked against oracles built without `calendars.py`:

* tables against `exchange_calendars`' own schedules (XNYS, CMES, XLON, and
  XHKG for breaks), when the package is installed;
* local buckets against pandas (`tz_convert(...).floor(...)` and a wall-clock
  grid localized by pandas) in 20 zones, densely around every DST change from
  2000 to 2030 (Lord Howe's 30-minute shift, southern-hemisphere zones);
* completed and `so_far` bars against the pandas oracles of phase 1 with
  buckets from an independent session builder (pandas' tz_localize), on
  random calendars: sessions crossing midnight, breaks, holidays, early closes
  and late opens, data with gaps, NaNs, out-of-hours rows and DST changes;
* the guarantees (backtest == live, prefix equality, causality) on random
  programs drawing calendars.

The hand cases cover NYSE, CME and FX; the planted bugs of §6 for calendars
are each caught by the test meant to catch them (`PlantedBugs`)."""

import datetime as dt
import os
import random
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

os.environ["NO_COLOR"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

from weir import (Bool, Calendar, Ratio, Time, WeirError, WeirWarning, calendars, rolling_mean,  # noqa: E402
                  signal, timeframe)
from weir import engine_py  # noqa: E402
from weir.calendars import CalendarError  # noqa: E402
from weir.compiler import Signal  # noqa: E402

from test_time import ZONES, transitions  # noqa: E402
from test_timeframes import (ENGINES, HOW, python_only, check_batch_equals_live, check_causality, check_prefixes, close_enough,  # noqa: E402
                             codes, join, random_program, same)

try:
    import exchange_calendars as xc
except ImportError:  # the optional extra: weir-signals[calendars]
    xc = None
needs_xc = unittest.skipIf(xc is None, "exchange_calendars isn't installed (pip install weir-signals[calendars])")

MIN = 60_000_000
H = 60 * MIN
D = 24 * H
N_RANDOM = int(os.environ.get("WEIR_CAL_N", "60"))
EPOCH_DAY = dt.date(1970, 1, 1)


def us(when, tz="UTC") -> int:
    """A wall-clock time in ``tz`` as UTC µs (pandas, not `calendars.py`)."""
    ts = pd.Timestamp(when)
    ts = ts.tz_localize(tz, ambiguous=True, nonexistent="shift_forward") if ts.tzinfo is None else ts
    return int(ts.tz_convert("UTC").as_unit("ns").value // 1000)


def daynum(d) -> float:
    return float((pd.Timestamp(d).date() - EPOCH_DAY).days)


def lookup(table, t):
    """(start, end, date) of the bucket containing each ``t`` (NaN if none), from the table's arrays."""
    t = np.asarray(t, dtype=np.float64)
    s, e, d = table.arrays(float(t.min()), float(t.max()))
    j = np.searchsorted(s, t, side="right") - 1
    ok = (j >= 0) & (t < e[np.maximum(j, 0)])
    jj = np.maximum(j, 0)
    return (np.where(ok, s[jj], np.nan), np.where(ok, e[jj], np.nan), np.where(ok, d[jj], np.nan))


# --- an independent session builder (pandas' tz_localize, not zoneinfo) ------------------------
def localize(naive, tz) -> np.ndarray:
    """Naive wall-clock times -> UTC µs: a repeated time is its first occurrence (pandas'
    `ambiguous=True`), a skipped one the first instant after the gap: the first minute whose wall
    time is at or after it. (pandas' `nonexistent="shift_forward"` moves Lord Howe's 02:00 to
    03:00, past the end of its 30-minute gap at 02:30.)"""
    idx = pd.DatetimeIndex(naive)
    out = idx.tz_localize(tz, ambiguous=np.ones(len(idx), bool), nonexistent="NaT").tz_convert("UTC")
    out = out.as_unit("us").asi8.copy()
    for i in np.flatnonzero(pd.isna(idx.tz_localize(tz, ambiguous=np.ones(len(idx), bool), nonexistent="NaT"))):
        w = idx[i]
        mins = pd.date_range(w.tz_localize("UTC") - pd.Timedelta(hours=16), periods=32 * 60, freq="min")
        walls = mins.tz_convert(tz).tz_localize(None)
        out[i] = int(mins[np.argmax(walls >= w)].value // 1000)
    return out


def _wall(day, hhmm):
    return pd.Timestamp(day) + pd.Timedelta(hours=int(hhmm[:2]), minutes=int(hhmm[3:5]))


def oracle_sessions(desc, d0, d1):
    """Sessions ``(open, close, b0, b1, label)`` of a calendar described by ``desc`` (the same
    rules a `Calendar` is given), built with pandas."""
    tz, out = desc["tz"], []
    for day in pd.date_range(d0, d1, freq="D"):
        d = day.date()
        rule = desc["weekly"].get(d.weekday())
        if rule is None or d in desc.get("holidays", ()):
            continue
        o, c = rule[0], desc.get("early", {}).get(d, rule[1])
        o = desc.get("late", {}).get(d, o)
        cross = o >= c
        oday = day - pd.Timedelta(days=1) if cross else day
        op, cl = localize([_wall(oday, o), _wall(day, c)], tz)
        b0 = b1 = None
        if len(rule) == 4:
            bday = oday if (cross and rule[2] >= rule[0]) else day
            b0, b1 = localize([_wall(bday, rule[2]), _wall(bday, rule[3])], tz)
            if not (op < b0 and b1 < cl):
                b0 = b1 = None
        out.append((int(op), int(cl), b0, b1, daynum(d)))
    return out


class Buckets(tuple):
    """``(starts, ends, dates)``, with ``parts``: ``(starts, ends, bucket)``, the in-session stretches
    a row must be in to count in a bucket (a row between sessions belongs to no bar, §3.2)."""

    def __new__(cls, starts, ends, dates, parts=None):
        b = super().__new__(cls, (starts, ends, dates))
        b.parts = parts if parts is not None else (starts, ends, np.arange(len(starts)))
        return b


def oracle_session_buckets(sessions, spec):
    """The buckets of ``spec`` ("1D", "1W", "month" or a period in µs) from sessions: a day is
    its session less its break, a week or month the union of its sessions."""
    rows, parts = [], []
    pieces = [[(o, b0), (b1, c)] if b0 is not None else [(o, c)] for o, c, b0, b1, _ in sessions]
    if spec == "1D":
        rows = [(o, c, lab) for o, c, _, _, lab in sessions]
        parts = [(a, z, j) for j, ps in enumerate(pieces) for a, z in ps]
    elif spec in ("1W", "month"):
        df = pd.DataFrame([(o, c, lab) for o, c, _, _, lab in sessions], columns=["o", "c", "lab"])
        dates = pd.to_datetime(df.lab.astype(np.int64), unit="D")
        key = dates.dt.to_period("W-SUN" if spec == "1W" else "M")
        g = df.groupby(key.to_numpy(), sort=True)
        rows = list(zip(g.o.first(), g.c.last(), g.lab.first()))
        codes_ = pd.factorize(key.to_numpy(), sort=True)[0]
        parts = [(a, z, int(j)) for j, ps in zip(codes_, pieces) for a, z in ps]
    else:
        for o, c, b0, b1, lab in sessions:
            for a, z in ([(o, b0), (b1, c)] if b0 is not None else [(o, c)]):
                for s in range(int(a), int(z), int(spec)):
                    rows.append((s, min(s + int(spec), int(z)), lab))
        parts = None
    arr = np.array(rows, dtype=np.float64).reshape(-1, 3)
    if parts is not None:
        pa = np.array(parts, dtype=np.float64).reshape(-1, 3)
        parts = (pa[:, 0], pa[:, 1], pa[:, 2].astype(int))
    return Buckets(arr[:, 0], arr[:, 1], arr[:, 2], parts)


def oracle_local_buckets(tz, spec, lo, hi):
    """Local wall-clock buckets around ``[lo, hi]`` (µs): a pandas grid of wall times, localized."""
    a = pd.Timestamp(int(lo) - 40 * D, unit="us", tz="UTC").tz_convert(tz).tz_localize(None).normalize()
    b = pd.Timestamp(int(hi) + 40 * D, unit="us", tz="UTC").tz_convert(tz).tz_localize(None).normalize()
    if spec == "1W":
        grid = pd.date_range(a, b, freq="W-MON")
    elif spec == "month":
        grid = pd.date_range(a, b, freq="MS")
    else:
        grid = pd.date_range(a, b, freq="1D" if spec == "1D" else pd.Timedelta(int(spec), "us"))
    inst = localize(grid, tz)
    keep = np.r_[inst[1:] != inst[:-1], True]       # a skipped hour: two wall times, one instant; keep the later
    grid, inst = grid[keep], inst[keep]
    dates = ((grid.normalize() - pd.Timestamp("1970-01-01")) // pd.Timedelta(days=1)).to_numpy().astype(np.float64)
    return inst[:-1].astype(np.float64), inst[1:].astype(np.float64), dates[:-1]


def assign(starts, ends, dates, t):
    """The oracle's bucket of each row: index, or -1 for none."""
    j = np.searchsorted(starts, t, side="right") - 1
    ok = (j >= 0) & (t < ends[np.maximum(j, 0)])
    return np.where(ok, j, -1)


# --- the completed and so_far oracles with arbitrary buckets ----------------------------------
def rows_in(buckets, t):
    """Each row's bucket (-1 for none: outside every session part), and the bucket the stream
    starts partway through (-1 if none): the bucket of the first part not over at the first row,
    if that row is after the bucket's start (D5)."""
    if not isinstance(buckets, Buckets):
        buckets = Buckets(*buckets)
    starts = buckets[0]
    ps, pe, pb = buckets.parts
    j = np.searchsorted(ps, t, side="right") - 1
    ok = (j >= 0) & (t < pe[np.maximum(j, 0)])
    k = np.where(ok, pb[np.maximum(j, 0)], -1)
    nxt = int(np.searchsorted(pe, t[0], side="right"))
    partial = -1
    if nxt < len(pe) and t[0] > starts[pb[nxt]]:
        partial = int(pb[nxt])
    return k, partial


def oracle_completed(t, x, buckets, bar, how):
    starts, ends, _ = buckets
    k, partial = rows_in(buckets, t)
    df = pd.DataFrame({"k": k, "x": x})[k >= 0]
    g = df.groupby("k").x
    agg = g.sum(min_count=1) if how == "sum" else getattr(g, how)()
    if partial in agg.index:
        agg = agg.drop(partial)                    # the partial first bucket doesn't count (D5)
    kk = agg.index.to_numpy()
    return join(t, bar, ends[kk], agg.to_numpy(dtype=np.float64))[0]


def oracle_so_far(t, x, buckets, how):
    k, partial = rows_in(buckets, t)
    s = pd.Series(x)
    g = pd.Series(k)
    if how == "max":
        out = s.groupby(g).cummax().groupby(g).ffill()
    elif how == "min":
        out = s.groupby(g).cummin().groupby(g).ffill()
    elif how == "sum":
        out = s.groupby(g).cumsum().groupby(g).ffill()
    elif how == "count":
        out = s.notna().astype(float).groupby(g).cumsum()
    elif how == "last":
        out = s.groupby(g).ffill()
    else:
        firsts = s.where(s.notna() & (s.notna().groupby(g).cumsum() == 1))
        out = firsts.groupby(g).ffill()
    out = out.to_numpy(dtype=np.float64).copy()
    out[k < 0] = np.nan                            # rows in no bucket
    if partial >= 0:
        out[k == partial] = np.nan                 # the partial first bucket
    return out


def accessor(spec, bar, how, so_far=False, **kw):
    def fn(t: Time, x: Ratio):
        tf = timeframe(spec, bar=f"{bar // MIN}min", **kw)
        return getattr(tf.so_far if so_far else tf, how)(x)
    return Signal(fn, f"cal_{'so_far_' if so_far else ''}{how}")


def check_oracles(t, x, buckets, spec, bar, hows=HOW, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        for how in hows:
            got = accessor(spec, bar, how, **kw).backtest(t=t, x=x)
            want = oracle_completed(t, x, buckets, bar, how)
            assert (close_enough(got, want) if how == "sum" else same(got, want)), \
                f"{how} on {spec}: completed bars differ from the oracle"
            got = accessor(spec, bar, how, so_far=True, **kw).backtest(t=t, x=x)
            want = oracle_so_far(t, x, buckets, how)
            assert (close_enough(got, want) if how == "sum" else same(got, want)), \
                f"so_far.{how} on {spec}: differs from the cumulative oracle"


# --- data on a calendar ----------------------------------------------------------------------
def session_rows(sessions, bar, rng, *, drop=0.05, drop_last=0.3, drop_sessions=0.05, out_of_hours=0.1,
                 nan=0.05, mid_start=False, start_out_of_hours=False):
    """Bars inside the sessions (aligned to each open, none in breaks), random gaps (single
    bars, a session's last bar, whole sessions), a few out-of-hours bars, NaNs, ties."""
    t = []
    for j, (o, c, b0, b1, _) in enumerate(sessions):
        nxt = sessions[j + 1][0] if j + 1 < len(sessions) else c
        if rng.random() >= drop_sessions:
            rows = [s for a, z in ([(o, b0), (b1, c)] if b0 is not None else [(o, c)]) for s in range(a, z, bar)]
            keep = [r for r in rows if rng.random() >= drop]
            if keep and keep[-1] == rows[-1] and rng.random() < drop_last:
                keep = keep[:-1]
            t += keep
        s = o + -(-(c - o) // bar) * bar           # out of hours, on the session's bar grid: bars that end by the
        while s + bar <= nxt:                      # next open
            if rng.random() < out_of_hours:
                t.append(s)
            s += bar
    if start_out_of_hours and sessions:              # a few bars before the first open, ending by it
        o = sessions[0][0]
        t += [o - k * bar for k in range(1, int(rng.integers(2, 5)))]
    t = np.array(sorted(set(t)), dtype=np.float64)
    if mid_start:
        t = t[int(rng.integers(1, 6)):]
    x = np.round(100 + np.cumsum(rng.normal(0, 1, len(t))), 1)
    x[rng.random(len(t)) < nan] = np.nan
    return t, x


def describe(desc, start="2000-01-01", end="2030-12-31") -> Calendar:
    """The `Calendar` for a description ``desc`` (the oracle reads the same rules)."""
    return Calendar(desc["tz"], dict(desc["weekly"]), holidays=sorted(desc.get("holidays", ())),
                    early_closes=desc.get("early"), late_opens=desc.get("late"), start=start, end=end)


SESSION_ZONES = ["America/New_York", "America/Chicago", "Europe/London", "Europe/Berlin", "Australia/Sydney",
                 "Australia/Lord_Howe", "Asia/Tokyo", "America/Sao_Paulo", "Pacific/Auckland", "Asia/Kolkata"]


def _hhmm(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def random_desc(rng: random.Random, d0, d1):
    """A random exchange-style calendar on a 30-minute grid: day sessions (maybe with a break),
    sessions crossing midnight, or 24-hour rolling days; holidays, early closes, late opens."""
    tz = rng.choice(SESSION_ZONES)
    shape = rng.choice(["day", "break", "overnight", "overnight_break", "rolling"])
    bs = None
    if shape in ("day", "break"):
        o, c = rng.randrange(14, 22) * 30, rng.randrange(28, 36) * 30
    elif shape in ("overnight", "overnight_break"):
        o, c = rng.randrange(33, 40) * 30, rng.randrange(28, 33) * 30
    else:
        o = c = rng.randrange(32, 40) * 30
    rule = (_hhmm(o), _hhmm(c))
    if shape == "break":
        bs = rng.randrange(o // 30 + 2, c // 30 - 3) * 30
        rule += (_hhmm(bs), _hhmm(bs + 30 * rng.randint(1, 2)))
    elif shape == "overnight_break":                # in the evening it opens, or the morning it closes
        bs = rng.choice([rng.randrange(o // 30 + 2, 46), rng.randrange(12, c // 30 - 4)]) * 30
        rule += (_hhmm(bs), _hhmm(bs + 30 * rng.randint(1, 2)))
    days = rng.choice([range(5), range(5), [6, 0, 1, 2, 3], range(6)])
    weekly = {d: rule for d in days}
    dates = [d.date() for d in pd.date_range(d0, d1, freq="D") if d.weekday() in days]
    picks = rng.sample(dates, min(len(dates), 9))
    holidays = set(picks[:3])
    early = {d: _hhmm(c - 30 * rng.randint(2, 6)) for d in picks[3:6]}
    late = {}
    if shape != "rolling":
        for d in picks[6:8]:
            lo = o + 30 * rng.randint(1, 2)
            if bs is not None and bs >= o and lo >= bs:
                continue
            if shape in ("day", "break") and lo >= c - 120:
                continue
            late[d] = _hhmm(lo)
    if shape in ("overnight", "overnight_break"):
        early = {d: v for d, v in early.items() if v < rule[0]}   # an early close keeps the session crossing
    return dict(tz=tz, weekly=weekly, holidays=holidays, early=early, late=late, shape=shape)


# --- tables against exchange_calendars ------------------------------------------------------------
def schedule_us(xcal, col):
    s = xcal.schedule[col]
    return s.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy().astype("datetime64[us]").astype(np.int64)


@needs_xc
class ExchangeCalendars(unittest.TestCase):
    """`calendars.py`'s tables against `exchange_calendars`' schedules, every session in range."""

    def schedule(self, code):
        # the schedule over Weir's default range for an exchange code: fixed years, not exchange_calendars' own
        # default relative to today (design 0018, §13)
        cal = calendars.resolve(code)
        xcal = xc.get_calendar(code, start=str(cal.start), end=str(cal.end))
        sessions = []
        b0, b1 = xcal.schedule.break_start, xcal.schedule.break_end
        for lab, o, c, bs, be in zip(xcal.schedule.index, schedule_us(xcal, "open"), schedule_us(xcal, "close"),
                                     b0, b1):
            sessions.append((int(o), int(c), None if pd.isna(bs) else int(pd.Timestamp(bs).as_unit("ns").value // 1000),
                             None if pd.isna(be) else int(pd.Timestamp(be).as_unit("ns").value // 1000), daynum(lab)))
        return xcal, sessions

    def test_daily_tables_are_the_schedule(self):
        for code in ("XNYS", "CMES", "XLON"):
            with self.subTest(code=code):
                xcal, sessions = self.schedule(code)
                s, e, d = calendars.table("1D", code).arrays()
                self.assertEqual(len(s), len(sessions))
                self.assertTrue(same(s, [r[0] for r in sessions]))       # open
                self.assertTrue(same(e, [r[1] for r in sessions]))       # close
                self.assertTrue(same(d, [r[4] for r in sessions]))       # trading date: the exchange's label

    def test_weeks_months_and_hours(self):
        for code in ("XNYS", "CMES", "XLON", "XHKG"):
            xcal, sessions = self.schedule(code)
            first, last = xcal.schedule.index[0].date(), xcal.schedule.index[-1].date()
            for spec in ("1W", "month", "1h", "30min"):
                with self.subTest(code=code, spec=spec):
                    got = calendars.table(spec, code).arrays()
                    period = {"1h": H, "30min": 30 * MIN}.get(spec, spec)
                    want = oracle_session_buckets(sessions, period)
                    if spec in ("1W", "month"):     # only whole weeks and months inside the range
                        lab = pd.to_datetime(want[2].astype(np.int64), unit="D")
                        per = lab.to_period("W-SUN" if spec == "1W" else "M")
                        whole = (per.start_time.date >= first) & (per.end_time.date <= last)
                        want = tuple(w[whole] for w in want)
                    for g, w in zip(got, want):
                        self.assertTrue(same(g, w))

    def test_the_cme_day_is_labelled_by_the_day_it_ends(self):
        s, e, d = calendars.table("1D", "CMES").arrays()
        opens = pd.to_datetime(s.astype(np.int64), unit="us", utc=True).tz_convert("America/Chicago")
        closes = pd.to_datetime(e.astype(np.int64), unit="us", utc=True).tz_convert("America/Chicago")
        labels = pd.to_datetime(d.astype(np.int64), unit="D").date
        self.assertTrue((closes.date == labels).all())
        self.assertTrue((opens.date < labels).all())                       # opens the evening before
        self.assertTrue(((opens.hour == 17) & (opens.minute == 0)).all())

    def test_an_unknown_code_and_extended_hours_are_w0212(self):
        def f(t: Time, x: Ratio):
            return timeframe("1D", calendar="NOPE", bar="1h").last(x)
        self.assertEqual(codes(f), ["W0212"])

        def g(t: Time, x: Ratio):
            return timeframe("1D", calendar="XNYS", bar="1h", hours="extended").last(x)
        self.assertEqual(codes(g), ["W0212"])


@needs_xc
class LateCmeClose(unittest.TestCase):
    """W0980: ``exchange_calendars`` before 4.13.3 ends the CME day at 17:00 Chicago time."""

    def warned(self, version, *codes):
        """The W0980 messages of resolving ``codes`` as a fresh process with ``version`` would."""
        with mock.patch.object(xc, "__version__", version), mock.patch.object(calendars, "_late_cme_warned", False), \
                mock.patch.dict(calendars._EXCHANGES, clear=True), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for code in codes:
                calendars.resolve(code)
        return [w for w in caught if "W0980" in str(w.message)]

    def test_an_old_version_warns_with_its_number_and_the_command(self):
        for version in ("4.5", "4.11.1", "4.13", "4.13.2"):
            with self.subTest(version=version):
                got = self.warned(version, "CMES")
                self.assertEqual(len(got), 1)
                self.assertIs(got[0].category, WeirWarning)
                self.assertEqual(got[0].filename, __file__)          # points at the caller, not inside weir
                self.assertIn(f"exchange_calendars {version} ends the CME day at 17:00", str(got[0].message))
                self.assertIn('pip install -U "weir-signals[calendars]"', str(got[0].message))

    def test_every_alias_warns_and_only_once_per_process(self):
        for code in ("CME", "CBOT", "COMEX", "NYMEX"):
            with self.subTest(code=code):
                self.assertEqual(len(self.warned("4.13.2", code)), 1)
        self.assertEqual(len(self.warned("4.13.2", "CMES", "CME", "CMES", "NYMEX")), 1)

    def test_a_fixed_or_unreadable_version_does_not_warn(self):
        for version in ("4.13.3", "4.13.4", "4.14", "5.0", "10.0.1", None, "unknown"):
            with self.subTest(version=version):
                self.assertEqual(self.warned(version, "CMES", "CME"), [])

    def test_other_exchanges_do_not_warn(self):
        self.assertEqual(self.warned("4.11.1", "XNYS", "XLON", "XHKG", "FX", "24/7"), [])

    def test_the_program_is_the_same(self):
        def f(t: Time, x: Ratio):
            return timeframe("1D", calendar="CMES", bar="1h").last(x)
        new = Signal(f).ir.to_text()
        with mock.patch.object(xc, "__version__", "4.13.2"), mock.patch.object(calendars, "_late_cme_warned", False), \
                mock.patch.dict(calendars._EXCHANGES, clear=True), self.assertWarnsRegex(WeirWarning, "W0980"):
            old = Signal(f).ir.to_text()
        self.assertEqual(old, new)


class WithoutExchangeCalendars(unittest.TestCase):
    def test_the_missing_extra_is_named(self):
        with mock.patch.dict(sys.modules, {"exchange_calendars": None}):
            with self.assertRaises(CalendarError) as e:
                Calendar.exchange("XNYS")
            self.assertIn("weir-signals[calendars]", " ".join(e.exception.hints))
            calendars._EXCHANGES.pop("XSES", None)

            def f(t: Time, x: Ratio):
                return timeframe("1D", calendar="XSES", bar="1h").last(x)
            self.assertEqual(codes(f), ["W0212"])


# --- local buckets against pandas, densely around DST changes --------------------------------------
def dense_rows(tz, step=15 * MIN, span=30 * H, years=range(2000, 2031)):
    tr = transitions(tz, years)
    if not tr:  # no DST: a few days a year
        tr = [us(f"{y}-06-15 12:00") for y in years]
    return np.unique(np.concatenate([np.arange(c - span, c + span, step) for c in tr]).astype(np.float64)), tr


def check_local_buckets(zones=ZONES, specs=("30min", "1h", "4h", "1D", "1W", "month")):
    for tz in zones:
        calendars.clear_cache()                       # 31 years of 30-minute buckets per zone: don't keep them all
        t, _ = dense_rows(tz)
        for spec in specs:
            tab = calendars.table(spec, "24/7", tz=tz)
            got = lookup(tab, t)
            period = {"30min": 30 * MIN, "1h": H, "4h": 4 * H}.get(spec, spec)
            want_b = oracle_local_buckets(tz, period, t.min(), t.max())
            j = assign(*want_b, t)
            assert (j >= 0).all()
            want = tuple(w[j] for w in want_b)
            for g, w, what in zip(got, want, ("start", "end", "date")):
                assert same(g, w), f"{tz} {spec}: bucket {what} differs from pandas' wall-clock grid"
            if spec in ("1h", "4h", "1D"):                # the design's oracle: tz_convert(...).floor(...)
                loc = pd.DatetimeIndex(t.astype(np.int64).astype("datetime64[us]")).tz_localize("UTC") \
                    .tz_convert(tz)
                fl = loc.floor("1D" if spec == "1D" else spec, ambiguous=np.ones(len(loc), bool), nonexistent="NaT")
                # Where floor()'s label is in a DST gap, or names a bucket that doesn't contain the row (in a
                # repeated span not aligned with the buckets, e.g. St John's 00:01 changes), it isn't a
                # partition of time; the grid oracle above covers those rows.
                ok = ~pd.isna(fl)
                nxt = (fl.tz_localize(None) + (pd.Timedelta(days=1) if spec == "1D" else pd.Timedelta(spec)))
                nxt = nxt.tz_localize(tz, ambiguous=np.ones(len(nxt), bool), nonexistent="NaT")
                ok &= ~pd.isna(nxt)
                fl_us = np.where(ok, fl.tz_convert("UTC").as_unit("us").asi8, 0)
                nxt_us = np.where(ok, nxt.tz_convert("UTC").as_unit("us").asi8, 0)
                ok &= (fl_us <= t) & (t < nxt_us)
                assert ok.mean() > 0.5, f"{tz} {spec}: floor() is a partition on too few rows"
                assert same(got[0][ok], fl_us[ok]), f"{tz} {spec}: start != floor()"


class LocalTime(unittest.TestCase):
    def test_local_buckets_match_pandas_around_dst(self):
        check_local_buckets()

    def test_dst_bucket_lengths(self):
        ny = calendars.table("4h", "24/7", tz="America/New_York")
        s, e, _ = lookup(ny, [us("2024-11-03 01:30", "America/New_York"), us("2024-03-10 01:30", "America/New_York")])
        self.assertEqual(list(e - s), [5 * H, 3 * H])          # the repeated hour, the skipped hour
        one = calendars.table("1h", "24/7", tz="America/New_York")
        s, e, _ = one.arrays(us("2024-03-10"), us("2024-03-11"))
        walls = pd.to_datetime(s.astype(np.int64), unit="us", utc=True).tz_convert("America/New_York")
        day = walls[(walls.date == dt.date(2024, 3, 10))]
        self.assertEqual(len(day), 23)                           # no bucket for the skipped hour
        self.assertNotIn(2, list(day.hour))
        days = calendars.table("1D", "24/7", tz="America/New_York")
        s, e, _ = lookup(days, [us("2024-03-10 12:00", "America/New_York"),
                                us("2024-11-03 12:00", "America/New_York"), us("2024-06-01 12:00", "America/New_York")])
        self.assertEqual(list(e - s), [23 * H, 25 * H, 24 * H])
        lh = calendars.table("1h", "24/7", tz="Australia/Lord_Howe")   # a 30-minute shift
        s, e, _ = lookup(lh, [us("2024-10-06 02:45", "Australia/Lord_Howe"),
                              us("2024-04-07 01:45", "Australia/Lord_Howe")])
        self.assertEqual(list(e - s), [30 * MIN, 90 * MIN])

    def test_weeks_across_year_ends_and_months_of_28_to_31_days(self):
        wk = calendars.table("1W", "24/7", tz="Europe/Berlin")
        s, e, d = lookup(wk, [us("2024-12-31 12:00", "Europe/Berlin"), us("2026-01-01 00:30", "Europe/Berlin")])
        self.assertEqual(list(d), [daynum("2024-12-30"), daynum("2025-12-29")])     # the Mondays
        self.assertEqual(list(e - s), [7 * D, 7 * D])
        mo = calendars.table("month", "24/7", tz="UTC")
        s, e, _ = mo.arrays(us("2024-01-15"), us("2024-12-15"))
        lens = set(((e - s) // D).astype(int).tolist())
        self.assertTrue({29, 30, 31} <= lens <= {28, 29, 30, 31})
        s, e, _ = calendars.table("month", "24/7", tz="UTC").arrays(us("2023-02-10"), us("2023-02-11"))
        self.assertIn(28 * D, list(e - s))

    def test_the_table_is_the_same_built_lazily_or_at_once(self):
        tab = calendars.table("1D", "FX")
        whole = tab.arrays()
        parts = [np.concatenate([tab.piece(k)[j] for k in range(tab.first_year, tab.last_year + 1)])
                 for j in range(3)]
        for a, b in zip(whole, parts):
            self.assertTrue(same(a, b))
        self.assertTrue((whole[0][1:] >= whole[1][:-1]).all() and (whole[0] < whole[1]).all())


# --- the built-ins and Calendar objects: hand-written expectations -----------------------------------
NY, CHI = "America/New_York", "America/Chicago"
NYSE_2024 = Calendar.session(NY, "09:30", "16:00", holidays=["2024-01-01", "2024-03-29", "2024-11-28", "2024-12-25"],
                             early_closes={"2024-07-03": ("13:00", "17:00"), "2024-11-29": ("13:00", "17:00"),
                                           "2024-12-24": ("13:00", "17:00")},
                             extended=("04:00", "20:00"), start="2024-01-01", end="2024-12-31", name="NYSE")
CME_2024 = Calendar.session(CHI, "17:00", "16:00", holidays=["2024-12-25"], early_closes={"2024-07-04": "12:00"},
                            start="2024-01-01", end="2024-12-31", name="CME")


class BuiltIns(unittest.TestCase):
    def test_fx_sessions_are_labelled_by_the_day_they_end(self):
        tab = calendars.table("1D", "FX")
        s, e, d = lookup(tab, [us("2024-01-07 17:00", NY), us("2024-01-08 16:59", NY), us("2024-07-12 16:00", NY),
                               us("2024-07-14 17:00", NY), us("2024-07-13 12:00", NY)])
        self.assertEqual(list(d[:4]), [daynum("2024-01-08")] * 2 + [daynum("2024-07-12"), daynum("2024-07-15")])
        self.assertTrue(np.isnan(d[4]))                                # Saturday: no session
        self.assertEqual(s[0], us("2024-01-07 22:00"))                  # Sunday 17:00 New York, in winter
        self.assertEqual(e[2], us("2024-07-12 21:00"))                  # Friday 17:00 New York, in summer
        self.assertEqual(s[3], us("2024-07-14 21:00"))                  # Monday's session opens on Sunday
        wk = calendars.table("1W", "FX")
        s, e, d = lookup(wk, [us("2024-03-06 12:00", NY)])
        self.assertEqual((s[0], e[0], d[0]), (us("2024-03-03 17:00", NY), us("2024-03-08 17:00", NY),
                                              daynum("2024-03-04")))

    def test_session_calendar(self):
        tab = NYSE_2024.table("1D")
        s, e, d = lookup(tab, [us("2024-11-27 10:00", NY), us("2024-11-28 10:00", NY), us("2024-11-29 10:00", NY),
                               us("2024-11-29 13:00", NY), us("2024-11-29 09:29", NY)])
        self.assertEqual((s[0], e[0]), (us("2024-11-27 09:30", NY), us("2024-11-27 16:00", NY)))
        self.assertTrue(np.isnan(s[1]))                                 # Thanksgiving
        self.assertEqual(e[2], us("2024-11-29 13:00", NY))              # the half day
        self.assertTrue(np.isnan(s[3]) and np.isnan(s[4]))
        hours = NYSE_2024.table("1h")
        s, e, _ = hours.arrays(us("2024-11-29"), us("2024-11-30"))
        day = (s >= us("2024-11-29")) & (s < us("2024-11-30"))
        self.assertEqual([(int(a), int(b)) for a, b in zip(s[day], e[day])][-1],
                         (us("2024-11-29 12:30", NY), us("2024-11-29 13:00", NY)))   # cut at the early close
        ext = NYSE_2024.table("1D", hours="extended")
        s, e, _ = lookup(ext, [us("2024-11-29 05:00", NY)])
        self.assertEqual((s[0], e[0]), (us("2024-11-29 04:00", NY), us("2024-11-29 17:00", NY)))
        late = Calendar.session(NY, "09:30", "16:00", late_opens={"2024-05-06": "10:30"}, breaks=("12:00", "13:00"),
                                start="2024-05-01", end="2024-05-31")
        s, e, _ = lookup(late.table("1h"), [us("2024-05-06 10:45", NY), us("2024-05-06 11:45", NY),
                                            us("2024-05-06 12:30", NY), us("2024-05-06 13:10", NY)])
        self.assertEqual(int(s[0]), us("2024-05-06 10:30", NY))         # the late open
        self.assertEqual(int(e[1]), us("2024-05-06 12:00", NY))         # cut at the break
        self.assertTrue(np.isnan(s[2]))                                 # in the break
        self.assertEqual(int(s[3]), us("2024-05-06 13:00", NY))         # restarts at its end

    def test_a_cme_style_session_crosses_midnight(self):
        s, e, d = lookup(CME_2024.table("1D"), [us("2024-03-03 17:00", CHI), us("2024-03-04 15:59", CHI),
                                               us("2024-03-04 16:30", CHI), us("2024-07-04 12:30", CHI)])
        self.assertEqual((s[0], e[0], d[0]), (us("2024-03-03 17:00", CHI), us("2024-03-04 16:00", CHI),
                                              daynum("2024-03-04")))
        self.assertEqual(d[1], d[0])
        self.assertTrue(np.isnan(s[2]) and np.isnan(s[3]))             # the daily break; after the early close

    def test_invalid_calendars(self):
        for make in (lambda: Calendar("Mars/Olympus"), lambda: Calendar(NY, {"Funday": ("09:30", "16:00")}),
                     lambda: Calendar(NY, {0: ("9h30", "16:00")}), lambda: Calendar(NY, holidays=["2024-01-01"]),
                     lambda: Calendar(NY, {0: ("09:30", "16:00")}, start="2024-02-01", end="2024-01-01"),
                     lambda: Calendar(NY, {0: ("09:30", "16:00", "13:00", "12:00")})):
            with self.assertRaises(CalendarError):
                make()
        overlap = Calendar(NY, {0: ("08:00", "20:00"), 1: ("17:00", "16:00")}, start="2024-01-01", end="2024-12-31")
        with self.assertRaises(CalendarError):
            overlap.table("1D").bounds()

    def test_equal_calendars_are_one_clock(self):
        a = Calendar.session(NY, "09:30", "16:00", start="2024-01-01", end="2024-12-31")
        b = Calendar.session(NY, "09:30", "16:00", start="2024-01-01", end="2024-12-31")
        self.assertIs(a.table("1D"), b.table("1D"))

        def f(t: Time, x: Ratio):
            return timeframe("1D", calendar=a, bar="30min").last(x) - timeframe("1D", calendar=b, bar="30min").last(x)
        sig = Signal(f)
        self.assertEqual(sum(n.op == "tf" for n in sig.ir.nodes), 1)


# --- hand cases (§6) -----------------------------------------------------------------------------
def grid(start, end, freq, tz):
    """Bar starts from ``start`` to ``end`` (wall times in ``tz``), every ``freq``, as UTC µs."""
    a, b = us(start, tz), us(end, tz)
    return np.arange(a, b, int(pd.Timedelta(freq).value // 1000), dtype=np.float64)


def inside(t, table):
    return ~np.isnan(lookup(table, t)[0])


def per_calendar(spec, bar, **kw):
    @signal
    def f(t: Time, x: Ratio) -> {"close": Ratio, "closed": Bool, "date": Ratio, "first": Ratio, "n": Ratio}:
        tf = timeframe(spec, bar=bar, **kw)
        return {"close": tf.last(x), "closed": tf.closed, "date": tf.date, "first": tf.so_far.first(x),
                "n": tf.so_far.count(x)}
    return f


def closing_rows(out, t, tz):
    rows = np.flatnonzero(out.closed.to_numpy() == 1.0)
    return [pd.Timestamp(int(t[r]), unit="us", tz="UTC").tz_convert(tz).strftime("%a %Y-%m-%d %H:%M") for r in rows]


class NYSE(unittest.TestCase):
    calendars_to_test = [NYSE_2024] + (["XNYS"] if xc is not None else [])

    def run_on(self, cal, start, end, freq="30min", spec="1D", **kw):
        t = grid(start, end, freq, NY)
        tab = calendars.resolve(cal).table(spec)
        t = t[inside(t, tab)]                             # regular hours only
        x = np.arange(len(t), dtype=np.float64)
        out = per_calendar(spec, freq, calendar=cal, **kw).backtest(t=t, x=x)
        return t, x, out

    def test_a_half_day_closes_on_the_bar_ending_at_1300(self):
        for cal in self.calendars_to_test:
            with self.subTest(cal=str(cal)):
                t, x, out = self.run_on(cal, "2024-11-25", "2024-12-03")
                self.assertIn("Fri 2024-11-29 12:30", closing_rows(out, t, NY))
                self.assertNotIn("Fri 2024-11-29 15:30", closing_rows(out, t, NY))

    def test_a_holiday_makes_no_bar(self):
        for cal in self.calendars_to_test:
            with self.subTest(cal=str(cal)):
                t, x, out = self.run_on(cal, "2024-11-25", "2024-12-03")
                dates = out.date[out.closed == 1.0].to_numpy()
                self.assertNotIn(daynum("2024-11-28"), list(dates))
                self.assertEqual(closing_rows(out, t, NY)[:4], ["Mon 2024-11-25 15:30", "Tue 2024-11-26 15:30",
                                                               "Wed 2024-11-27 15:30", "Fri 2024-11-29 12:30"])

    def test_a_week_with_a_friday_holiday_closes_on_thursday(self):
        for cal in self.calendars_to_test:
            with self.subTest(cal=str(cal)):
                t, x, out = self.run_on(cal, "2024-03-18", "2024-04-06", spec="1W")
                self.assertEqual(closing_rows(out, t, NY), ["Fri 2024-03-22 15:30", "Thu 2024-03-28 15:30",
                                                           "Fri 2024-04-05 15:30"])

    def test_pre_market_rows_are_outside_in_regular_hours_and_inside_in_extended(self):
        t = grid("2024-11-26 04:00", "2024-11-26 20:00", "30min", NY)
        x = np.arange(len(t), dtype=np.float64)
        reg = per_calendar("1D", "30min", calendar=NYSE_2024).backtest(t=t, x=x)
        ext = per_calendar("1D", "30min", calendar=NYSE_2024, hours="extended").backtest(t=t, x=x)
        open_row = int(np.flatnonzero(t == us("2024-11-26 09:30", NY))[0])
        self.assertTrue(np.isnan(reg["first"][:open_row]).all())        # pre-market: in no bucket
        self.assertEqual(reg["first"][open_row], x[open_row])
        self.assertEqual(ext["first"][open_row], x[0])                  # 04:00 opened the extended day
        self.assertEqual(closing_rows(reg, t, NY), ["Tue 2024-11-26 15:30"])
        self.assertEqual(closing_rows(ext, t, NY), ["Tue 2024-11-26 19:30"])
        self.assertTrue(np.isnan(reg["first"].iloc[-1]))                # post-market

    def test_the_xnys_daily_filter_example(self):
        if xc is None:
            self.skipTest("exchange_calendars isn't installed")

        @signal
        def stock_levels(t: Time, high: Ratio, close: Ratio) -> {"or_high": Ratio, "prev_high": Ratio}:
            rth = timeframe("1D", calendar="XNYS", bar="30min")
            return {"or_high": rth.so_far.max(high), "prev_high": rth.max(high)}

        t, x, _ = self.run_on("XNYS", "2024-11-25", "2024-12-03")
        out = stock_levels.backtest(t=t, high=x, close=x)
        self.assertEqual(out.prev_high[len(t) - 1], x[np.flatnonzero(t < us("2024-12-02 16:00", NY))[-1]])


class CME(unittest.TestCase):
    calendars_to_test = [CME_2024] + (["CMES"] if xc is not None else [])

    def data(self, cal, start="2024-03-01 00:00", end="2024-03-16 00:00"):
        t = grid(start, end, "1h", CHI)
        t = t[inside(t, calendars.resolve(cal).table("1D"))]
        return t, np.arange(len(t), dtype=np.float64)

    def test_sunday_evening_belongs_to_monday(self):
        for cal in self.calendars_to_test:
            with self.subTest(cal=str(cal)):
                t, x = self.data(cal)
                out = per_calendar("1D", "1h", calendar=cal).backtest(t=t, x=x)
                sun = int(np.flatnonzero(t == us("2024-03-03 17:00", CHI))[0])
                mon_close = int(np.flatnonzero(t == us("2024-03-04 15:00", CHI))[0])
                self.assertEqual(out["first"][mon_close], x[sun])        # Monday's session opened Sunday 17:00
                self.assertEqual(out.closed[mon_close], 1.0)
                self.assertEqual(out.date[mon_close], daynum("2024-03-04"))
                self.assertEqual(out["n"][mon_close], 23.0)

    def test_the_daily_break_has_no_rows_and_closes_nothing_early(self):
        for cal in self.calendars_to_test:
            with self.subTest(cal=str(cal)):
                t, x = self.data(cal)
                out = per_calendar("1D", "1h", calendar=cal).backtest(t=t, x=x)
                self.assertFalse(np.isin(t, [us(f"2024-03-{d:02d} 16:00", CHI) for d in range(1, 16)]).any())
                self.assertTrue(all(r.endswith("15:00") for r in closing_rows(out, t, CHI)))
                self.assertEqual(len(closing_rows(out, t, CHI)), 10)

    @needs_xc
    def test_the_exchange_day_ends_at_1600_chicago(self):
        """The reason for the `calendars` extra's minimum: exchange_calendars before 4.13.3 ends CMES's day at 17:00,
        so a daily bar closed an hour late, and never on a day whose last bar is the 15:00 one."""
        cal = calendars.resolve("CMES")
        lo, hi = us("2024-03-04 00:00", CHI), us("2024-03-09 00:00", CHI)
        _, ends, dates = cal.table("1D").arrays(lo, hi)
        ends = {int(d): e for d, e in zip(dates, ends)}
        for day in ("2024-03-04", "2024-03-05", "2024-03-06", "2024-03-07", "2024-03-08"):
            self.assertEqual(ends[daynum(day)], us(f"{day} 16:00", CHI), day)

    def test_the_week_closes_on_friday_at_1600(self):
        for cal in self.calendars_to_test:
            with self.subTest(cal=str(cal)):
                t, x = self.data(cal)
                out = per_calendar("1W", "1h", calendar=cal).backtest(t=t, x=x)
                self.assertEqual(closing_rows(out, t, CHI), ["Fri 2024-03-08 15:00", "Fri 2024-03-15 15:00"])
                self.assertEqual(out.date[out.closed == 1.0].tolist(), [daynum("2024-03-04"), daynum("2024-03-11")])

    def test_an_early_close(self):
        for cal in self.calendars_to_test:
            with self.subTest(cal=str(cal)):
                t, x = self.data(cal, "2024-07-01 00:00", "2024-07-06 00:00")
                out = per_calendar("1D", "1h", calendar=cal).backtest(t=t, x=x)
                self.assertIn("Thu 2024-07-04 11:00", closing_rows(out, t, CHI))


class FX(unittest.TestCase):
    def test_the_1700_new_york_roll_and_sundays_open(self):
        t = grid("2024-03-01 00:00", "2024-03-16 00:00", "1h", NY)
        t = t[inside(t, calendars.table("1D", "FX"))]
        x = np.arange(len(t), dtype=np.float64)
        out = per_calendar("1D", "1h", calendar="FX").backtest(t=t, x=x)
        rows = closing_rows(out, t, NY)
        self.assertTrue(all(r.endswith("16:00") for r in rows))       # the 16:00-17:00 bar closes the day
        self.assertEqual(len(rows), 10)
        sun = int(np.flatnonzero(t == us("2024-03-10 17:00", NY))[0])   # Sunday's open, the day DST began
        self.assertEqual(out["first"][sun], x[sun])
        mon = int(np.flatnonzero(t == us("2024-03-11 16:00", NY))[0])
        self.assertEqual(out.date[mon], daynum("2024-03-11"))
        self.assertEqual(out["n"][mon], 24.0)
        self.assertEqual(t[mon] + H, us("2024-03-11 21:00"))             # 17:00 New York is 21:00 UTC in summer time
        wk = per_calendar("1W", "1h", calendar="FX").backtest(t=t, x=x)
        self.assertEqual(closing_rows(wk, t, NY), ["Fri 2024-03-08 16:00", "Fri 2024-03-15 16:00"])


# --- everywhere -----------------------------------------------------------------------------------
def kernel_state(live) -> bytes:
    """Every kernel's state of a live signal, to compare before and after: its snapshot (either engine)."""
    return live.state_bytes()


class Everywhere(unittest.TestCase):
    def test_an_all_nan_session_closes_with_nan(self):
        t = grid("2024-11-25", "2024-11-28", "30min", NY)
        t = t[inside(t, NYSE_2024.table("1D"))]
        x = np.arange(len(t), dtype=np.float64)
        x[(t >= us("2024-11-26", NY)) & (t < us("2024-11-27", NY))] = np.nan
        out = per_calendar("1D", "30min", calendar=NYSE_2024).backtest(t=t, x=x)
        r = int(np.flatnonzero(t == us("2024-11-26 15:30", NY))[0])
        self.assertEqual(out.closed[r], 1.0)
        self.assertTrue(np.isnan(out.close[r]))
        self.assertEqual(out["n"][r], 0.0)

    def test_straddling_bars_warn_w0909(self):
        t = grid("2024-11-25 09:00", "2024-11-25 16:00", "1h", NY)    # hourly bars at :00 on a 09:30 open
        with self.assertWarns(WeirWarning) as w:
            out = per_calendar("1D", "1h", calendar=NYSE_2024).backtest(t=t, x=np.ones(len(t)))
        self.assertIn("W0909", str(w.warning))
        self.assertIn("1D NYSE", str(w.warning))
        self.assertTrue(np.isnan(out["first"][0]))                    # 09:00 starts out of hours: no bucket
        self.assertEqual(out.closed[len(t) - 1], 1.0)                 # 15:00 ends at 16:00
        t = grid("2024-11-25 09:30", "2024-11-25 16:00", "30min", NY)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            per_calendar("1D", "30min", calendar=NYSE_2024).backtest(t=t, x=np.ones(len(t)))
        t = grid("2024-11-25 09:00", "2024-11-25 16:00", "30min", NY)  # out-of-hours bars that end at the open
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            per_calendar("1D", "30min", calendar=NYSE_2024).backtest(t=t, x=np.ones(len(t)))

    def test_bar_too_long_is_rejected(self):
        t = grid("2024-11-25 09:30", "2024-11-25 16:00", "30min", NY)
        with self.assertRaisesRegex(ValueError, "closer than the timeframe's bar"):
            per_calendar("1D", "1h", calendar=NYSE_2024).backtest(t=t, x=np.ones(len(t)))

    def test_a_row_past_the_tables_range_is_rejected(self):
        sig = per_calendar("1D", "30min", calendar=NYSE_2024)
        t = np.r_[grid("2024-12-31 09:30", "2024-12-31 16:00", "30min", NY),
                  grid("2025-01-02 09:30", "2025-01-02 10:00", "30min", NY)]
        with self.assertRaisesRegex(ValueError, r"row 13 .*outside the calendar of timeframe 1D NYSE"):
            sig.backtest(t=t, x=np.ones(len(t)))
        with self.assertRaisesRegex(ValueError, "row 0 .*outside the calendar"):
            sig.backtest(t=grid("2023-12-29 09:30", "2023-12-29 11:00", "30min", NY), x=np.ones(3))
        live = sig.live()
        with self.assertRaisesRegex(ValueError, "this update .*outside the calendar"):
            live.update(t=us("2023-12-29 09:30", NY), x=1.0)
        first = live.update(t=t[0], x=5.0)                              # the rejected update changed nothing
        self.assertEqual(first["first"], 5.0)
        for v in t[1:13]:
            live.update(t=v, x=1.0)
        before = kernel_state(live)
        with self.assertRaisesRegex(ValueError, "outside the calendar"):
            live.update(t=t[13], x=1.0)                                 # after the range ends
        self.assertEqual(kernel_state(live), before)                    # ... changed nothing
        with self.assertRaisesRegex(ValueError, "outside the calendar"):
            sig.live().warmup(t=t, x=np.ones(len(t)))
        panel = sig.live(universe=["A"])
        with self.assertRaisesRegex(ValueError, "outside the calendar"):
            panel.update(pd.Timestamp(int(t[13]), unit="us"), {"A": {"x": 1.0}})
        rows = [(pd.Timestamp(int(v), unit="us"), "A", 1.0) for v in t]
        df = pd.DataFrame(rows, columns=["t", "instrument", "x"]).set_index(["t", "instrument"])
        with self.assertRaisesRegex(ValueError, "row 13 .*outside the calendar"):
            sig.backtest(df)

    def test_explain_names_the_calendar(self):
        @signal
        def f(t: Time, x: Ratio) -> Ratio:
            day = timeframe("1D", calendar="FX", bar="1h")
            return rolling_mean(day.last(x), 5) - timeframe("4h", tz="Asia/Tokyo", bar="1h").so_far.max(x)
        text = f.explain()
        self.assertIn("rmean[1D FX](", text)
        self.assertIn("so_far[4h Asia/Tokyo].max(", text)

    def test_diagnostics(self):
        def bad(kw, spec="1D"):
            def f(t: Time, x: Ratio):
                return timeframe(spec, **kw).last(x)
            return f
        for spec, kw in [("1D", dict(bar="1h", calendar="FX", tz="Europe/London")),
                         ("1D", dict(bar="1h", calendar=NYSE_2024, tz="Europe/London")),
                         ("1D", dict(bar="1h", hours="overnight")), ("1D", dict(bar="1h", hours="extended")),
                         ("1D", dict(bar="1h", calendar="FX", hours="extended")),
                         ("1D", dict(bar="1h", calendar=42)), ("1M", dict(bar="1h")),
                         ("1h", dict(bar="25min", tz="Asia/Kolkata")), ("month", dict(bar="40D"))]:
            with self.subTest(spec=spec, kw=kw):
                self.assertEqual(codes(bad(kw, spec)), ["W0212"])
        for spec, kw in [("1D", dict(bar="1h", calendar="FX")), ("month", dict(bar="1h")),
                         ("1h", dict(bar="25min", calendar=NYSE_2024)),     # sessions needn't hold whole bars
                         ("1D", dict(bar="30min", calendar=NYSE_2024, hours="extended")),
                         ("1W", dict(bar="1h", tz="Pacific/Chatham"))]:
            with self.subTest(spec=spec, kw=kw):
                self.assertEqual(codes(bad(kw, spec)), [])

    def test_rust_and_save_work_since_phase_3(self):
        # phase 2 refused them (W0503); phase 3 saves the calendar over its whole range in IR 12
        sig = per_calendar("1D", "30min", calendar=NYSE_2024)
        text = sig.saved_ir()
        self.assertTrue(text.startswith("weir-ir 12\n") and "\ncalendar 0 " in text)
        self.assertEqual(sig.program_text(), text)
        t = grid("2024-11-25 09:30", "2024-11-25 16:00", "30min", NY)
        outs = [sig.backtest(t=t, x=np.arange(len(t), dtype=float), engine=e).to_numpy() for e in ENGINES]
        self.assertTrue(all(np.array_equal(o, outs[0], equal_nan=True) for o in outs))


# --- the oracles on random calendars -------------------------------------------------------------
class Oracles(unittest.TestCase):
    def random_case(self, seed):
        rng = random.Random(seed)
        nrng = np.random.default_rng(seed)
        year = rng.choice([2018, 2021, 2024])
        d0 = pd.Timestamp(f"{year}-{rng.choice(['02-20', '03-10', '09-25', '10-15'])}") + \
            pd.Timedelta(days=rng.randrange(0, 10))
        d1 = d0 + pd.Timedelta(days=rng.randrange(25, 45))
        desc = random_desc(rng, d0, d1)
        cal = describe(desc)
        sessions = oracle_sessions(desc, d0 - pd.Timedelta(days=3), d1 + pd.Timedelta(days=3))
        bar = rng.choice([15 * MIN, 30 * MIN])
        start = rng.choice(["open", "mid", "out_of_hours"])   # how the stream starts (D5)
        t, x = session_rows([s for s in sessions if d0 <= pd.Timestamp(EPOCH_DAY) + pd.Timedelta(days=s[4]) <= d1],
                            bar, nrng, drop=rng.choice([0.0, 0.05]), mid_start=start == "mid",
                            start_out_of_hours=start == "out_of_hours")
        return desc, cal, sessions, bar, t, x

    def test_completed_and_so_far_bars_on_random_session_calendars(self):
        for seed in range(20):
            desc, cal, sessions, bar, t, x = self.random_case(seed)
            for spec in ("1D", "1W", "2h"):
                with self.subTest(seed=seed, shape=desc["shape"], tz=desc["tz"], spec=spec):
                    period = 2 * H if spec == "2h" else spec
                    check_oracles(t, x, oracle_session_buckets(sessions, period), spec, bar, calendar=cal)

    def test_random_cases_cover_starts_and_shapes(self):
        shapes, starts = set(), set()
        for seed in range(20):
            desc, cal, sessions, bar, t, x = self.random_case(seed)
            shapes.add(desc["shape"])
            k, partial = rows_in(oracle_session_buckets(sessions, "1D"), t)
            starts.add("out of hours" if k[0] < 0 else ("partial" if partial >= 0 else "at the open"))
        self.assertEqual(starts, {"out of hours", "partial", "at the open"})
        self.assertEqual(shapes, {"day", "break", "overnight", "overnight_break", "rolling"})

    def test_the_table_matches_the_independent_session_builder(self):
        for seed in range(40):
            rng = random.Random(seed)
            d0 = pd.Timestamp(f"{rng.choice([2005, 2015, 2024])}-01-01")
            d1 = d0 + pd.Timedelta(days=400)
            desc = random_desc(rng, d0, d1)
            cal = describe(desc)
            sessions = oracle_sessions(desc, d0, d1)
            for spec in ("1D", "1h", "month"):
                with self.subTest(seed=seed, spec=spec):
                    want = oracle_session_buckets(sessions, H if spec == "1h" else spec)
                    got = cal.table(spec).arrays(want[0][0], want[1][-1])
                    m = (got[0] >= want[0][0]) & (got[1] <= want[1][-1])
                    if spec == "month":
                        m &= (got[2] >= daynum(d0)) & (got[2] < daynum(d1.replace(day=1)))
                        w = want[2] < daynum(d1.replace(day=1))
                        want = tuple(v[w] for v in want)
                    for g, w in zip(got, want):
                        self.assertTrue(same(g[m], w))

    def test_completed_and_so_far_bars_on_local_days(self):
        for seed, (tz, spec, bar) in enumerate([("America/New_York", "1D", H), ("Australia/Lord_Howe", "1D", 30 * MIN),
                                                ("America/Sao_Paulo", "4h", H), ("Europe/London", "1W", 4 * H),
                                                ("Asia/Kathmandu", "1h", 15 * MIN), ("Pacific/Chatham", "month", 4 * H),
                                                ("America/St_Johns", "12h", 30 * MIN)]):
            nrng = np.random.default_rng(seed)
            start = us("2024-10-01") if spec != "month" else us("2024-01-15")
            n = 24 * 60 * MIN // bar * (120 if spec == "month" else 60)
            t = start + bar * np.arange(n)
            t = t[nrng.random(n) >= 0.05].astype(np.float64)
            x = np.round(100 + np.cumsum(nrng.normal(0, 1, len(t))), 1)
            x[nrng.random(len(t)) < 0.05] = np.nan
            period = {"4h": 4 * H, "1h": H, "12h": 12 * H}.get(spec, spec)
            with self.subTest(tz=tz, spec=spec):
                check_oracles(t, x, oracle_local_buckets(tz, period, t.min(), t.max()), spec, bar, tz=tz)

    @needs_xc
    def test_completed_and_so_far_bars_on_exchange_calendars(self):
        for code, tz, bar in (("XNYS", NY, 30 * MIN), ("CMES", CHI, H), ("XLON", "Europe/London", 30 * MIN)):
            xcal = xc.get_calendar(code)
            s = xcal.schedule.loc["2024-01-01":"2024-06-30"]
            sessions = [(int(pd.Timestamp(o).as_unit("ns").value // 1000), int(pd.Timestamp(c).as_unit("ns").value
                                                                                // 1000), None, None, daynum(lab))
                        for lab, o, c in zip(s.index, s.open, s.close)]
            nrng = np.random.default_rng(7)
            data = [r for r in sessions if daynum("2024-02-15") <= r[4] <= daynum("2024-05-15")]
            t, x = session_rows(data, bar, nrng, mid_start=True)
            for spec in ("1D", "1W", "month"):
                with self.subTest(code=code, spec=spec):
                    check_oracles(t, x, oracle_session_buckets(sessions, spec), spec, bar, calendar=code)


# --- invariants between timeframes on one calendar -------------------------------------------------
def unions_signal(cal, bar):
    b = f"{bar // MIN}min"

    @signal
    def unions(t: Time, x: Ratio) -> {"dmax": Ratio, "dclosed": Bool, "ddate": Ratio, "wmax": Ratio, "wclosed": Bool,
                                      "wdate": Ratio, "mmax": Ratio, "mclosed": Bool, "mdate": Ratio,
                                      "dcount": Ratio, "hcount": Ratio}:
        day, week = timeframe("1D", calendar=cal, bar=b), timeframe("1W", calendar=cal, bar=b)
        month, hour = timeframe("month", calendar=cal, bar=b), timeframe("1h", calendar=cal, bar=b)
        return {"dmax": day.max(x), "dclosed": day.closed, "ddate": day.date,
                "wmax": week.max(x), "wclosed": week.closed, "wdate": week.date,
                "mmax": month.max(x), "mclosed": month.closed, "mdate": month.date,
                "dcount": day.so_far.count(x), "hcount": hour.so_far.count(x)}
    return unions


def check_unions(cal, t, x, bar):
    """A week's max is the max of its days' maxes, a month's likewise, and a row counts in a day
    exactly when it counts in one of the day's hours: weeks and months are unions of sessions,
    and a day is its session less its break (§3.2)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        out = unions_signal(cal, bar).backtest(t=t, x=x)
    days = out[out.dclosed == 1.0][["ddate", "dmax"]]
    dates = pd.to_datetime(days.ddate.to_numpy().astype(np.int64), unit="D")
    for flag, val, key, freq in (("wclosed", "wmax", "wdate", "W-SUN"), ("mclosed", "mmax", "mdate", "M")):
        closes = out[out[flag] == 1.0]
        assert len(closes), f"no {val} closed"
        for _, row in closes.iterrows():
            per = pd.Timestamp(int(row[key]), unit="D").to_period(freq)
            want = days.dmax[(dates.to_period(freq) == per)].to_numpy()
            want = np.nanmax(want) if len(want) and not np.isnan(want).all() else np.nan
            assert same([row[val]], [want]), f"{val} of {per} is not the max of its days' max"
    after = np.flatnonzero(out.dclosed.to_numpy() == 1.0)[0] + 1    # past the stream's first, maybe partial, day
    d, h = out.dcount.to_numpy()[after:], out.hcount.to_numpy()[after:]
    assert np.array_equal(np.isnan(d), np.isnan(h)), "a row counts in a day but in none of its hours, or back"


def union_cases(n=10):
    for seed in range(n):
        rng = random.Random(500 + seed)
        nrng = np.random.default_rng(500 + seed)
        d0 = pd.Timestamp(f"{rng.choice([2019, 2024])}-{rng.choice(['02-25', '09-20', '10-20'])}")
        d1 = d0 + pd.Timedelta(days=75)
        desc = random_desc(rng, d0, d1)
        cal = describe(desc)
        sessions = cal.sessions(d0.date(), d1.date())
        bar = 30 * MIN
        t, x = session_rows(sessions, bar, nrng, drop=0.0, drop_last=0.3, drop_sessions=0.03, out_of_hours=0.3,
                            nan=0.0, start_out_of_hours=True)
        x[np.isnan(lookup(cal.table("1h"), t)[0])] = 999.0          # rows between sessions: count nowhere
        yield seed, desc, cal, t, x, bar


class Unions(unittest.TestCase):
    def test_weeks_and_months_are_unions_of_sessions(self):
        for seed, desc, cal, t, x, bar in union_cases():
            with self.subTest(seed=seed, shape=desc["shape"]):
                check_unions(cal, t, x, bar)

    @needs_xc
    def test_on_exchange_calendars(self):
        for code in ("XNYS", "CMES", "XHKG"):
            with self.subTest(code=code):
                cal = calendars.resolve(code)
                sessions = cal.sessions(dt.date(2024, 2, 26), dt.date(2024, 5, 31))
                t, x = session_rows(sessions, 30 * MIN, np.random.default_rng(3), drop=0.0, out_of_hours=0.3,
                                    nan=0.0, start_out_of_hours=True)
                x[np.isnan(lookup(cal.table("1h"), t)[0])] = 999.0
                check_unions(code, t, x, 30 * MIN)

    def test_a_row_between_sessions_counts_in_no_bar(self):
        t = np.r_[grid("2024-03-04 09:30", "2024-03-04 16:00", "30min", NY), us("2024-03-05 18:00", NY),
                  grid("2024-03-06 09:30", "2024-03-06 16:00", "30min", NY)]
        x = np.ones(len(t))
        x[13] = 999.0                                                   # Tuesday 18:00, post-market
        for spec in ("1D", "1W", "month"):
            with self.subTest(spec=spec):
                self.assertTrue(np.isnan(accessor(spec, 30 * MIN, "max", so_far=True, calendar=NYSE_2024)
                                         .backtest(t=t, x=x)[13]))
        brk = Calendar.session("Asia/Hong_Kong", "09:30", "16:00", breaks=("12:00", "13:00"), start="2024-01-01",
                               end="2024-12-31")
        t = grid("2024-03-04 09:30", "2024-03-04 16:00", "30min", "Asia/Hong_Kong")
        x = np.where((t >= us("2024-03-04 12:00", "Asia/Hong_Kong")) & (t < us("2024-03-04 13:00", "Asia/Hong_Kong")),
                     50.0, 1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", WeirWarning)
            for spec in ("1D", "1h", "1W"):
                with self.subTest(spec=spec):
                    got = accessor(spec, 30 * MIN, "max", so_far=True, calendar=brk).backtest(t=t, x=x)
                    self.assertTrue(np.isnan(got[x == 50.0]).all())     # the lunch break counts nowhere
                    self.assertEqual(np.nanmax(got), 1.0)


# --- the guarantees on random programs drawing calendars ------------------------------------------
def draw_calendar(seed):
    """A random calendar for random programs, with the sessions to generate data on."""
    rng = random.Random(10_000 + seed)
    options = ["24/7", "FX", "session", "random", "random"] + (["exchange"] if xc is not None else [])
    which = rng.choice(options)
    if which == "24/7":
        tz = rng.choice(ZONES[1:])
        spec, bar = rng.choice([("1h", 15 * MIN), ("4h", H), ("1D", H), ("1W", 4 * H), ("month", 4 * H)])
        return dict(kw=dict(tz=tz), spec=spec, bar=bar, cal=calendars.continuous(tz))
    if which == "FX":
        spec, bar = rng.choice([("1D", H), ("4h", H), ("1W", H)])
        return dict(kw=dict(calendar="FX"), spec=spec, bar=bar, cal=calendars.fx())
    if which == "session":
        cal = Calendar.session(rng.choice(SESSION_ZONES), "09:30", "16:00", holidays=["2024-03-29", "2024-11-28"],
                               early_closes={"2024-11-29": "13:00"}, start="2023-01-01", end="2025-12-31")
        spec, bar = rng.choice([("1D", 30 * MIN), ("1h", 30 * MIN), ("1W", 30 * MIN)])
        return dict(kw=dict(calendar=cal), spec=spec, bar=bar, cal=cal)
    if which == "exchange":
        code = rng.choice(["XNYS", "CMES", "XLON"])
        spec, bar = rng.choice([("1D", 30 * MIN), ("1h", 30 * MIN), ("1W", H)])
        return dict(kw=dict(calendar=code), spec=spec, bar=bar, cal=calendars.resolve(code))
    d0 = pd.Timestamp("2024-01-01")
    desc = random_desc(rng, d0, d0 + pd.Timedelta(days=365))
    cal = describe(desc, start="2023-01-01", end="2025-12-31")
    spec, bar = rng.choice([("1D", 30 * MIN), ("2h", 30 * MIN), ("1W", 30 * MIN)])
    return dict(kw=dict(calendar=cal), spec=spec, bar=bar, cal=cal)


WINDOWS = {"1h": "3h", "2h": "6h", "4h": "12h", "1D": "3d", "1W": "21d", "month": "70d"}


def calendar_program(seed):
    c = draw_calendar(seed)
    return random_program(seed, lambda rng: (c["spec"], c["bar"], c["kw"], WINDOWS[c["spec"]])), c


def calendar_data(seed, c):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(str(rng.choice(["2024-02-26", "2024-03-04", "2024-10-21", "2024-03-27", "2024-11-18"])))
    days = 120 if c["spec"] == "month" else (40 if c["spec"] == "1W" else 14)
    bar = c["bar"]
    if c["cal"].kind == "24/7":
        n = int(days * D // bar)
        t0 = us(start) + bar * int(rng.integers(0, 24 * H // bar))
        sessions = [(t0, t0 + n * bar, None, None, 0.0)]
    else:
        sessions = c["cal"].sessions(start.date(), (start + pd.Timedelta(days=days)).date())
    t, a = session_rows(sessions, bar, rng, drop=float(rng.choice([0.0, 0.05, 0.2])), out_of_hours=0.15,
                        drop_sessions=0.0 if c["cal"].kind == "24/7" else 0.05, mid_start=rng.random() < 0.6)
    if len(t) > 1500:
        t, a = t[:1500], a[:1500]
    b = np.round(rng.normal(0, 1, len(t)), 0)
    b[rng.random(len(t)) < 0.05] = np.nan
    return t, a, b


def calendar_cases():
    for seed in range(N_RANDOM):
        sig, c = calendar_program(seed)
        yield seed, sig, calendar_data(seed, c)


class Guarantees(unittest.TestCase):
    def setUp(self):
        self._warnings = warnings.catch_warnings()
        self._warnings.__enter__()
        warnings.simplefilter("ignore", WeirWarning)

    def tearDown(self):
        self._warnings.__exit__(None, None, None)

    def test_backtest_equals_live(self):
        for seed, sig, data in calendar_cases():
            with self.subTest(seed=seed):
                check_batch_equals_live(sig, *data)

    def test_prefixes_equal_the_full_backtest(self):
        for seed, sig, data in calendar_cases():
            with self.subTest(seed=seed):
                check_prefixes(sig, *data, seed=seed)

    def test_no_lookahead(self):
        for seed, sig, data in calendar_cases():
            with self.subTest(seed=seed):
                check_causality(sig, *data, seed=seed)

    def test_generator_covers_calendars(self):
        kinds = set()
        for seed in range(N_RANDOM):
            sig, c = calendar_program(seed)
            tf = next(n for n in sig.ir.nodes if n.op == "tf")
            self.assertGreaterEqual(tf.params[5], 0.0)
            kinds.add(c["cal"].kind if c["cal"].name not in ("FX",) else "FX")
            kinds.add(c["spec"])
        for want in ("24/7", "sessions", "FX", "1D", "1W"):
            self.assertIn(want, kinds)


# --- planted bugs (§6), each caught by the test meant to catch it ---------------------------------
class PlantedBugs(unittest.TestCase):
    """Planted in ``calendars.py`` and checked on the Python reference engine (a saved table is the same
    table, so Rust would see the same bug: see `test_timeframes_rust`)."""

    def setUp(self):
        python_only(self)

    def assert_caught(self, check, *args):
        with self.assertRaises(AssertionError):
            check(*args)

    def planted(self, *patches):
        """Patch ``calendars.py`` and rebuild every table with the bug; rebuild them again after."""
        class Ctx:
            def __enter__(ctx):
                for p in patches:
                    p.start()
                calendars.clear_cache()

            def __exit__(ctx, *exc):
                for p in reversed(patches):
                    p.stop()
                calendars.clear_cache()
        return Ctx()

    def test_a_futures_session_assigned_to_its_calendar_date(self):
        fx_case = BuiltIns("test_fx_sessions_are_labelled_by_the_day_they_end")
        cme_case = CME("test_sunday_evening_belongs_to_monday")
        week_case = CME("test_the_week_closes_on_friday_at_1600")
        for case in (fx_case, cme_case, week_case):
            case.calendars_to_test = [CME_2024]
            getattr(case, case._testMethodName)()
        bug = mock.patch.object(calendars, "trading_date", lambda open_day, close_day: open_day)
        with self.planted(bug):
            self.assert_caught(fx_case.test_fx_sessions_are_labelled_by_the_day_they_end)   # the calendar test
            self.assert_caught(cme_case.test_sunday_evening_belongs_to_monday)              # the CME hand case
            self.assert_caught(week_case.test_the_week_closes_on_friday_at_1600)

    def test_a_half_day_closed_at_the_regular_close(self):
        case = Oracles("test_completed_and_so_far_bars_on_random_session_calendars")

        def check():
            for seed in (0, 1, 2, 3):
                desc, cal, sessions, bar, t, x = case.random_case(seed)
                check_oracles(t, x, oracle_session_buckets(sessions, "1D"), "1D", bar, ("last",), calendar=cal)
        check()
        bug = mock.patch.object(calendars.Calendar, "early_close", staticmethod(lambda early, regular: regular))
        with self.planted(bug):
            self.assert_caught(check)                                                    # the oracle

    def test_weeks_as_one_continuous_span(self):
        cases = list(union_cases(4))
        for _, _, cal, t, x, bar in cases:
            check_unions(cal, t, x, bar)

        def check():
            for _, _, cal, t, x, bar in cases:
                check_unions(cal, t, x, bar)
        bug = mock.patch.object(calendars, "group_parts", lambda parts: [(parts[0][0], parts[-1][1])])
        with self.planted(bug):
            self.assert_caught(check)                                                    # the union invariant

    def test_a_stream_starting_out_of_hours_drops_the_next_bucket(self):
        case = Oracles("test_completed_and_so_far_bars_on_random_session_calendars")
        seeds = [s for s in range(20) if rows_in(oracle_session_buckets(case.random_case(s)[2], "1D"),
                                                 case.random_case(s)[4])[0][0] < 0]
        self.assertTrue(seeds)

        def check():
            for seed in seeds:
                desc, cal, sessions, bar, t, x = case.random_case(seed)
                check_oracles(t, x, oracle_session_buckets(sessions, "1D"), "1D", bar, ("first",), calendar=cal)
        check()
        real = engine_py.Tf.step

        def step(self, x, t):  # the first row out of hours makes the next bucket partial
            first = not self.started
            out = real(self, x, t)
            if first and self.table is not None and not self.open:
                self.counting = False
            if not self.counting and not self.open:  # no row is taken as one before the next bucket's start
                self.cursor_t = np.inf
            return out
        with mock.patch.object(engine_py.Tf, "step", step):
            self.assert_caught(check)                                                    # the random oracle

    def test_dst_with_a_fixed_offset(self):
        real = calendars.instant

        def fixed(day, tod, z):  # the zone's offset on 1 January, all year
            jan = _dt_offset(z, day.year)
            naive = dt.datetime(day.year, day.month, day.day) + tod
            return int((naive - jan - dt.datetime(1970, 1, 1)) // dt.timedelta(microseconds=1))
        zones = ["America/New_York", "Australia/Lord_Howe", "America/Sao_Paulo"]
        check_local_buckets(zones, ("1h", "1D"))
        with self.planted(mock.patch.object(calendars, "instant", fixed)):
            self.assert_caught(check_local_buckets, zones, ("1h", "1D"))                 # the calendar tests
        self.assertIs(calendars.instant, real)


def _dt_offset(z, year):
    return dt.datetime(year, 1, 1, 12, tzinfo=z).utcoffset()


if __name__ == "__main__":
    unittest.main()
