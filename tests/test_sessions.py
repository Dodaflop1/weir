"""Sessions (#3 phase 3): `session_open` and `session_close` read the clock
(decision D4), never the next row. They are checked against a per-element
definition written with `zoneinfo`, on irregular timestamps across DST in
many zones; they keep the guarantees (backtest == live, Rust == Python,
causality, including in the timestamps); and the data-peeking form, "the next
row starts a new day", is compile error W0105."""

import datetime as dt
import os
import sys
import unittest
import warnings
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

os.environ["NO_COLOR"] = "1"
HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import (Bool, Price, Ratio, Time, hours, lag, lead, local_date, session_close, session_open,  # noqa: E402
                  signal, weekday, where)
from weir.clock import calendar_field  # noqa: E402
from test_guarantees import same  # noqa: E402
from test_time import EPOCH, ZONES, codes, irregular_times, transitions  # noqa: E402

try:
    import exchange_calendars as xcals
except ImportError:
    xcals = None

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
NY = "America/New_York"


def reference(us, tz, at, bar_us=0):
    """Per element, from the definition: true on the first bar of each local day
    whose start plus ``bar_us`` reaches the local time ``at`` ("HH:MM")."""
    z = ZoneInfo(tz)
    h, m = map(int, at.split(":"))
    at_us = (h * 60 + m) * 60_000_000
    out, day, done = [], None, False
    for u in us:
        loc = (EPOCH + dt.timedelta(microseconds=int(u))).astimezone(z)
        tod = ((loc.hour * 60 + loc.minute) * 60 + loc.second) * 1_000_000 + loc.microsecond
        if loc.date() != day:
            day, done = loc.date(), False
        hit = tod + bar_us >= at_us and not done
        done = done or tod + bar_us >= at_us
        out.append(1.0 if hit else 0.0)
    return np.array(out)


def make(tz, open_at, close_at, bar):
    @signal
    def sessions(t: Time) -> {"open": Ratio, "close": Ratio}:
        return {"open": where(session_open(t, open_at, tz), 1.0, 0.0),
                "close": where(session_close(t, close_at, tz, bar=bar), 1.0, 0.0)}
    return sessions


def regular_hours(days=400, start="2024-01-01", early_close=()):
    """New York regular-hours bar starts, hourly from 09:30 (Yahoo's bars)."""
    idx = []
    for d in pd.bdate_range(start, periods=days):
        s = d.strftime("%Y-%m-%d")
        idx += list(pd.date_range(f"{s} 09:30", f"{s} {'13:00' if s in early_close else '16:00'}", freq="1h",
                                  inclusive="left", tz=NY))
    return pd.DatetimeIndex(idx)


class Definition(unittest.TestCase):
    def test_time_of_day_matches_zoneinfo(self):
        rng = np.random.default_rng(1)
        for tz in ZONES:
            edges = transitions(tz, years=range(2020, 2027))
            us = np.sort(np.r_[[e + d for e in edges for d in (-1, 0, 1, 1800e6)],
                               rng.uniform(1.6e15, 1.8e15, 300).round()])
            z = ZoneInfo(tz)
            want = []
            for u in us:
                loc = (EPOCH + dt.timedelta(microseconds=int(u))).astimezone(z)
                want.append(((loc.hour * 60 + loc.minute) * 60 + loc.second) * 1e6 + loc.microsecond)
            with self.subTest(tz=tz):
                self.assertTrue(same(calendar_field("time_of_day", tz, us), want))

    def test_matches_the_definition_on_irregular_times_across_dst(self):
        cases = [(NY, "09:30", "16:00", "1h", 3_600_000_000), ("Europe/London", "08:00", "16:30", "30min", 1_800_000_000),
                 ("Australia/Lord_Howe", "10:00", "16:00", "15min", 900_000_000),
                 ("Asia/Kolkata", "09:15", "15:30", "5min", 300_000_000), ("UTC", "00:00", "23:59", "1min", 60_000_000)]
        n_open = n_close = 0
        for k, (tz, o, c, bar, bar_us) in enumerate(cases):
            for seed in range(3):
                t = irregular_times(4000, seed=10 * k + seed, start="2024-02-20")
                s = make(tz, o, c, bar)
                want_o, want_c = reference(t, tz, o), reference(t, tz, c, bar_us)
                for engine in ENGINES:
                    got = s.backtest(t=t, engine=engine)
                    with self.subTest(tz=tz, seed=seed, engine=engine):
                        self.assertTrue(same(got["open"], want_o))
                        self.assertTrue(same(got["close"], want_c))
                    live = s.live(engine=engine)
                    ticks = np.array([list(live.update(t=u).values()) for u in t[:600]])
                    self.assertTrue(same(ticks, np.c_[want_o[:600], want_c[:600]]))
                n_open += int(want_o.sum())
                n_close += int(want_c.sum())
        self.assertGreater(min(n_open, n_close), 400)

    def test_regular_hours_last_bar_is_the_one_ending_at_the_close(self):
        idx = regular_hours(early_close={"2024-07-03", "2024-11-29"})
        s = make(NY, "09:30", "16:00", "1h")
        got = s.backtest(t=idx)
        ny = idx.tz_convert(NY)
        day = ny.normalize()
        next_row_new_day = np.r_[day[1:] != day[:-1], True]
        first = np.r_[True, day[1:] != day[:-1]]
        self.assertTrue((got["open"].to_numpy() == first).all())
        # the same as "the next row is a new day", except on the early-close days
        differ = np.flatnonzero((got["close"].to_numpy() == 1.0) != next_row_new_day)
        self.assertEqual(list(ny[differ].strftime("%Y-%m-%d %H:%M")), ["2024-07-03 12:30", "2024-11-29 12:30"])
        self.assertTrue((ny[got["close"].to_numpy() == 1.0].strftime("%H:%M") == "15:30").all())

    def test_bar_length_and_the_first_bar_reaching_the_time(self):
        idx = pd.DatetimeIndex(pd.to_datetime(["2024-03-04 09:00", "2024-03-04 09:45", "2024-03-04 15:30",
                                               "2024-03-04 15:45", "2024-03-04 16:00", "2024-03-05 16:15"])
                               .tz_localize(NY))
        for bar, want in [("15min", [0, 0, 0, 1, 0, 1]), ("30min", [0, 0, 1, 0, 0, 1]), (hours(1), [0, 0, 1, 0, 0, 1])]:
            got = make(NY, "09:30", "16:00", bar).backtest(t=idx)
            with self.subTest(bar=bar):
                self.assertEqual(list(got["close"]), want)
                self.assertEqual(list(got["open"]), [0, 1, 0, 0, 0, 1])


HALF_DAYS = {"2024-07-03", "2024-11-29", "2024-12-24"}


def ny_calendar():
    return weir.Calendar.session(NY, "09:30", "16:00", early_closes={d: "13:00" for d in HALF_DAYS},
                                 start="2023-06-01", end="2025-12-31")


def calendar_close(cal, bar="1h"):
    @signal
    def closes(t: Time) -> {"close": Ratio}:
        return {"close": where(session_close(t, bar=bar, calendar=cal), 1.0, 0.0)}
    return closes


class CalendarClose(unittest.TestCase):
    """`session_close(t, bar=, calendar=)` (LUC-115): each session closes at the
    calendar's own close, so a half day closes on its 12:30 bar instead of
    having no close at all."""

    def run_all(self, s, idx):
        """The backtest on every engine and live, checked to agree; returns it."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", weir.WeirWarning)  # W0909: the 15:30 bar runs past 16:00
            outs = [s.backtest(t=idx, engine=engine)["close"].to_numpy() for engine in ENGINES]
            for engine in ENGINES:
                live = s.live(engine=engine)
                ticks = np.array([live.update(t=u)["close"] for u in idx])
                self.assertTrue(same(ticks, outs[0]), engine)
        for o in outs:
            self.assertTrue(same(o, outs[0]))
        return outs[0]

    def test_half_days_close_on_their_last_bar(self):
        idx = regular_hours(days=300, early_close=HALF_DAYS)
        got = self.run_all(calendar_close(ny_calendar()), idx)
        ny = idx.tz_convert(NY)
        day = ny.normalize()
        next_row_new_day = np.r_[day[1:] != day[:-1], True]
        # on regular-hours data, exactly "the next row starts a new day", half days included
        self.assertTrue((got == next_row_new_day).all())
        early = ny[(got == 1.0) & (ny.strftime("%H:%M") != "15:30")]
        self.assertEqual(sorted(early.strftime("%Y-%m-%d %H:%M")),
                         ["2024-07-03 12:30", "2024-11-29 12:30", "2024-12-24 12:30"])

    def test_a_fixed_close_time_has_no_close_on_half_days(self):
        idx = regular_hours(days=300, early_close=HALF_DAYS)
        fixed = make(NY, "09:30", "16:00", "1h").backtest(t=idx)["close"].to_numpy()
        got = self.run_all(calendar_close(ny_calendar()), idx)
        ny = idx.tz_convert(NY)
        self.assertEqual(sorted(ny[got != fixed].strftime("%Y-%m-%d %H:%M")),
                         ["2024-07-03 12:30", "2024-11-29 12:30", "2024-12-24 12:30"])

    def test_missing_last_bars_never_close_on_the_next_session(self):
        """A session whose last bars are missing closes on the next session's
        first row (the timeframe's rule); that row is not a session close, and
        the earlier rows never learn the bars are missing."""
        idx = regular_hours(days=10)
        ny = idx.tz_convert(NY)
        drop = (ny.strftime("%Y-%m-%d") == "2024-01-03") & (ny.strftime("%H:%M") >= "14:30")
        got = self.run_all(calendar_close(ny_calendar()), idx[~drop])
        kept = ny[~drop]
        self.assertFalse(((kept.strftime("%Y-%m-%d") == "2024-01-03") & (got == 1.0)).any())
        self.assertEqual(got[list(kept).index(pd.Timestamp("2024-01-04 09:30", tz=NY))], 0.0)
        self.assertEqual(int(got.sum()), 9)

    def test_before_the_first_close_it_is_false_not_nan(self):
        got = self.run_all(calendar_close(ny_calendar()), regular_hours(days=3))
        self.assertEqual(list(got[:7]), [0, 0, 0, 0, 0, 0, 1])

    def fired(self, idx, got):
        return list(idx.tz_convert(NY)[got == 1.0].strftime("%Y-%m-%d %H:%M"))

    def test_a_stream_starting_mid_session_closes_its_first_session(self):
        """Review of #147: the first session seen only in part (data from 12:30,
        a live process started at 11:00) still closes, as the fixed-time form does."""
        idx = regular_hours(days=3)
        for start in ("2024-01-01 12:30", "2024-01-01 11:30"):
            part = idx[idx >= pd.Timestamp(start, tz=NY)]
            got = self.run_all(calendar_close(ny_calendar()), part)
            fixed = make(NY, "09:30", "16:00", "1h").backtest(t=part)["close"].to_numpy()
            with self.subTest(start=start):
                self.assertEqual(self.fired(part, got), ["2024-01-01 15:30", "2024-01-02 15:30", "2024-01-03 15:30"])
                self.assertTrue((got == fixed).all())

    def test_a_stream_starting_on_the_last_bar_closes_there(self):
        idx = regular_hours(days=3)
        part = idx[idx >= pd.Timestamp("2024-01-01 15:30", tz=NY)]
        got = self.run_all(calendar_close(ny_calendar()), part)
        self.assertEqual(self.fired(part, got)[0], "2024-01-01 15:30")
        self.assertEqual(got[0], 1.0)

    def test_a_half_day_seen_in_part_closes_on_its_last_bar(self):
        idx = regular_hours(days=300, early_close=HALF_DAYS)
        part = idx[idx >= pd.Timestamp("2024-07-03 11:30", tz=NY)]
        got = self.run_all(calendar_close(ny_calendar()), part)
        self.assertEqual(self.fired(part, got)[0], "2024-07-03 12:30")

    def test_a_lane_listing_mid_session_closes_its_first_session(self):
        idx = regular_hours(days=3)
        rows = [(u, "OLD") for u in idx] + [(u, "NEW") for u in idx if u >= pd.Timestamp("2024-01-01 12:30", tz=NY)]
        panel = pd.DataFrame({"timestamp": [u for u, _ in rows], "instrument": [i for _, i in rows]})
        panel = panel.sort_values(["timestamp", "instrument"]).set_index(["timestamp", "instrument"])
        panel["x"] = 1.0
        cal = ny_calendar()

        @signal
        def closes(t: Time, x: Ratio) -> Ratio:
            return where(session_close(t, bar="1h", calendar=cal), x, 0.0)

        @signal
        def fixed(t: Time, x: Ratio) -> Ratio:
            return where(session_close(t, "16:00", NY, bar="1h"), x, 0.0)

        want = fixed.backtest(panel)
        for engine in ENGINES:
            got = closes.backtest(panel, engine=engine)
            with self.subTest(engine=engine):
                self.assertEqual(got.xs("NEW", level=1).loc[pd.Timestamp("2024-01-01 15:30", tz=NY)], 1.0)
                self.assertTrue((got.to_numpy() == want.to_numpy()).all())
            live = closes.live(universe=["OLD", "NEW"], engine=engine)
            for ts, g in panel.groupby(level=0):
                out = live.update(ts, {inst: {"x": 1.0} for inst in g.index.get_level_values(1)})
                for inst, v in out.items():
                    self.assertEqual(v, got.loc[(ts, inst)], (engine, ts, inst))

    def test_rows_outside_the_session_are_false_not_nan(self):
        """Pre- and post-market rows are in no session: never a close, and never NaN."""
        days = ["2024-01-02", "2024-01-03", "2024-07-03"]
        idx = pd.DatetimeIndex([pd.Timestamp(f"{d} {h}", tz=NY) for d in days
                                for h in ("07:30", "08:30", "09:30", "11:30", "12:30", "15:30", "16:30", "17:30")])
        got = self.run_all(calendar_close(ny_calendar()), idx)
        self.assertFalse(np.isnan(got).any())
        self.assertEqual(self.fired(idx, got), ["2024-01-02 15:30", "2024-01-03 15:30", "2024-07-03 12:30"])

    def test_no_timeframe_rules_apply(self):
        """Built from calendar fields, not a timeframe: no W0909 (W0244 covers bars running past the close),
        and rows closer than `bar` are allowed."""
        idx = regular_hours(days=5)
        with warnings.catch_warnings():
            warnings.simplefilter("error", weir.WeirWarning)
            calendar_close(ny_calendar()).backtest(t=idx)
        dense = pd.DatetimeIndex(sorted(set(idx) | {u + pd.Timedelta("30min") for u in idx}))
        got = calendar_close(ny_calendar()).backtest(t=dense)["close"].to_numpy()
        self.assertEqual(self.fired(dense, got)[0], "2024-01-01 15:00")

    @unittest.skipIf(xcals is None, "exchange_calendars is not installed")
    def test_exchange_calendar(self):
        xnys = xcals.get_calendar("XNYS", start="2024-01-01", end="2024-12-31")
        closes = xnys.schedule["close"].dt.tz_convert(NY)
        idx = pd.DatetimeIndex([b for o, c in zip(xnys.schedule["open"].dt.tz_convert(NY), closes)
                                for b in pd.date_range(o, c, freq="1h", inclusive="left")])
        got = self.run_all(calendar_close("XNYS"), idx)
        ny = idx.tz_convert(NY)
        self.assertEqual(sorted(ny[(got == 1.0) & (ny.strftime("%H:%M") != "15:30")].strftime("%Y-%m-%d %H:%M")),
                         ["2024-07-03 12:30", "2024-11-29 12:30", "2024-12-24 12:30"])
        self.assertEqual(int(got.sum()), len(closes))

    def test_market_on_close_exit_on_a_half_day(self):
        from weir import Orders, strategy

        cal = ny_calendar()

        @strategy
        def moc(t: Time, open: Price, high: Price, low: Price, close: Price):
            return Orders(entry=session_open(t, "09:30", NY), exit_on_close=session_close(t, bar="1h", calendar=cal))

        idx = regular_hours(days=150, early_close=HALF_DAYS)
        px = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5}, index=idx)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", weir.WeirWarning)
            trades = moc.backtest(px).trades
        exits = pd.DatetimeIndex(trades["exit_time"]).tz_convert(NY)
        self.assertIn("2024-07-03 12:30", list(exits.strftime("%Y-%m-%d %H:%M")))

    def test_errors(self):
        cal = ny_calendar()

        def both(t: Time):
            return where(session_close(t, "16:00", NY, bar="1h", calendar=cal), 1.0, 0.0)

        def neither(t: Time):
            return where(session_close(t, bar="1h"), 1.0, 0.0)

        def unknown(t: Time):
            return where(session_close(t, bar="1h", calendar="NOPE"), 1.0, 0.0)

        def lagged_t(t: Time):
            return where(session_close(lag(t, 1), bar="1h", calendar=cal), 1.0, 0.0)

        # since LUC-119 it saves (IR 24), the calendar's session table in the file
        self.assertIn("\nsessions 0 ", calendar_close(cal).saved_ir())
        with self.assertRaises(ValueError):   # outside the calendar's range (2023-06 to 2025)
            calendar_close(cal).backtest(t=pd.DatetimeIndex([pd.Timestamp("2026-03-02 10:30", tz=NY)]))

        for fn, code in [(both, "W0301"), (neither, "W0301"), (unknown, "W0212"), (lagged_t, "W0206")]:
            with self.subTest(fn.__name__):
                self.assertEqual(codes(fn), [code])


def close_signal(cal=None, tz=NY):
    @signal
    def closes(t: Time) -> Ratio:
        if cal is not None:
            return where(session_close(t, bar="1h", calendar=cal), 1.0, 0.0)
        return where(session_close(t, "16:00", tz, bar="1h"), 1.0, 0.0)
    return closes


def close_strategy(cal=None, tz=NY):
    from weir import Orders, strategy

    @strategy
    def st(t: Time, open: Price, high: Price, low: Price, close: Price):
        c = session_close(t, bar="1h", calendar=cal) if cal is not None else session_close(t, "11:00", tz, bar="1h")
        return Orders(entry=where(session_open(t, "09:30", tz), 1.0, 0.0), exit_on_close=c)
    return st


FIELDS = {"hour": weir.hour, "minute": weir.minute, "weekday": weekday, "month": weir.month}


def field_strategy(f="hour"):
    from weir import Orders, strategy

    @strategy
    def st(t: Time, open: Price, high: Price, low: Price, close: Price):
        return Orders(entry=where(FIELDS[f](t, "UTC") >= 3.0, 1.0, 0.0), exit=FIELDS[f](t, "UTC") < 3.0)
    return st


def field_signal(f="hour"):
    @signal
    def s(t: Time) -> Ratio:
        return FIELDS[f](t)
    return s


class Identity(unittest.TestCase):
    """Re-review of #147: programs that differ only in `calendar=` (or, in the fixed form, `tz=`) must be
    different programs: different fingerprints, a snapshot of one refused by the other, and no sharing in a
    sweep. The identity is in the program's text, without the process-local table id."""

    def setUp(self):
        self.cals = [ny_calendar(), weir.Calendar.session("Europe/London", "08:00", "16:30", start="2023-06-01",
                                                          end="2025-12-31"), "FX"]

    def test_a_fingerprint_per_calendar_and_time_zone(self):
        from weir import snapshot
        texts = [close_signal(c).program_text() for c in self.cals]
        texts += [close_signal(tz=z).program_text() for z in (NY, "Europe/London")]
        fps = [snapshot.fingerprint(t) for t in texts]
        self.assertEqual(len(set(fps)), len(fps))
        self.assertFalse(any("#" in t for t in texts))   # no table id in the text
        self.assertEqual(snapshot.fingerprint(close_signal(ny_calendar()).program_text()), fps[0])

    def test_the_fingerprint_is_the_same_in_another_process(self):
        import subprocess
        from weir import snapshot
        code = ("import sys, warnings; sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2]); "
                "from test_sessions import close_signal; from weir import snapshot; "
                "print(snapshot.fingerprint(close_signal('FX').program_text()))")
        out = subprocess.run([sys.executable, "-c", code, os.path.join(HERE, "..", "python"), HERE],
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(int(out.stdout.split()[-1]), snapshot.fingerprint(close_signal("FX").program_text()))

    def test_a_snapshot_is_refused_by_another_calendar(self):
        idx = regular_hours(days=3)
        for engine in ENGINES:
            live = close_signal(self.cals[0]).live(engine=engine)
            for u in idx[:8]:
                live.update(t=u)
            state = live.state_bytes()
            with self.subTest(engine=engine):
                with self.assertRaises(weir.WrongProgramError):
                    weir.load_state(close_signal(self.cals[1]), state, engine=engine)
                weir.load_state(close_signal(ny_calendar()), state, engine=engine)   # the same calendar loads

    def sweep_rows(self, grid):
        px = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5}, index=regular_hours(days=40))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return weir.sweep(close_strategy, px, grid=grid, workers=1, freq="D")

    def test_a_sweep_over_calendars_runs_each(self):
        res = self.sweep_rows({"cal": self.cals[:2]})
        self.assertTrue(res.table["same_as"].isna().all(), res.table)
        self.assertEqual(len(set(res.table["fingerprint"])), 2)

    def test_a_sweep_over_time_zones_runs_each(self):
        res = self.sweep_rows({"tz": ["UTC", NY, "Europe/London"]})
        self.assertTrue(res.table["same_as"].isna().all(), res.table)
        self.assertEqual(len(set(res.table["fingerprint"])), 3)

    def test_a_sweep_over_calendar_fields_runs_each(self):
        """Final check of #147: in UTC, programs differing only in which field they read were one program."""
        px = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5},
                          index=pd.date_range("2026-11-23", "2026-11-28", freq="5min", tz="UTC"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = weir.sweep(field_strategy, px, grid={"f": ["hour", "minute", "weekday", "month"]}, workers=1,
                             freq="D")
        self.assertTrue(res.table["same_as"].isna().all(), res.table)
        self.assertEqual(len(set(res.table["fingerprint"])), 4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            alone = field_strategy("minute").backtest(px)
        self.assertEqual(res.table.loc[1, "trades"], len(alone.trades))

    def test_an_hour_snapshot_is_refused_by_a_minute_program(self):
        idx = pd.date_range("2026-11-23", periods=40, freq="5min", tz="UTC")
        for engine in ENGINES:
            live = field_signal("hour").live(engine=engine)
            for u in idx[:20]:
                live.update(t=u)
            with self.subTest(engine=engine):
                with self.assertRaises(weir.WrongProgramError):
                    weir.load_state(field_signal("minute"), live.state_bytes(), engine=engine)


class RowsThatDontFit(unittest.TestCase):
    """Re-reviews of #147: W0244, at most once per backtest, when `session_close(..., calendar=)` can never
    fire on rows that span a session close. Ordinary data is quiet. Live updates don't warn."""

    def warned(self, idx, cal=None, engine="python", bar="1h"):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            calendar_close(cal or ny_calendar(), bar=bar).backtest(t=idx, engine=engine)
        return [w for w in seen if "W0244" in str(w.message)]

    def hourly(self, start, end, tz=NY, days=5):
        return pd.DatetimeIndex([u for d in pd.bdate_range("2024-01-02", periods=days)
                                 for u in pd.date_range(f"{d.date()} {start}", f"{d.date()} {end}", freq="1h",
                                                        inclusive="left", tz=tz)])

    def test_daily_bars_stamped_at_midnight_never_fire(self):
        for engine in ENGINES:
            w = self.warned(pd.date_range("2024-01-02", periods=10, freq="B", tz=NY), engine=engine, bar="1D")
            self.assertEqual(len(w), 1)
            self.assertIn("never fires", str(w[0].message))
            self.assertEqual(os.path.basename(w[0].filename), "test_sessions.py")   # the user's line

    def test_a_bar_shorter_than_the_spacing_never_fires(self):
        w = self.warned(regular_hours(days=5), bar="15min")      # hourly rows from 09:30: 15:30 + 15min < 16:00
        self.assertEqual(len(w), 1)
        self.assertIn("never fires", str(w[0].message))

    def test_yahoo_style_hourly_bars_are_quiet(self):
        """Yahoo's NYSE hours are stamped 09:30 to 15:30 (12:30 on a half day): the last bar is cut at the
        close, and it is the right one to fire on."""
        idx = regular_hours(days=300, early_close=HALF_DAYS)
        for engine in ENGINES:
            with warnings.catch_warnings():
                warnings.simplefilter("error", weir.WeirWarning)
                calendar_close(ny_calendar()).backtest(t=idx, engine=engine)
        london = weir.Calendar.session("Europe/London", "08:00", "16:30", start="2023-06-01", end="2025-12-31")
        self.assertEqual(self.warned(self.hourly("08:00", "17:00", tz="Europe/London"), cal=london), [])

    def test_bars_that_fit_do_not_warn(self):
        self.assertEqual(self.warned(self.hourly("10:00", "16:00")), [])
        minutes = pd.date_range("2024-01-02 09:30", "2024-01-02 16:00", freq="1min", inclusive="left", tz=NY)
        self.assertEqual(self.warned(minutes, bar="5min"), [])          # bar= longer than the spacing
        daily = pd.date_range("2024-01-02 09:30", periods=10, freq="B", tz=NY)
        self.assertEqual(self.warned(daily, bar="1D"), [])              # daily bars stamped at the open

    def test_a_slice_that_spans_no_close_is_quiet(self):
        morning = pd.date_range("2024-01-02 09:30", "2024-01-02 12:00", freq="30min", tz=NY)
        self.assertEqual(self.warned(morning, bar="5min"), [])

    def test_two_session_closes_warn_once(self):
        cal = ny_calendar()

        @signal
        def two(t: Time) -> {"a": Ratio, "b": Ratio}:
            return {"a": where(session_close(t, bar="1D", calendar=cal), 1.0, 0.0),
                    "b": where(session_close(t, bar="1D", calendar="FX"), 1.0, 0.0)}

        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            two.backtest(t=pd.date_range("2024-01-02", periods=10, freq="B", tz=NY))
        self.assertEqual(sum("W0244" in str(w.message) for w in seen), 1)

    def test_panels_warn_and_live_does_not(self):
        idx = pd.date_range("2024-01-02", periods=10, freq="B", tz=NY)
        panel = pd.DataFrame({"timestamp": list(idx) * 2, "instrument": ["A"] * 10 + ["B"] * 10})
        panel = panel.sort_values(["timestamp", "instrument"]).set_index(["timestamp", "instrument"])
        panel["x"] = 1.0
        cal = ny_calendar()

        @signal
        def closes(t: Time, x: Ratio) -> Ratio:
            return where(session_close(t, bar="1D", calendar=cal), x, 0.0)

        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            closes.backtest(panel)
            live = closes.live(universe=["A", "B"])
            for ts in idx:
                live.update(ts, {"A": {"x": 1.0}, "B": {"x": 1.0}})
        self.assertEqual(sum("W0244" in str(w.message) for w in seen), 1)
        self.assertIn("never fires", weir.explain_error("W0244"))


class BarArgument(unittest.TestCase):
    """Re-review of #147: `bar=` that isn't a duration (None, a bare number) is W0301 in both forms, not an
    AttributeError; numpy's timedelta64 is a duration."""

    def test_bad_bars_are_diagnosed(self):
        cal = ny_calendar()
        for bar in (None, 300, 1.5, np.timedelta64("NaT", "m")):
            def fixed(t: Time):
                return where(session_close(t, "16:00", NY, bar=bar), 1.0, 0.0)

            def calendar(t: Time):
                return where(session_close(t, bar=bar, calendar=cal), 1.0, 0.0)

            for fn in (fixed, calendar):
                with self.subTest(bar=repr(bar), form=fn.__name__):
                    self.assertEqual(codes(fn), ["W0301"])

    def test_numpy_timedelta_as_a_pandas_one(self):
        """numpy's own is refused since design 0042 (D14): other arguments read it as a bare number. pandas'
        ``Timedelta`` of it, which the message names, is the same bar."""
        idx = regular_hours(days=3)
        want = make(NY, "09:30", "16:00", "1h").backtest(t=idx)["close"].to_numpy()

        def np_bar(bar):
            def f(t: Time) -> Ratio:
                return where(session_close(t, "16:00", NY, bar=bar), 1.0, 0.0)
            return f

        got = signal(np_bar(pd.Timedelta(np.timedelta64(1, "h")))).backtest(t=idx)
        self.assertTrue((np.asarray(got) == want).all())
        close = calendar_close(ny_calendar(), bar=pd.Timedelta(np.timedelta64(60, "m"))).backtest(t=idx)["close"]
        self.assertEqual(list(close), list(want))
        self.assertEqual(codes(np_bar(np.timedelta64(1, "h"))), ["W0301"])
        with self.assertRaisesRegex(weir.WeirError, "pd.Timedelta"):
            calendar_close(ny_calendar(), bar=np.timedelta64(60, "m"))


class Causality(unittest.TestCase):
    def test_session_close_never_reads_the_next_row(self):
        """Change everything after row k, timestamps included (the next bar
        missing, a new day starting, an early close): rows up to k keep their
        values. "The next row is a new day" changes on the same edits."""
        base = regular_hours(days=60)
        s = make(NY, "09:30", "16:00", "1h")
        want = s.backtest(t=base).to_numpy()
        rng = np.random.default_rng(4)
        peeked = 0
        for _ in range(60):
            k = int(rng.integers(0, len(base) - 3))
            kind = rng.integers(3)
            if kind == 0:   # the next bar is missing
                tail = base[k + 2:]
            elif kind == 1:  # the day ends here: the next row is tomorrow
                tail = base[base > base[k].normalize() + pd.Timedelta("1D")]
            else:            # different, irregular times
                tail = base[k] + pd.to_timedelta(np.cumsum(rng.integers(1, 200, 50)), unit="min")
            t = base[:k + 1].append(pd.DatetimeIndex(tail))
            for engine in ENGINES:
                got = s.backtest(t=t, engine=engine).to_numpy()
                with self.subTest(k=k, kind=int(kind), engine=engine):
                    self.assertTrue(same(got[:k + 1], want[:k + 1]))
            day = t.tz_convert(NY).normalize()
            new_day = np.r_[day[1:] != day[:-1], True]
            base_day = base.tz_convert(NY).normalize()
            peeked += new_day[k] != np.r_[base_day[1:] != base_day[:-1], True][k]
        self.assertGreater(peeked, 5)

    def test_random_session_signals_are_causal_and_agree(self):
        @signal
        def rule(t: Time, x: Price) -> {"a": Price, "b": Bool, "c": Ratio}:
            c = session_close(t, "16:00", NY, bar="30min") & (weekday(t, NY) == 4)
            o = session_open(t, "09:30", NY)
            held = where(o, x, lag(x, 3))
            return {"a": where(c, x, held), "b": c | o, "c": where(o, 1.0, 0.0) + where(c, 2.0, 0.0)}

        rng = np.random.default_rng(5)
        for seed in range(12):
            t = irregular_times(1500, seed=50 + seed, start="2024-10-25")
            x = 100 + np.cumsum(rng.normal(0, 1, len(t)))
            k = int(rng.integers(10, 1400))
            t2 = np.r_[t[:k + 1], t[k] + np.cumsum(rng.exponential(3600e6, len(t) - k - 1)).round()]
            x2 = np.r_[x[:k + 1], rng.normal(100, 5, len(t) - k - 1)]
            outs = []
            for engine in ENGINES:
                a = rule.backtest(t=t, x=x, engine=engine).to_numpy()
                b = rule.backtest(t=t2, x=x2, engine=engine).to_numpy()
                live = rule.live(engine=engine)
                ticks = np.array([list(live.update(t=u, x=v).values()) for u, v in zip(t, x)])
                with self.subTest(seed=seed, engine=engine):
                    self.assertTrue(same(a[:k + 1], b[:k + 1]))
                    self.assertTrue(same(ticks, a))
                outs.append(a)
            self.assertTrue(all(same(o, outs[0]) for o in outs))


class Errors(unittest.TestCase):
    def test_the_next_row_is_a_new_day_is_w0105(self):
        def next_date(t: Time):
            d = local_date(t, NY)
            return where(lag(d, -1) != d, 1.0, 0.0)

        def shifted(t: Time):
            d = local_date(t, NY)
            return where(d.shift(-1) != d, 1.0, 0.0)

        def lead_weekday(t: Time):
            return where(lead(weekday(t, NY)) == 0.0, 1.0, 0.0)

        def indexed(t: Time):
            d = local_date(t, NY)
            return where(d[1] > d, 1.0, 0.0)

        def next_timestamp(t: Time):
            return where(t.shift(-1) - t > hours(12), 1.0, 0.0)

        def derived(t: Time):
            d = local_date(t, NY) * 1.0 + 0.0
            return where(lag(d, -2) != d, 1.0, 0.0)

        for fn in (next_date, shifted, lead_weekday, indexed, next_timestamp, derived):
            with self.subTest(fn.__name__):
                self.assertEqual(codes(fn), ["W0105"])

        def price_ahead(t: Time, x: Price):
            return lag(x, -1) - x

        def mixed(t: Time, x: Price):
            return lag(where(weekday(t, NY) == 0.0, x, 2.0 * x), -1)  # reads the price too: W0101

        self.assertEqual(codes(price_ahead), ["W0101"])
        self.assertEqual(codes(mixed), ["W0101"])

    def test_w0105_names_the_clock_based_form(self):
        def next_date(t: Time):
            d = local_date(t, NY)
            return where(lag(d, -1) != d, 1.0, 0.0)

        try:
            signal(next_date)
        except weir.WeirError as e:
            self.assertIn("session_close", str(e))
        self.assertIn("session_close", weir.explain_error("W0105"))
        self.assertIn("exit=", weir.explain_error("W0106"))

    def test_bad_arguments(self):
        def bad_time(t: Time):
            return where(session_open(t, "9h30", NY), 1.0, 0.0)

        def bad_hour(t: Time):
            return where(session_open(t, "25:00", NY), 1.0, 0.0)

        def bad_bar(t: Time):
            return where(session_close(t, "16:00", NY, bar="1 bar"), 1.0, 0.0)

        def lagged_t(t: Time):
            return where(session_open(lag(t, 1), "09:30", NY), 1.0, 0.0)

        def bad_zone(t: Time):
            return where(session_close(t, "16:00", "New York", bar="1h"), 1.0, 0.0)

        for fn, code in [(bad_time, "W0301"), (bad_hour, "W0301"), (bad_bar, "W0301"), (lagged_t, "W0206"),
                         (bad_zone, "W0206")]:
            with self.subTest(fn.__name__):
                self.assertEqual(codes(fn), [code])
        with self.assertRaises(TypeError):  # the bar length is required
            def no_bar(t: Time) -> Bool:
                return session_close(t, "16:00", NY)
            signal(no_bar)

    def test_explain_lists_the_derived_clock_inputs(self):
        s = make(NY, "09:30", "16:00", "1h")
        text = s.explain()
        self.assertIn("input time_of_day(t, America/New_York)", text)
        self.assertIn("input local_date(t, America/New_York)", text)


if __name__ == "__main__":
    unittest.main()
