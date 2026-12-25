"""Design 0028, phase 2: the calendar checks (W0935, W0936) and ``report.gaps`` of ``weir.check_data``.

- Hand cases in New York: 24 December 2026 closes at 13:00, the 25th is a
  holiday; both daylight-saving changes of 2026; breaks, extended hours, FX's
  overnight sessions, daily bars stamped at the open or with their date; and
  "24/7" in UTC and in a zone, where an hour is skipped and another repeats.
- Planted defects on random panels with listings and delistings (a dropped bar,
  a dropped session, a bar at :07, a Saturday bar): the exact counts, gaps and
  rows, checked against a reference that walks the calendar bar by bar.
- No false positives on clean data, and the design's planted bugs: a gap
  across two instruments, before a listing or after a delisting, and a bar
  that starts at the close.
- The arguments' errors, ``ignore=``, ``strict=``, the printed report and every input kind.
"""

import datetime as dt
import os
import sys
import unittest
import warnings
from unittest import mock
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

import weir  # noqa: E402
from weir import Calendar, checks  # noqa: E402
from weir.diagnostics import EXPLANATIONS, explain_error  # noqa: E402

try:
    import exchange_calendars  # noqa: F401
    HAS_XC = True
except ImportError:
    HAS_XC = False

NY = "America/New_York"
HALF, XMAS = "2026-12-24", "2026-12-25"


def nyse(**kw) -> Calendar:
    kw = {"holidays": [XMAS], "early_closes": {HALF: "13:00"}, **kw}
    return Calendar.session(NY, "09:30", "16:00", **kw)


def day(date, close="16:00", freq="30min", open="09:30", tz=NY) -> pd.DatetimeIndex:
    """One session's bars, stamped in New York."""
    return pd.date_range(f"{date} {open}", f"{date} {close}", freq=freq, tz=tz, inclusive="left")


def join(*parts) -> pd.DatetimeIndex:
    out = parts[0]
    for p in parts[1:]:
        out = out.append(p)
    return out


def frame(index) -> pd.DataFrame:
    return pd.DataFrame({"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5, "volume": 100.0}, index=index)


def panel(**instruments) -> pd.DataFrame:
    df = pd.concat({k: frame(v) for k, v in instruments.items()}).swaplevel()
    return df.sort_index(kind="stable").rename_axis(["time", "instrument"])


def ts(text, tz=NY) -> pd.Timestamp:
    return pd.Timestamp(text, tz=tz)


CHRISTMAS = join(day("2026-12-23"), day(HALF, "13:00"), day("2026-12-28"))


class HalfDaysAndHolidays(unittest.TestCase):
    def test_christmas_2026_is_clean(self):
        """13 bars, 7 on the half day, none on the 25th or at the weekend, 13."""
        self.assertEqual(len(CHRISTMAS), 33)
        for idx in (CHRISTMAS, CHRISTMAS.tz_convert("UTC"), CHRISTMAS.tz_convert("UTC").tz_localize(None)):
            rep = weir.check_data(frame(idx), bar="30min", calendar=nyse())
            self.assertTrue(rep.ok, rep)
            self.assertEqual(len(rep.gaps), 0)

    @unittest.skipUnless(HAS_XC, "needs exchange_calendars")
    def test_christmas_2026_on_the_exchange_calendar(self):
        self.assertTrue(weir.check_data(frame(CHRISTMAS), bar="30min", calendar="XNYS").ok)
        full = join(day("2026-12-23"), day(HALF), day("2026-12-28"))
        rep = weir.check_data(frame(full), bar="30min", calendar="XNYS")
        self.assertEqual(rep.codes, ["W0936"])
        self.assertEqual(rep["W0936"].count, 6)
        self.assertEqual(rep.facts["calendar"], "XNYS")

    def test_bars_after_an_early_close(self):
        """A full day on 24 December: the six bars from 13:00 on are off the calendar, 13:00 itself included."""
        full = join(day("2026-12-23"), day(HALF), day("2026-12-28"))
        rep = weir.check_data(frame(full), bar="30min", calendar=nyse())
        self.assertEqual(rep.codes, ["W0936"])
        self.assertEqual(rep["W0936"].rows.tolist(), list(range(20, 26)))
        self.assertIn(f"6 rows are off the calendar, first at {ts('2026-12-24 13:00')}: 6 start outside every session",
                      rep["W0936"].summary)
        pd.testing.assert_index_equal(rep.rows("W0936").index, full[20:26], exact="equiv")

    def test_a_calendar_that_doesnt_know_the_half_day(self):
        rep = weir.check_data(frame(CHRISTMAS), bar="30min", calendar=nyse(early_closes=None))
        self.assertEqual(rep.codes, ["W0935"])
        (g,) = rep.gaps.to_dict("records")
        self.assertEqual(g, {"from": ts("2026-12-24 13:00"), "to": ts("2026-12-24 15:30"), "bars": 6,
                             "whole_sessions": 0})
        self.assertTrue(rep["W0935"].summary.endswith("(6 bars): 6 bars within sessions"), rep["W0935"].summary)
        self.assertNotIn("holiday the calendar doesn't know", rep["W0935"].message)

    def test_a_calendar_that_doesnt_know_the_holiday(self):
        rep = weir.check_data(frame(CHRISTMAS), bar="30min", calendar=nyse(holidays=()))
        (g,) = rep.gaps.to_dict("records")
        self.assertEqual(g, {"from": ts("2026-12-25 09:30"), "to": ts("2026-12-25 15:30"), "bars": 13,
                             "whole_sessions": 1})
        self.assertEqual(rep["W0935"].count, 13)
        self.assertTrue(rep["W0935"].summary.endswith("(13 bars): 1 whole session"), rep["W0935"].summary)
        self.assertIn("holiday the calendar doesn't know", rep["W0935"].message)

    def test_bars_on_a_holiday_and_on_a_saturday(self):
        idx = join(day("2026-12-23"), day(HALF, "13:00"), day(XMAS), day("2026-12-26")[:2], day("2026-12-28"))
        rep = weir.check_data(frame(idx), bar="30min", calendar=nyse())
        self.assertEqual(rep.codes, ["W0936"])
        self.assertEqual(rep["W0936"].rows.tolist(), list(range(20, 35)))

    def test_one_gap_over_a_night_and_a_half_day(self):
        """From 15:00 on the 23rd to 10:00 on the 28th: 2 bars, the whole half day, 1 bar."""
        rep = weir.check_data(frame(join(CHRISTMAS[:11], CHRISTMAS[21:])), bar="30min", calendar=nyse())
        (g,) = rep.gaps.to_dict("records")
        self.assertEqual(g, {"from": ts("2026-12-23 15:00"), "to": ts("2026-12-28 09:30"), "bars": 10,
                             "whole_sessions": 1})
        self.assertIn(": 1 whole session and 3 bars within sessions", rep["W0935"].summary)

    def test_a_bar_length_that_doesnt_fit_the_session(self):
        """Hourly bars from 09:30: the last starts at 15:30, and at 12:30 on the half day. 130-minute bars, three a
        day, don't divide 24 hours, and a half day has two."""
        for freq, n in (("60min", 7 + 4 + 7), ("130min", 3 + 2 + 3)):
            idx = join(day("2026-12-23", freq=freq), day(HALF, "13:00", freq=freq), day("2026-12-28", freq=freq))
            self.assertEqual(len(idx), n)
            self.assertTrue(weir.check_data(frame(idx), bar=freq, calendar=nyse()).ok)
            rep = weir.check_data(frame(idx.delete(3)), bar=freq, calendar=nyse())
            self.assertEqual(rep.gaps["from"].tolist(), [idx[3]])


class DaylightSaving(unittest.TestCase):
    def test_a_session_follows_the_local_clock(self):
        """New York's clocks change on 8 March and 1 November 2026: 09:30 is 14:30 UTC, then 13:30, and back."""
        for before, after, utc in (("2026-03-06", "2026-03-09", ("14:30", "13:30")),
                                   ("2026-10-30", "2026-11-02", ("13:30", "14:30"))):
            idx = join(day(before), day(after)).tz_convert("UTC")
            self.assertEqual((idx[0].strftime("%H:%M"), idx[13].strftime("%H:%M")), utc)
            self.assertTrue(weir.check_data(frame(idx), bar="30min", calendar=nyse()).ok)

    def test_bars_stamped_with_a_fixed_offset(self):
        """09:30 to 16:00 at UTC-5 all year: after 8 March every day starts an hour late. Its last two bars are
        after the close, and its first two are missing."""
        idx = join(*(day(d, tz="Etc/GMT+5") for d in ("2026-03-06", "2026-03-09", "2026-03-10")))
        rep = weir.check_data(frame(idx), bar="30min", calendar=nyse())
        self.assertEqual(rep.codes, ["W0935", "W0936"])
        self.assertEqual(rep["W0936"].rows.tolist(), [24, 25, 37, 38])
        self.assertEqual(rep.gaps["bars"].tolist(), [2, 2])
        self.assertEqual(rep.gaps["from"].tolist(), [ts("2026-03-09 09:30"), ts("2026-03-10 09:30")])

    def test_24_7_in_a_zone_counts_every_hour_once(self):
        """The bars that really happen: 23 hours on 8 March, 25 on 1 November, whose 01:00 comes twice."""
        for start, stop, hours in (("2026-03-08", "2026-03-09", 23), ("2026-11-01", "2026-11-02", 25)):
            idx = pd.date_range(ts(start) - pd.Timedelta("1D"), ts(stop) + pd.Timedelta("1D"), freq="15min")
            in_day = (idx >= ts(start)) & (idx < ts(stop))
            self.assertEqual(int(in_day.sum()), 4 * hours)
            for freq in ("15min", "1h"):
                some = idx[idx.minute == 0] if freq == "1h" else idx
                rep = weir.check_data(frame(some), bar=freq, calendar="24/7", tz=NY)
                self.assertTrue(rep.ok, (start, freq, rep))
                one = np.flatnonzero((some.hour == 1) & (some >= ts(start)) & (some < ts(stop)))[-1]
                rep = weir.check_data(frame(some.delete(one)), bar=freq, calendar="24/7", tz=NY)
                self.assertEqual(rep.gaps["from"].tolist(), [some[one]])  # the second 01:00 is a bar of its own

    def test_24_7_four_hour_bars_keep_their_local_hours(self):
        """Local 00:00, 04:00, 08:00 ...: 3 and 5 hours apart at the changes."""
        for start in ("2026-03-07", "2026-10-31"):
            idx = pd.DatetimeIndex([pd.Timestamp(start) + pd.Timedelta(hours=4 * k)
                                    for k in range(18)]).tz_localize(NY)
            self.assertTrue(weir.check_data(frame(idx), bar="4h", calendar="24/7", tz=NY).ok)
            rep = weir.check_data(frame(idx), bar="4h", calendar="24/7")  # in UTC they sit on another grid after it
            self.assertIn("W0936", rep.codes)

    def test_daily_bars_at_local_midnight(self):
        """D12: `tz=` puts daily bars stamped at local midnight on the grid, through both changes."""
        idx = pd.date_range("2026-01-01", "2026-12-31", freq="D", tz=NY)
        self.assertTrue(weir.check_data(frame(idx), bar="1D", calendar="24/7", tz=NY).ok)
        rep = weir.check_data(frame(idx), bar="1D", calendar="24/7")
        self.assertEqual(rep["W0936"].count, 365)
        self.assertIn("365 are not on the 1D grid", rep["W0936"].summary)
        rep = weir.check_data(frame(idx.delete([66, 67])), bar="1D", calendar="24/7", tz=NY)
        self.assertEqual(rep.gaps.to_dict("records"), [{"from": ts("2026-03-08"), "to": ts("2026-03-09"), "bars": 2,
                                                        "whole_sessions": 2}])

    def test_fx_overnight_sessions(self):
        """Sunday 17:00 to Friday 17:00 New York over the November change: the grid moves with the week's open."""
        weeks = [("2026-10-25 17:00", "2026-10-30 17:00"), ("2026-11-01 17:00", "2026-11-06 17:00")]
        idx = join(*(pd.date_range(ts(a), ts(b), freq="4h", inclusive="left") for a, b in weeks))
        self.assertTrue(weir.check_data(frame(idx), bar="4h", calendar="FX").ok)
        rep = weir.check_data(frame(idx.delete(range(6, 12))), bar="4h", calendar="FX")  # Tuesday's session
        self.assertEqual(rep.gaps[["bars", "whole_sessions"]].values.tolist(), [[6, 1]])


class DailyBars(unittest.TestCase):
    """A session's daily bar carries its open or its date, as a paper run reads them (design 0034)."""

    DATES = ["2026-12-22", "2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29"]

    def stamps(self):
        dates = pd.DatetimeIndex(self.DATES)
        yield "the date, naive", dates
        yield "the date in UTC", dates.tz_localize("UTC")
        yield "the date in New York", dates.tz_localize(NY)
        yield "the open", (dates + pd.Timedelta("9h30min")).tz_localize(NY)

    def test_every_stamp(self):
        for label, idx in self.stamps():
            with self.subTest(label):
                self.assertTrue(weir.check_data(frame(idx), bar="1D", calendar=nyse()).ok)
                rep = weir.check_data(frame(idx.delete([1, 3])), bar="1D", calendar=nyse())
                self.assertEqual(rep.codes, ["W0935"])
                self.assertEqual(rep.gaps["from"].tolist(), [idx[1], idx[3]])  # stamped as the data is
                self.assertEqual(rep.gaps["whole_sessions"].tolist(), [1, 1])
                self.assertIn("2 whole sessions", rep["W0935"].summary)

    def test_a_holiday_and_a_saturday(self):
        idx = pd.DatetimeIndex(sorted(self.DATES + [XMAS, "2026-12-26"]))
        rep = weir.check_data(frame(idx), bar="1D", calendar=nyse())
        self.assertEqual(rep.codes, ["W0936"])
        self.assertEqual(rep["W0936"].rows.tolist(), [3, 4])
        self.assertIn("2 start outside every session", rep["W0936"].summary)

    def test_a_break_is_not_a_second_daily_bar(self):
        cal = Calendar.session("Asia/Tokyo", "09:00", "15:30", breaks=("11:30", "12:30"))
        idx = pd.DatetimeIndex(["2026-06-01", "2026-06-02", "2026-06-03"])
        self.assertTrue(weir.check_data(frame(idx), bar="1D", calendar=cal).ok)

    @unittest.skipUnless(HAS_XC, "needs exchange_calendars")
    def test_overnight_dates(self):
        """CME's Monday session opens on Sunday: a bar dated Monday is Monday's."""
        idx = pd.bdate_range("2026-06-01", "2026-06-12")
        self.assertTrue(weir.check_data(frame(idx), bar="1D", calendar="CMES").ok)
        self.assertTrue(weir.check_data(frame(idx), bar="1D", calendar="FX").ok)


class BreaksAndExtendedHours(unittest.TestCase):
    def test_a_break(self):
        """Tokyo: nothing is expected from 11:30 to 12:30, and a bar at 12:00 is outside every session."""
        cal = Calendar.session("Asia/Tokyo", "09:00", "15:30", breaks=("11:30", "12:30"))
        whole = day("2026-06-01", "15:30", open="09:00", tz="Asia/Tokyo")
        traded = whole[(whole < ts("2026-06-01 11:30", "Asia/Tokyo")) | (whole >= ts("2026-06-01 12:30", "Asia/Tokyo"))]
        self.assertTrue(weir.check_data(frame(traded), bar="30min", calendar=cal).ok)
        rep = weir.check_data(frame(whole), bar="30min", calendar=cal)
        self.assertEqual(rep.rows("W0936").index.strftime("%H:%M").tolist(), ["11:30", "12:00"])
        self.assertIn("2 start outside every session", rep["W0936"].summary)
        # bars start again at the end of the break, wherever the morning's grid was
        hourly = pd.DatetimeIndex([f"2026-06-01 {t}" for t in ("09:00", "10:00", "11:00", "12:30", "13:30", "14:30")],
                                  tz="Asia/Tokyo")
        self.assertTrue(weir.check_data(frame(hourly), bar="1h", calendar=cal).ok)

    def test_extended_hours(self):
        cal = nyse(extended=("04:00", "20:00"), early_closes={HALF: ("13:00", "17:00")})
        idx = join(day("2026-12-23", "20:00", open="04:00"), day(HALF, "17:00", open="04:00"))
        rep = weir.check_data(frame(idx), bar="30min", calendar=cal)
        self.assertEqual(rep["W0936"].count, len(idx) - 13 - 7)
        self.assertIn('Pass `hours="extended"`', rep["W0936"].advice)
        rep = weir.check_data(frame(idx), bar="30min", calendar=cal, hours="extended")
        self.assertTrue(rep.ok, rep)
        self.assertIn("extended, bar 30min", repr(rep))
        # a calendar with no extended sessions: the advice doesn't name an argument it would refuse
        rep = weir.check_data(frame(idx), bar="30min", calendar=nyse())
        self.assertIn("pass a `Calendar` with `extended=`", rep["W0936"].advice)


# --- a reference, bar by bar -------------------------------------------------------------------------------
def expected_bars(dates, holidays, early, minutes) -> list:
    """[(start, session)] in UTC, walked with zoneinfo and nothing of Weir's."""
    out = []
    for d in dates:
        if d.weekday() >= 5 or d in holidays:
            continue
        close = dt.datetime.combine(d, early.get(d, dt.time(16)), ZoneInfo(NY)).astimezone(dt.timezone.utc)
        t = dt.datetime.combine(d, dt.time(9, 30), ZoneInfo(NY)).astimezone(dt.timezone.utc)
        while t < close:
            out.append((t, d))
            t += dt.timedelta(minutes=minutes)
    return out


def reference(df, expected) -> tuple:
    """(gaps as {(instrument, from, to, bars, whole sessions)}, off-calendar row numbers)."""
    starts = {t for t, _ in expected}
    sizes = {}
    for _, d in expected:
        sizes[d] = sizes.get(d, 0) + 1
    rows = {}
    off = set()
    for r, (t, inst) in enumerate(df.index):
        t = t.to_pydatetime()
        rows.setdefault(inst, set()).add(t)
        if t not in starts:
            off.add(r)
    gaps = set()

    def close_run(inst, run):
        if run:
            days = [d for _, d in run]
            whole = sum(days.count(d) == sizes[d] for d in set(days))
            gaps.add((inst, run[0][0], run[-1][0], len(run), whole))
    for inst, have in rows.items():
        run = []
        for t, d in expected:
            if min(have) <= t <= max(have) and t not in have:
                run.append((t, d))
            else:
                close_run(inst, run)
                run = []
        close_run(inst, run)
    return gaps, off


class Planted(unittest.TestCase):
    def data(self, seed: int, plant: bool = True):
        """A panel over a daylight-saving change with random listings and delistings, clean or with defects."""
        rng = np.random.default_rng(seed)
        start = dt.date(2026, 3, 2) if seed % 2 else dt.date(2026, 10, 26)
        dates = [start + dt.timedelta(days=k) for k in range(12)]
        holidays, early = {dates[int(rng.integers(12))]}, {dates[int(rng.integers(12))]: dt.time(13)}
        minutes = int(rng.choice([15, 30, 60, 130]))
        cal = nyse(holidays=holidays, early_closes={d: "13:00" for d in early})
        expected = expected_bars(dates, holidays, early, minutes)
        all_ = pd.DatetimeIndex([t for t, _ in expected])
        session = np.array([d.toordinal() for _, d in expected])
        parts = {}
        for j in range(int(rng.integers(1, 7))):
            a = int(rng.integers(0, len(all_) - 4))
            b = int(rng.integers(a + 4, len(all_) + 1))
            keep = np.ones(b - a, dtype=bool)
            idx, sess = all_[a:b], session[a:b]
            if plant:
                keep[rng.random(b - a) < 0.1] = False
                if rng.random() < 0.5:
                    keep[sess == rng.choice(sess)] = False
                if not keep.any():
                    keep[0] = True
            idx = idx[keep]
            if plant and rng.random() < 0.6:  # a bar at :07, one at the close, one on a Saturday, one at 05:00
                extra = [idx[int(rng.integers(len(idx)))] + pd.Timedelta("7min"), ts(f"{dates[5]} 10:00"),
                         ts(f"{dates[0]} 16:00"), idx[0].normalize() + pd.Timedelta("5h")]
                n = int(rng.integers(1, 5))
                idx = idx.append(pd.DatetimeIndex([t.tz_convert("UTC") for t in extra[:n]])).unique().sort_values()
            parts[f"S{j}"] = idx
        df = panel(**parts)
        if seed % 3 == 0:  # instrument-major rows
            df = df.sort_index(level=[1, 0], kind="stable")
        return df, cal, f"{minutes}min", expected

    def test_against_a_reference_bar_by_bar(self):
        counts = {"W0935": 0, "W0936": 0}
        for seed in range(120):
            with self.subTest(seed=seed):
                df, cal, bar, expected = self.data(seed)
                gaps, off = reference(df, expected)
                rep = weir.check_data(df, bar=bar, calendar=cal)
                got = [(g["instrument"], g["from"].to_pydatetime(), g["to"].to_pydatetime(), g["bars"],
                        g["whole_sessions"]) for g in rep.gaps.to_dict("records")]
                self.assertEqual(set(got), gaps)
                self.assertEqual(len(got), len(gaps))
                self.assertEqual([-g[3] for g in got], sorted(-g[3] for g in got))  # the longest first
                self.assertEqual("W0935" in rep.codes, bool(gaps))
                self.assertEqual("W0936" in rep.codes, bool(off))
                if gaps:
                    self.assertEqual(rep["W0935"].count, sum(g[3] for g in gaps))
                    first = min(gaps, key=lambda g: g[1])[1]
                    self.assertIn(str(pd.Timestamp(first)), rep["W0935"].summary)
                    self.assertIn(f"across {len({g[0] for g in gaps})} instrument", rep["W0935"].summary)
                if off:
                    self.assertEqual(rep["W0936"].rows.tolist(), sorted(off))
                    pd.testing.assert_frame_equal(rep.rows("W0936"), df.iloc[sorted(off)])
                for c in rep.codes:
                    counts[c] += 1
        self.assertGreater(min(counts.values()), 40, counts)

    def test_clean_data_reports_nothing(self):
        for seed in range(120):
            df, cal, bar, _ = self.data(seed, plant=False)
            rep = weir.check_data(df, bar=bar, calendar=cal)
            self.assertTrue(rep.ok, (seed, rep))

    def test_a_missing_price_is_not_a_missing_bar(self):
        df = frame(CHRISTMAS)
        df.iloc[[4, 5, 20]] = np.nan
        self.assertTrue(weir.check_data(df, bar="30min", calendar=nyse()).ok)


class PlantedBugs(unittest.TestCase):
    """The design's list (§5), each by hand."""

    def test_no_gap_across_two_instruments(self):
        """A ends on the 23rd and B starts on the 28th, in either row order: nothing is missing."""
        df = panel(A=day("2026-12-23"), B=day("2026-12-28"))
        for d in (df, df.sort_index(level=[1, 0])):
            self.assertTrue(weir.check_data(d, bar="30min", calendar=nyse()).ok)

    def test_no_gap_before_a_listing_or_after_a_delisting(self):
        df = panel(ALL=CHRISTMAS, LATE=CHRISTMAS[17:], GONE=CHRISTMAS[:4], ONE=CHRISTMAS[9:10])
        self.assertTrue(weir.check_data(df, bar="30min", calendar=nyse()).ok)
        df = panel(ALL=CHRISTMAS, LATE=CHRISTMAS[17:].delete(3), GONE=CHRISTMAS[:4].delete(1))
        rep = weir.check_data(df, bar="30min", calendar=nyse())
        self.assertEqual(rep["W0935"].count, 2)
        self.assertEqual(sorted(rep.gaps["instrument"]), ["GONE", "LATE"])

    def test_no_bar_is_expected_at_the_close(self):
        """Not at 16:00, not at 13:00 on the half day; and a bar stamped there is off the calendar."""
        lo, hi = (int(t.timestamp() * 1e6) for t in CHRISTMAS[[0, -1]])
        grid = checks.BarGrid(nyse(), 30 * 60_000_000, "regular", lo, hi)
        starts = pd.to_datetime(grid.starts, unit="us", utc=True).tz_convert(NY)
        self.assertNotIn("16:00", set(starts.strftime("%H:%M")))
        self.assertEqual(starts[starts.strftime("%Y-%m-%d") == HALF].strftime("%H:%M").tolist()[-1], "12:30")
        idx = CHRISTMAS.insert(20, ts("2026-12-24 13:00"))
        self.assertEqual(weir.check_data(frame(idx), bar="30min", calendar=nyse())["W0936"].rows.tolist(), [20])

    def test_bars_stamped_with_their_end(self):
        rep = weir.check_data(frame(CHRISTMAS + pd.Timedelta("30min")), bar="30min", calendar=nyse())
        self.assertEqual(rep.rows("W0936").index.strftime("%H:%M").tolist(), ["16:00", "13:00", "16:00"])
        self.assertEqual(rep.gaps["bars"].tolist(), [1, 1])  # the first day's 09:30 is before the first row

    def test_an_instrument_with_no_bar_on_the_grid(self):
        """Every bar at :07: all off the grid, and every expected bar between the first and the last is missing."""
        df = panel(A=CHRISTMAS, B=CHRISTMAS + pd.Timedelta("7min"))
        rep = weir.check_data(df, bar="30min", calendar=nyse())
        self.assertEqual(rep["W0936"].count, 33)
        self.assertIn("33 are not on the 30min grid", rep["W0936"].summary)
        self.assertEqual(rep.gaps.to_dict("records"), [{
            "instrument": "B", "from": CHRISTMAS[1], "to": CHRISTMAS[-1], "bars": 32, "whole_sessions": 2}])


class TheReport(unittest.TestCase):
    def holes(self):
        return weir.check_data(frame(CHRISTMAS.delete([3, 4, 8, 25])), bar="30min", calendar=nyse())

    def test_printing(self):
        text = repr(self.holes())
        self.assertIn(f"{CHRISTMAS[0]} to {CHRISTMAS[-1]}, calendar Calendar({NY}), bar 30min\n", text)
        self.assertIn(f"\n  W0935  4 expected bars are missing, first from {CHRISTMAS[3]} to {CHRISTMAS[4]} (2 bars): "
                      "4 bars within sessions\n         the 3 gaps, longest first:\n"
                      f"           from {CHRISTMAS[3]} to {CHRISTMAS[4]} (2 bars)\n"
                      f"           at {CHRISTMAS[8]} (1 bar)\n           at {CHRISTMAS[25]} (1 bar)\n", text)
        many = weir.check_data(frame(day("2026-12-23", freq="5min")[::2]), bar="5min", calendar=nyse())
        self.assertIn("the 10 longest of 38 gaps:", repr(many))
        self.assertEqual(repr(many).count("(1 bar)\n"), 10)
        self.assertEqual(len(many.gaps), 38)

    def test_ignore_and_strict(self):
        df = frame(CHRISTMAS.delete([3, 25]).insert(5, ts("2026-12-23 12:07")))
        kw = {"bar": "30min", "calendar": nyse()}
        self.assertEqual(weir.check_data(df, **kw).codes, ["W0935", "W0936"])
        rep = weir.check_data(df, ignore={"W0935"}, **kw)
        self.assertEqual(rep.codes, ["W0936"])
        repr(rep)
        with self.assertRaises(ValueError) as e:
            weir.check_data(df, strict=True, **kw)
        self.assertIn("W0935: 2 expected bars are missing", str(e.exception))
        self.assertIn("W0936: 1 row is off the calendar", str(e.exception))
        self.assertTrue(weir.check_data(df, ignore=checks.CALENDAR_CODES, strict=True, **kw).ok)

    def test_without_bar_nothing_new_happens(self):
        with mock.patch.object(checks, "calendar_checks") as spy:
            rep = weir.check_data(frame(CHRISTMAS.delete(3)))
        self.assertEqual(spy.call_count, 0)
        self.assertTrue(rep.ok)
        self.assertIsNone(rep.gaps)
        self.assertNotIn("calendar", rep.facts)

    def test_a_backtest_never_reads_the_calendar(self):
        @weir.strategy
        def s(open: weir.Price, high: weir.Price, low: weir.Price, close: weir.Price) -> weir.Orders:
            return weir.Orders(entry=close > open)

        with mock.patch.object(checks, "calendar_checks") as spy, warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            s.backtest(frame(CHRISTMAS.delete(3)))
        self.assertEqual(spy.call_count, 0)
        self.assertFalse([x for x in w if "W0935" in str(x.message)])

    def test_beside_the_other_checks(self):
        """A duplicate, a broken bar and the calendar's findings at once; rows are the input's."""
        df = panel(A=CHRISTMAS.delete(3), B=CHRISTMAS.insert(5, ts("2026-12-23 11:47")))
        df.iloc[8, df.columns.get_loc("low")] = 12.0
        bad = pd.concat([df.iloc[:2], df.iloc[[1]], df.iloc[2:]])
        rep = weir.check_data(bad, bar="30min", calendar=nyse())
        self.assertEqual(rep.codes, ["W0930", "W0931", "W0935", "W0936"])
        self.assertEqual(rep.rows("W0936").index.tolist(), [(ts("2026-12-23 11:47"), "B")])
        self.assertEqual(rep["W0935"].count, 1)
        self.assertEqual(len(rep.rows("W0935")), 0)

    def test_repeated_and_unsorted_single_rows(self):
        idx = CHRISTMAS.delete(3)
        rep = weir.check_data(frame(join(idx[10:], idx[:12])), bar="30min", calendar=nyse())
        self.assertEqual(rep.codes, ["W0930", "W0935"])
        self.assertEqual(rep.gaps["from"].tolist(), [CHRISTMAS[3]])

    def test_input_kinds(self):
        idx = CHRISTMAS.delete([3, 4])
        want = [{"from": CHRISTMAS[3], "to": CHRISTMAS[4], "bars": 2, "whole_sessions": 0}]
        kw = {"bar": "30min", "calendar": nyse()}
        self.assertEqual(weir.check_data(frame(idx), **kw).gaps.to_dict("records"), want)
        flat = frame(idx).reset_index(names="when")
        flat = pd.concat([flat, flat.iloc[[-1]]], ignore_index=True)
        flat.loc[len(flat) - 1, "when"] = pd.NaT
        rep = weir.check_data(flat, columns={"time": "when"}, **kw)  # a row with no timestamp isn't compared
        self.assertEqual(rep.gaps.to_dict("records"), want)
        first = pd.concat([flat.iloc[[-1]], flat.iloc[:-1]]).reset_index(drop=True)
        first.loc[3, "when"] = ts("2026-12-23 10:07")
        rep = weir.check_data(first, columns={"time": "when"}, **kw)
        self.assertEqual(rep["W0936"].rows.tolist(), [3])  # the input's row, with the one that has no timestamp
        micros = {**{k: frame(idx)[k].to_numpy() for k in ("open", "close")},
                  "t": np.array([int(t.timestamp() * 1e6) for t in idx])}
        rep = weir.check_data(micros, columns={"time": "t"}, **kw)
        self.assertEqual(rep.gaps["from"].tolist(), [CHRISTMAS[3]])
        long = panel(A=idx, B=CHRISTMAS)
        wide = {k: long[k].unstack() for k in long.columns}
        for data in (long, wide):
            self.assertEqual(weir.check_data(data, **kw).gaps.to_dict("records"), [{"instrument": "A", **want[0]}])
        try:
            import polars as pl
        except ImportError:
            return
        rep = weir.check_data(pl.from_pandas(frame(idx).reset_index(names="t")), columns={"time": "t"}, **kw)
        self.assertEqual(rep.gaps["bars"].tolist(), [2])
        self.assertEqual(rep.gaps["from"].tolist(), [CHRISTMAS[3].tz_convert("UTC").tz_localize(None)])  # read as UTC

    def test_empty_data(self):
        empty = frame(CHRISTMAS[:0])
        rep = weir.check_data(empty, bar="30min", calendar=nyse())
        self.assertTrue(rep.ok)
        self.assertEqual(rep.gaps.columns.tolist(), ["from", "to", "bars", "whole_sessions"])
        saturday = weir.check_data(frame(day("2026-12-26")), bar="30min", calendar=nyse())
        self.assertEqual(saturday.codes, ["W0936"])

    def test_explanations(self):
        for code in checks.CALENDAR_CODES:
            self.assertTrue(explain_error(code).startswith("Data check: "), code)
            self.assertIn(f'ignore={{"{code}"}}', EXPLANATIONS[code])


class Arguments(unittest.TestCase):
    def refused(self, pattern, index=CHRISTMAS, **kw):
        with self.assertRaisesRegex(ValueError, pattern):
            weir.check_data(frame(index), **kw)

    def test_bar_needs_a_calendar(self):
        """Q4: no default, because "24/7" would call every night of a stock missing."""
        self.refused("bar= needs calendar=", bar="30min")

    def test_no_argument_does_nothing(self):
        self.refused("calendar= is for the calendar checks", calendar="24/7")
        self.refused("tz= and hours= are for", tz=NY, hours="extended")

    def test_bad_values(self):
        cal = nyse()
        self.refused('write `"5min"`', bar="5m", calendar=cal)
        self.refused("bare number", bar=300, calendar=cal)
        self.refused("longer than a day", bar="1W", calendar=cal)
        self.refused("doesn't divide a day", bar="7min", calendar="24/7")
        self.refused("no extended hours", bar="30min", calendar=cal, hours="extended")
        self.refused("expected \"regular\" or \"extended\"", bar="30min", calendar=cal, hours="all")
        self.refused("`tz=` applies to the \"24/7\" calendar only", bar="30min", calendar=cal, tz=NY)
        self.refused("unknown time zone", bar="30min", calendar="24/7", tz="Mars/Olympus")
        self.refused("calendar must be", bar="30min", calendar=5)

    def test_timestamps_are_needed(self):
        with self.assertRaisesRegex(ValueError, "need the bars' timestamps"):
            weir.check_data(frame(CHRISTMAS).reset_index(drop=True), bar="30min", calendar=nyse())

    def test_data_outside_the_calendars_range(self):
        """Never a silent answer (design 0018, D10)."""
        self.refused("is outside the calendar .* covers 2026-12-28 to 2099-12-31", bar="30min",
                     calendar=nyse(start="2026-12-28"))
        self.refused("covers 1970-01-01 to 2026-12-24", bar="30min", calendar=nyse(end=HALF))
        dates = pd.DatetimeIndex(["2026-12-23", "2026-12-24", "2026-12-28"])  # its first and last days, by date
        self.assertTrue(weir.check_data(frame(dates), bar="1D", calendar=nyse(start="2026-12-23", end="2026-12-28")).ok)


if __name__ == "__main__":
    unittest.main()
