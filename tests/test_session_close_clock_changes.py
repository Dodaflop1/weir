"""``session_close(t, at, tz, bar=)`` and ``session_open(t, at, tz)`` across clock changes: the first bar of each local
day whose end, the local time at ``t + bar``, or whose start reaches ``at``. Checked against Python's ``zoneinfo``, bar by bar, with no use of the package's own code."""

import datetime as dt
import os
import sys
import unittest
from unittest import mock
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import (Orders, Price, Ratio, Time, load_state, session_close, session_open, signal, strategy,  # noqa: E402
                  units, where)
from weir.calendars import clock_change_matters  # noqa: E402
from weir.snapshot import fingerprint  # noqa: E402

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
NY, MIN = "America/New_York", 60_000_000
# a skipped and a repeated midnight, a half-hour change, a day that didn't exist (Apia), and no changes at all
ZONES = (NY, "Europe/London", "America/Sao_Paulo", "America/Havana", "Asia/Beirut", "Australia/Lord_Howe",
         "Pacific/Apia", "America/St_Johns", "Asia/Tokyo", "UTC")
NIGHTS = ("2024-03-10 07:00", "2024-11-03 06:00", "2024-03-31 01:00", "2024-10-27 01:00", "2018-11-04 03:00",
          "2018-02-18 02:00", "2018-11-04 05:00", "2024-03-30 22:00", "2024-04-06 15:00", "2024-10-05 15:30",
          "2011-12-30 10:00", "2024-03-10 05:30")


def program(at, tz, bar):
    """The close, or the open with ``bar=None``."""
    @signal
    def closes(t: Time) -> Ratio:
        return where(session_open(t, at, tz) if bar is None else session_close(t, at, tz, bar=bar), 1.0, 0.0)
    return closes


def before_the_fix():
    """Programs compiled inside this context have the text every version up to 0.8.1 wrote."""
    return mock.patch("weir.calendars.clock_change_matters", lambda tz, at, bar: False)


def text(at, tz, bar):
    return program(at, tz, bar).program_text()


def by_hand(us, at, tz, bar_us):
    zone, seen, out = ZoneInfo(tz), set(), []
    h, m = map(int, at.split(":"))
    for u in us:
        start, end = (dt.datetime.fromtimestamp(x / 1e6, zone).replace(tzinfo=None) for x in (u, u + bar_us))
        day = dt.datetime.combine(start.date(), dt.time())
        reached = end - day >= dt.timedelta(hours=h, minutes=m)
        out.append(float(reached and day not in seen))
        if reached:
            seen.add(day)
    return np.array(out)


def fires(at, tz, bar, start, n, freq=None):
    index = pd.date_range(start, periods=n, freq=freq or bar, tz=tz)
    got = [np.asarray(program(at, tz, bar).backtest(t=index, engine=e)) for e in ENGINES]
    for g in got[1:]:
        np.testing.assert_array_equal(g, got[0])
    return [x.strftime("%d %H:%M %Z") for x in index[got[0] == 1.0]]


class SessionClose(unittest.TestCase):
    def test_the_bar_that_ends_at_the_time(self):
        self.assertEqual(fires("03:00", NY, "1h", "2024-03-10 00:00", 40), ["10 01:00 EST", "11 02:00 EDT"])
        self.assertEqual(fires("04:00", NY, "4h", "2024-11-03 00:00", 8), ["03 03:00 EST", "04 03:00 EST"])
        self.assertEqual(fires("02:30", NY, "1h", "2024-03-10 00:00", 24), ["10 01:00 EST"])  # a time that is skipped
        self.assertEqual(fires("01:30", NY, "15min", "2024-11-03 00:00", 100), ["03 01:15 EDT"])  # one that comes twice
        self.assertEqual(fires("24:00", NY, "1h", "2024-11-03 00:00", 49), ["03 23:00 EST", "04 23:00 EST"])
        self.assertEqual(fires("16:00", NY, "1h", "2024-03-08 00:00", 95),
                         ["08 15:00 EST", "09 15:00 EST", "10 15:00 EDT", "11 15:00 EDT"])

    def test_every_zone_time_and_bar(self):
        g = np.random.default_rng(0)
        for k in range(360):
            tz, night = ZONES[k % len(ZONES)], NIGHTS[g.integers(len(NIGHTS))]
            bar = int(g.choice([5, 15, 30, 60, 120, 240, 720]))
            at = "24:00" if k % 24 == 0 else f"{g.integers(0, 24):02d}:{g.choice([0, 15, 30, 45]):02d}"
            start = pd.Timestamp(night).value // 1000 - (24 * 60 + int(g.integers(0, 24)) * 60) * MIN
            us = np.arange(start, start + 4 * 1440 * MIN, bar * MIN)
            if k % 3 == 0:  # missing bars
                us = us[np.sort(g.choice(len(us), int(len(us) * 0.8), replace=False))]
            want, s = by_hand(us, at, tz, bar * MIN), program(at, tz, f"{bar}min")
            for engine in ENGINES:
                with self.subTest(tz=tz, at=at, bar=bar, night=night, engine=engine):
                    np.testing.assert_array_equal(np.asarray(s.backtest(t=us, engine=engine)), want)
                    if k % 12 == 0:  # live, restored halfway
                        live, half = s.live(engine=engine), len(us) // 2
                        got = [live.update(t=float(u)) for u in us[:half]]
                        live = load_state(s, live.state_bytes(), engine=ENGINES[-1])
                        np.testing.assert_array_equal(got + [live.update(t=float(u)) for u in us[half:]], want)

    @unittest.skipUnless(weir.engine() == "rust", "the Rust engine isn't built")
    def test_a_saved_file_computes_the_same(self):
        """The file carries the shifted offsets, and Rust reads the field from them."""
        from test_calendar_fields_rust import SavedProgram
        for at, tz, bar in (("03:00", NY, 60), ("01:30", NY, 15), ("00:45", "America/Havana", 30),
                            ("02:15", "Australia/Lord_Howe", 5)):
            lines = program(at, tz, f"{bar}min").saved_ir()
            self.assertEqual(lines.split("\n", 1)[0], "weir-ir 24")
            self.assertIn(f" {tz}+{bar * MIN}us ", lines)
            saved = SavedProgram(lines)
            for night in NIGHTS:
                us = np.arange(0, 3 * 1440, bar) * float(MIN) + pd.Timestamp(night).value // 1000 - 1440 * MIN
                np.testing.assert_array_equal(saved.batch([us])[0], by_hand(us.astype(int), at, tz, bar * MIN))

    @unittest.skipUnless(weir.engine() == "rust", "the Rust engine isn't built")
    def test_a_file_saved_before_keeps_its_answer(self):
        """Design 0042, D9: the fault is in the file's text, so an old file still fires a bar late."""
        from test_calendar_fields_rust import SavedProgram
        with before_the_fix():
            s = program("03:00", NY, "1h")
            saved = s.saved_ir()
        self.assertEqual(fingerprint(saved), 12249102711324945272)  # as 0.8.1 compiled it
        us = (pd.date_range("2024-03-10 00:00", periods=5, freq="1h", tz=NY).as_unit("us").asi8).astype(float)
        self.assertEqual(SavedProgram(saved).batch([us])[0].tolist(), [0.0, 0.0, 1.0, 0.0, 0.0])
        self.assertEqual(np.asarray(program("03:00", NY, "1h").backtest(t=us)).tolist(), [0.0, 1.0, 0.0, 0.0, 0.0])
        live = s.live()
        live.update(t=us[0])
        with self.assertRaises(weir.WrongProgramError):  # and live state from before is refused
            load_state(program("03:00", NY, "1h"), live.state_bytes())

    def test_programs_it_does_not_touch(self):
        """Their fingerprints on main before the fix: no clock change can alter them, or bars of a day."""
        for args, want in ((("16:00", NY, "1h"), 3589714964086906855), (("09:30", NY, None), 1718654489432682844),
                           (("16:00", "UTC", "1h"), 11039534252401296897),
                           (("15:00", "Asia/Tokyo", "5min"), 5460339592077011560),
                           (("15:30", "Asia/Kolkata", "15min"), 7605047347155064141),
                           (("16:00", NY, "1d"), 18319204804798971498)):
            self.assertEqual(fingerprint(program(*args).program_text()), want, args)
        self.assertEqual(fires("24:00", NY, "1D", "2024-11-01", 5), [f"{d:02d} 00:00 {z}" for d, z in (
            (1, "EDT"), (2, "EDT"), (3, "EDT"), (4, "EST"), (5, "EST"))])

    def test_an_open_fires_once_a_day(self):
        self.assertEqual(fires("01:30", NY, None, "2024-11-03 00:00", 60, "30min"), ["03 01:30 EDT", "04 01:30 EST"])
        self.assertEqual(fires("09:30", NY, None, "2024-11-02 00:00", 100, "30min"), ["02 09:30 EDT", "03 09:30 EST"])
        self.assertEqual(fires("02:30", NY, None, "2024-03-10 00:00", 40, "30min"), ["10 03:00 EDT"])  # skipped
        g = np.random.default_rng(1)
        for k in range(240):
            tz, night = ZONES[k % len(ZONES)], NIGHTS[g.integers(len(NIGHTS))]
            at = f"{g.integers(0, 24):02d}:{g.choice([0, 15, 30, 45]):02d}"
            start = pd.Timestamp(night).value // 1000 - 1440 * MIN
            us = np.arange(0, 3 * 1440, int(g.choice([5, 15, 60]))) * MIN + start
            if k % 3 == 0:
                us = us[np.sort(g.choice(len(us), len(us) // 3, replace=False))]
            want = by_hand(us, at, tz, 0)
            for engine in ENGINES:
                with self.subTest(tz=tz, at=at, night=night, engine=engine):
                    np.testing.assert_array_equal(np.asarray(program(at, tz, None).backtest(t=us, engine=engine)), want)

    def test_only_where_a_change_can_matter(self):
        """The new text is used where some data gives another answer with the old one, and only near that."""
        g = np.random.default_rng(2)
        same = other = 0
        for k in range(600):
            tz = ZONES[k % len(ZONES)]
            bar = [None, 5, 30, 60, 240][k % 5]
            at = f"{g.integers(0, 24) if k % 2 else g.integers(0, 4):02d}:{g.choice([0, 15, 30, 45]):02d}"
            h, m = map(int, at.split(":"))
            matters = clock_change_matters(tz, (h * 60 + m) * MIN, (bar or 0) * MIN)
            new, length = text(at, tz, bar and f"{bar}min"), bar or 5
            with before_the_fix():
                old = program(at, tz, bar and f"{bar}min")
            self.assertEqual(new != old.program_text(), matters)
            if matters:
                other += 1
                continue
            same += 1
            for night in NIGHTS[k % 3::3]:
                us = np.arange(0, 2 * 1440, length) * MIN + pd.Timestamp(night).value // 1000 - 1440 * MIN
                us = us[np.sort(g.choice(len(us), len(us) // 2, replace=False))]
                np.testing.assert_array_equal(np.asarray(old.backtest(t=us)), by_hand(us, at, tz, (bar or 0) * MIN),
                                              f"{tz} {at} {bar} {night}")
        self.assertGreater(min(same, other), 60)

    def test_a_day_that_comes_back(self):
        """In St John's the clocks went back at 00:01, into the evening before. Its close still fires when the data
        starts, or has a gap, in the minute between."""
        tz = "America/St_Johns"
        first = pd.Timestamp("1987-10-25 02:30", tz="UTC")  # 00:00 on the 25th; a minute later it is 23:01 on the 24th
        for lead in ([], [first - pd.Timedelta(days=2)]):
            index = pd.DatetimeIndex(lead + list(pd.date_range(first, periods=1600, freq="1min"))).tz_convert(tz)
            us = index.as_unit("us").asi8
            for at, bar in (("23:30", 1), ("12:00", 1), ("23:30", 0)):
                got = np.asarray(program(at, tz, f"{bar}min" if bar else None).backtest(t=us))
                np.testing.assert_array_equal(got, by_hand(us, at, tz, bar * MIN))
            self.assertIn("24 23:29", [x.strftime("%d %H:%M") for x in index[
                np.asarray(program("23:30", tz, "1min").backtest(t=us)) == 1.0]])

    def test_a_strategy_closes_on_that_bar(self):
        @strategy(size=units(1))
        def night(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(1.0, exit_on_close=session_close(t, "03:00", NY, bar="1h"))
        index = pd.date_range("2024-03-09 22:00", periods=8, freq="1h", tz=NY)
        p = np.arange(8.0) + 100.0
        for engine in ENGINES:
            trades = night.backtest(pd.DataFrame({k: p for k in ("open", "high", "low", "close")}, index=index),
                                    engine=engine).trades
            self.assertEqual(trades["exit_time"].iloc[0], pd.Timestamp("2024-03-10 01:00", tz=NY))


if __name__ == "__main__":
    unittest.main()
