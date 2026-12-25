"""``session_close(t, at, tz, bar=)`` across clock changes: the first bar of each local day whose end, the local time at
``t + bar``, reaches ``at``. Checked against Python's ``zoneinfo``, bar by bar, with no use of the package's own code."""

import datetime as dt
import os
import sys
import unittest
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import Orders, Price, Ratio, Time, load_state, session_close, signal, strategy, units, where  # noqa: E402
from weir.snapshot import fingerprint  # noqa: E402

from calendar_fields_compat import before_the_fix  # noqa: E402

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
NY, MIN = "America/New_York", 60_000_000
# a skipped and a repeated midnight, a half-hour change, a day that didn't exist (Apia), and no changes at all
ZONES = (NY, "Europe/London", "America/Sao_Paulo", "America/Havana", "Asia/Beirut", "Australia/Lord_Howe",
         "Pacific/Apia", "America/St_Johns", "Asia/Tokyo", "UTC")
NIGHTS = ("2024-03-10 07:00", "2024-11-03 06:00", "2024-03-31 01:00", "2024-10-27 01:00", "2018-11-04 03:00",
          "2018-02-18 02:00", "2018-11-04 05:00", "2024-03-30 22:00", "2024-04-06 15:00", "2024-10-05 15:30",
          "2011-12-30 10:00", "2024-03-10 05:30")


def program(at, tz, bar):
    @signal
    def closes(t: Time) -> Ratio:
        return where(session_close(t, at, tz, bar=bar), 1.0, 0.0)
    return closes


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


def fires(at, tz, bar, start, n):
    index = pd.date_range(start, periods=n, freq=bar, tz=tz)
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
        for at, tz, bar in (("03:00", NY, 60), ("01:30", NY, 15), ("00:30", "America/Sao_Paulo", 30),
                            ("02:15", "Australia/Lord_Howe", 5)):
            text = program(at, tz, f"{bar}min").saved_ir()
            self.assertEqual(text.split("\n", 1)[0], "weir-ir 24")
            self.assertIn(f" {tz}+{bar * MIN}us ", text)
            saved = SavedProgram(text)
            for night in NIGHTS:
                us = np.arange(0, 3 * 1440, bar) * float(MIN) + pd.Timestamp(night).value // 1000 - 1440 * MIN
                np.testing.assert_array_equal(saved.batch([us])[0], by_hand(us.astype(int), at, tz, bar * MIN))

    @unittest.skipUnless(weir.engine() == "rust", "the Rust engine isn't built")
    def test_a_file_saved_before_keeps_its_answer(self):
        """Design 0042, D9: the fault is in the file's text, so an old file still fires a bar late."""
        from test_calendar_fields_rust import SavedProgram
        with before_the_fix():
            s = program("03:00", NY, "1h")
            text = s.saved_ir()
        self.assertEqual(fingerprint(text), 12249102711324945272)  # as 0.8.1 compiled it
        us = (pd.date_range("2024-03-10 00:00", periods=5, freq="1h", tz=NY).as_unit("us").asi8).astype(float)
        self.assertEqual(SavedProgram(text).batch([us])[0].tolist(), [0.0, 0.0, 1.0, 0.0, 0.0])
        self.assertEqual(np.asarray(program("03:00", NY, "1h").backtest(t=us)).tolist(), [0.0, 1.0, 0.0, 0.0, 0.0])
        live = s.live()
        live.update(t=us[0])
        with self.assertRaises(weir.WrongProgramError):  # and live state from before is refused
            load_state(program("03:00", NY, "1h"), live.state_bytes())

    def test_programs_it_does_not_touch(self):
        """Their fingerprints on main before the fix: no clock changes, or bars of a day."""
        for args, want in ((("16:00", "UTC", "1h"), 11039534252401296897),
                           (("15:00", "Asia/Tokyo", "5min"), 5460339592077011560),
                           (("15:30", "Asia/Kolkata", "15min"), 7605047347155064141),
                           (("16:00", NY, "1d"), 18319204804798971498)):
            self.assertEqual(fingerprint(program(*args).program_text()), want, args)
        self.assertEqual(fires("24:00", NY, "1D", "2024-11-01", 5), [f"{d:02d} 00:00 {z}" for d, z in (
            (1, "EDT"), (2, "EDT"), (3, "EDT"), (4, "EST"), (5, "EST"))])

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
