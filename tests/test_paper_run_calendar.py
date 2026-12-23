"""The bars a paper run expects (``calendar=``, W0948; design 0034, §3.7).

* **The grid**, against days written out by hand: a session with a break, a half day, a holiday, a change of the
  clocks, sessions over midnight, ``"24/7"`` and ``"FX"``; daily bars by date and by open.
* **The count**: bars taken out at random are the ones reported, by session; the journal and the steps are the backtest's.
* **Bars off the grid** stop the run; a session's last bar ends at the close, live too.
* **Restarts**: a run killed at every write tells each session's count once, and the same one.
* **Settings**: the calendar is the run's; one of the user's own must be given again."""

import contextlib
import datetime as dt
import os
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from test_paper_run import ENGINES, MIN, Runs, bits, cells, cross, quiet, unsynced, us  # noqa: E402
from test_paper_run_follow import SECOND, Feed, lines  # noqa: E402
from test_paper_run_restarts import Killed, killed_at, pair  # noqa: E402
import weir  # noqa: E402
from weir import Calendar  # noqa: E402
from weir.run import CsvBars, DataError, FollowBars, Refused, Runner, replay  # noqa: E402
from weir.run import expected  # noqa: E402

NY = "America/New_York"
# Friday 8 March 2024, Monday 11 March (the clocks changed on Sunday), a half day, a holiday
STOCKS = Calendar.session(NY, "09:30", "16:00", early_closes={"2024-03-12": "13:00"}, holidays=["2024-03-13"])
LUNCH = Calendar.session("Asia/Hong_Kong", "09:30", "16:00", breaks=("12:00", "13:00"))


def times(day, *clock, tz=NY) -> list:
    return [int(us(pd.DatetimeIndex([pd.Timestamp(f"{day} {c}", tz=tz).tz_convert("UTC")]))[0]) for c in clock]


def grid_of(calendar, bar_us, start, stop) -> list:
    """(start, end) of every bar the grid has between two instants."""
    g = expected.Grid(calendar, bar_us)
    out = []
    t = start
    while g.bar(t) is None:
        t += MIN
    out.append(g.bar(t))
    return [b[:2] for b in [*out, *g.after(out[0][0], stop)]]


def hourly(day, first, last_end, tz=NY, minutes=60):
    """The bars of a session, counted by hand from its open."""
    a, z = times(day, first, last_end, tz=tz)
    return [(t, min(t + minutes * MIN, z)) for t in range(a, z, minutes * MIN)]


class TheGrid(unittest.TestCase):
    def test_a_stock_exchange(self):
        want = [*hourly("2024-03-08", "09:30", "16:00"), *hourly("2024-03-11", "09:30", "16:00"),
                *hourly("2024-03-12", "09:30", "13:00"), *hourly("2024-03-14", "09:30", "16:00")]
        self.assertEqual(len(want), 7 + 7 + 4 + 7)
        a, z = times("2024-03-08", "00:00")[0], times("2024-03-15", "00:00")[0]
        self.assertEqual(grid_of(STOCKS, 60 * MIN, a, z), want)
        self.assertEqual(want[6][1] - want[6][0], 30 * MIN)

    def test_a_break(self):
        want = hourly("2024-03-08", "09:30", "12:00", "Asia/Hong_Kong") + hourly("2024-03-08", "13:00", "16:00",
                                                                               "Asia/Hong_Kong")
        a, z = times("2024-03-08", "00:00", "23:00", tz="Asia/Hong_Kong")
        self.assertEqual(grid_of(LUNCH, 60 * MIN, a, z), want)

    def test_all_day_and_forex(self):
        a = times("2024-03-08", "00:00", tz="UTC")[0]
        got = grid_of("24/7", 240 * MIN, a, a + 3 * 1440 * MIN)
        self.assertEqual(got, [(a + k * 240 * MIN, a + (k + 1) * 240 * MIN) for k in range(18)])
        # 17:00 New York, Sunday to Friday: 22:00 UTC before the clocks change and 21:00 after
        fri = times("2024-03-08", "16:00")[0]
        sun = times("2024-03-10", "17:00")[0]
        self.assertEqual(sun % (1440 * MIN), 21 * 60 * MIN)
        got = grid_of("FX", 60 * MIN, fri, sun + 121 * MIN)
        self.assertEqual(got, [(t, t + 60 * MIN) for t in (fri, sun, sun + 60 * MIN, sun + 120 * MIN)])

    def test_daily_bars(self):
        g = expected.Grid(STOCKS, 1440 * MIN)
        for day, close in (("2024-03-08", "16:00"), ("2024-03-12", "13:00")):
            start, end = times(day, "09:30", close)
            date = (dt.date.fromisoformat(day) - dt.date(1970, 1, 1)).days
            for t in (start, times(day, "00:00")[0], times(day, "00:00", tz="UTC")[0]):
                self.assertEqual(g.bar(t), (start, end, date))
            self.assertIn("stamped with its date", g.problem(start + MIN))
        self.assertIsNone(g.bar(times("2024-03-13", "00:00")[0]))
        self.assertIn("outside the sessions", g.problem(times("2024-03-13", "09:30")[0]))
        self.assertEqual(g.ends(np.array(times("2024-03-12", "09:30", "10:00"))).tolist(),
                         [times("2024-03-12", "13:00")[0], times("2024-03-13", "10:00")[0]])

    def test_every_bar_of_a_year_is_found(self):
        for calendar, bar in ((STOCKS, 15 * MIN), ("FX", 60 * MIN), (LUNCH, 30 * MIN), ("24/7", 1440 * MIN)):
            g = expected.Grid(calendar, bar)
            starts, ends, dates = (a.astype(np.int64) for a in g.table.piece(2024))
            some = np.arange(0, len(starts), 7)
            for i in some.tolist():
                self.assertEqual(g.bar(int(starts[i])), (starts[i], ends[i], dates[i]))
            self.assertEqual(g.ends(starts[some]).tolist(), ends[some].tolist())
            follow = [b[0] for b in g.after(int(starts[0]), int(starts[500 if len(starts) > 500 else 300]))]
            self.assertEqual(follow, starts[1:len(follow) + 1].tolist())

    def test_problems(self):
        g = expected.Grid(STOCKS, 60 * MIN)
        self.assertIn("next one opens at 2024-03-08T14:30", g.problem(times("2024-03-08", "09:00")[0]))
        self.assertIn("don't start then", g.problem(times("2024-03-08", "10:00")[0]))
        self.assertIn("covers", g.problem(-10 ** 17))
        for bar in (7 * MIN, 2880 * MIN):
            with self.assertRaisesRegex(Refused, "divide a day"):
                expected.Grid("24/7", bar)


def session_bars(days, minutes=30, seed=0) -> pd.DataFrame:
    """Bars of STOCKS on ``days``, by hand, with prices on a quarter grid."""
    t = [b[0] for d, close in days for b in hourly(d, "09:30", close, minutes=minutes)]
    c = 20.0 + np.cumsum(np.random.default_rng(seed).integers(-2, 3, len(t))) * 0.25
    o = np.r_[c[:1], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.25, "low": np.minimum(o, c) - 0.25, "close": c},
                        index=pd.DatetimeIndex(np.array(t, dtype="datetime64[us]"), name="t").tz_localize("UTC"))


WEEK = [("2024-03-08", "16:00"), ("2024-03-11", "16:00"), ("2024-03-12", "13:00"), ("2024-03-14", "16:00"),
        ("2024-03-15", "16:00")]


class Calendars(Runs):
    def told(self, d) -> list:
        return [(int(e["t"]), e["instrument"], int(e["detail"].split()[0])) for e in cells(os.path.join(d, "events.csv"))
                if e["event"] == "missing"]

    def warned(self, fn):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            out = fn()
        return out, [str(w.message) for w in seen if "W0948" in str(w.message)]

    def go(self, s, data, d, **kw):
        return Runner(s, bars=CsvBars(data), run_dir=d, bar="30min", calendar=STOCKS, **kw).until_end()


class Missing(Calendars):
    @unsynced()
    def test_bars_taken_out_are_the_ones_reported(self):
        df = session_bars(WEEK)
        dates = df.index.tz_convert(NY).strftime("%Y-%m-%d")
        rng = np.random.default_rng(5)
        for k in range(12):
            gone = np.sort(rng.choice(np.arange(1, len(df) - 1), int(rng.integers(0, 20)), replace=False))
            data = df.drop(df.index[gone])
            d = self.dir()
            run, warned = self.warned(lambda: self.go(cross, data, d, engine=ENGINES[k % len(ENGINES)]))
            want = {}
            for i in gone.tolist():
                want.setdefault(dates[i], []).append(int(us(df.index[[i]])[0]))
            self.assertEqual(self.told(d), [(v[0], "cross", len(v)) for _, v in sorted(want.items())])
            self.assertEqual([w.split("session of ")[1][:10] for w in warned], sorted(want))
            res = quiet(cross.backtest, data)
            self.assertEqual([bits(x) for x in run.equity], [bits(x) for x in res.equity])
            self.assertEqual(replay(d, cross).steps, len(data))

    @unsynced()
    def test_a_panel(self):
        """A missing instrument, a missing step, and one that is delisted and isn't expected any more."""
        df = session_bars(WEEK[:3])
        rows = [dict(t=int(us(df.index[[i]])[0]), instrument=x, _delist=float(x == "B" and i == 30), **df.iloc[i].to_dict())
                for i in range(len(df)) for x in "AB" if not (x == "B" and (i in (3, 4, 14) or i > 30)) and i != 20]
        d = self.dir()
        _, warned = self.warned(lambda: self.go(pair, pd.DataFrame(rows), d))
        t = us(df.index)
        self.assertEqual(self.told(d), [(t[3], "B", 2), (t[14], "B", 3)])
        self.assertIn("W0948: 2 expected bars of the session of 2024-03-08 never came, the first 'B' at "
                      "2024-03-08T16:00:00.000000Z", warned[0])

    @unsynced()
    def test_nothing_without_a_calendar(self):
        df = session_bars(WEEK[:2])
        run, warned = self.warned(lambda: Runner(cross, bars=CsvBars(df.drop(df.index[[3, 4]])), run_dir=self.dir(),
                                                 bar="30min").until_end())
        self.assertEqual((warned, self.told(run.run_dir)), ([], []))
        with open(os.path.join(run.run_dir, "run.toml"), encoding="utf-8") as f:
            self.assertIn('missing_bars = "not counted: the run has no calendar"', f.read())
        with self.assertRaisesRegex(ValueError, "needs their length"):
            Runner(cross, bars=CsvBars(df), run_dir=self.dir(), calendar="24/7")

    @unsynced()
    def test_daily_bars_by_date(self):
        days = pd.DatetimeIndex(["2024-03-08", "2024-03-11", "2024-03-12", "2024-03-15"], tz="UTC")  # not the 14th
        df = pd.DataFrame({c: [20.0, 21.0, 20.5, 22.0] for c in ("open", "high", "low", "close")}, index=days)
        d = self.dir()
        _, warned = self.warned(lambda: Runner(cross, bars=CsvBars(df), run_dir=d, bar="1D", calendar=STOCKS).until_end())
        self.assertEqual(self.told(d), [(times("2024-03-14", "09:30")[0], "cross", 1)])
        self.assertIn("1 expected bar of the session of 2024-03-14 never came", warned[0])


class OffTheGrid(Calendars):
    def test_they_stop_the_run(self):
        df = session_bars(WEEK[:1])
        for clock, why in (("09:00", "outside the sessions"), ("16:00", "outside the sessions"), ("11:10", "don't start")):
            extra = pd.concat([df, df.iloc[[0]].set_axis(pd.DatetimeIndex(np.array(times("2024-03-08", clock), dtype=(
                "datetime64[us]"))).tz_localize("UTC"))]).sort_index()
            extra = extra.drop(df.index[3]) if clock == "11:10" else extra  # or the overlap is what stops it
            d = self.dir()
            with self.assertRaisesRegex(DataError, why):
                self.go(cross, extra, d)
            self.assertEqual([e["event"] for e in cells(os.path.join(d, "events.csv")) if e["event"] != "missing"],
                             ["start", "rejected", "stop"])
        days = [times("2024-03-08", "00:00", tz="UTC")[0], times("2024-03-08", "09:30")[0]]
        two = pd.DataFrame({"t": days, **{c: [1.0, 1.0] for c in ("open", "high", "low", "close")}})
        with self.assertRaisesRegex(DataError, "closer than the run's `bar=`"):
            Runner(cross, bars=CsvBars(two), run_dir=self.dir(), bar="1D", calendar=STOCKS).until_end()

    def test_the_last_bar_ends_at_the_close_on_a_live_feed(self):
        """With bars of an hour the last one is half an hour long: it comes at 16:00, and isn't early."""
        df = session_bars(WEEK[:1], minutes=60).reset_index()
        df["t"] = us(df["t"])
        ends = [b[1] for b in hourly("2024-03-08", "09:30", "16:00")]
        for calendar in (STOCKS, None):
            feed = Feed(os.path.join(self.tmp, f"feed{calendar is None}.csv"), *lines(df), ends)
            with feed.clock():
                run = Runner(cross, bars=FollowBars(feed.path), run_dir=self.dir(), bar="1h", calendar=calendar)
                feed.on_end = run.stop
                if calendar is None:
                    with self.assertRaisesRegex(DataError, "before its end"):
                        run.forever()
                else:
                    self.assertEqual(len(run.forever().equity), 7)

    def test_a_feed_that_stops_is_told_when_the_session_is_over(self):
        for gone, n in (([2, *range(9, 13)], 5), ([2], 1)):  # with the day's last four, and when its last bar came
            with self.subTest(n=n):
                self.told_live(gone, n)

    def told_live(self, gone, count):
        df = session_bars(WEEK[:2]).reset_index()
        df["t"] = us(df["t"])
        keep = df.drop(index=gone)
        ends = [int(t) + 30 * MIN + SECOND for t in keep["t"]]
        feed = Feed(os.path.join(self.tmp, f"feed{count}.csv"), *lines(keep), ends)
        when = []
        real = Runner._tell_missing

        def tell(run, sessions):
            when.extend((feed.now, s) for s in sessions)
            return real(run, sessions)
        with feed.clock(), mock.patch.object(Runner, "_tell_missing", tell):
            run = Runner(cross, bars=FollowBars(feed.path), run_dir=self.dir(), bar="30min", calendar=STOCKS)
            feed.on_end = run.stop
            quiet(run.forever)
        (now, (_, n, first, _)), = when
        close = times("2024-03-08", "16:00")[0]
        self.assertEqual((n, first), (count, int(df["t"][2])))
        self.assertTrue(close + 30 * MIN <= now < close + 180 * MIN, now - close)


    def test_a_bar_held_over_a_sleep_is_not_missing(self):
        """The last bar came a second early and is held; then the computer slept past the session's end."""
        df = session_bars(WEEK[:1]).reset_index()
        df["t"] = us(df["t"])
        close = times("2024-03-08", "16:00")[0]
        ends = [int(t) + 30 * MIN + SECOND for t in df["t"][:-1]] + [close - SECOND]
        feed = Feed(os.path.join(self.tmp, "feed.csv"), *lines(df), ends)
        real, slept = feed.pause, []

        def pause(seconds):
            if feed.now >= close - SECOND and not slept:
                slept.append(feed.now)
                feed.now += 7200 * SECOND
            else:
                real(seconds)
        with feed.clock(), mock.patch("weir.run.follow._pause", pause):
            run = Runner(cross, bars=FollowBars(feed.path), run_dir=self.dir(), bar="30min", calendar=STOCKS)
            feed.on_end = run.stop
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                run.forever()
        self.assertEqual((len(slept), len(run.equity), self.told(run.run_dir)), (1, 13, []))

    def test_a_daily_bar_right_after_the_close(self):
        """A job at 16:05 has the day's bar with the calendar, and only after midnight without it."""
        days = pd.DatetimeIndex(["2024-03-07", "2024-03-08"], tz="UTC")
        df = pd.DataFrame({c: [20.0, 21.0] for c in ("open", "high", "low", "close")}, index=days)
        now = times("2024-03-08", "16:05")[0]
        with mock.patch("weir.run.runner._clock_us", lambda: now):
            for calendar, n in ((STOCKS, 2), (None, 1)):
                run = Runner(cross, bars=CsvBars(df), run_dir=self.dir(), bar="1D", calendar=calendar).until_end()
                self.assertEqual((len(run.equity), len(run.left_out)), (n, 2 - n))


class Restarts(Calendars):
    @unsynced()
    def test_killed_at_every_write(self):
        df = session_bars(WEEK[:3], minutes=30)
        df = df.drop(df.index[[2, 3, 11, 15, 25, 27, 28]]).iloc[8:22]
        rows = [dict(t=int(us(df.index[[i]])[0]), instrument=x, **df.iloc[i].to_dict()) for i in range(len(df))
                for x in "AB" if not (x == "B" and i in (3, 6, 7))]
        for s, data in ((cross, df), (pair, pd.DataFrame(rows))):
            whole = self.dir()
            with killed_at(0, 0) as seen:
                quiet(self.go, s, data, whole)
            want = self.told(whole)
            self.assertEqual(len(want), 2 + (s is pair) * 0)
            for n in range(1, seen[0] + 1):
                d = self.dir()
                with killed_at(n, 1.0 if n % 2 else 0.5), contextlib.suppress(Killed):
                    quiet(self.go, s, data, d)
                quiet(self.go, s, data, d)
                self.assertEqual(self.told(d), want, n)

    @unsynced()
    def test_stopped_inside_a_session(self):
        """Told at the stop, and again at the end if there were more."""
        df = session_bars(WEEK[:2])
        data = df.drop(df.index[[2, 6, 9]])
        for cut, counts in ((4, [1, 3]), (12 - 3, [3])):
            d = self.dir()
            quiet(self.go, cross, data.iloc[:cut], d)
            quiet(self.go, cross, data, d)
            self.assertEqual([n for _, _, n in self.told(d)], counts)

    def test_the_calendar_is_the_runs_own(self):
        df = session_bars(WEEK[:2])
        d = self.dir()
        self.go(cross, df.iloc[:9], d)
        with self.assertRaisesRegex(Refused, "pass it again"):
            Runner(cross, bars=CsvBars(df), run_dir=d)
        for other in ("24/7", Calendar.session(NY, "09:30", "16:00")):
            with self.assertRaisesRegex(Refused, "`calendar` was"):
                Runner(cross, bars=CsvBars(df), run_dir=d, calendar=other)
        self.assertEqual(len(self.go(cross, df, d).equity), 26)
        d = self.dir()
        t = pd.date_range("2024-01-01", periods=40, freq="30min", tz="UTC")
        Runner(cross, bars=CsvBars(df.iloc[:20].set_axis(t[:20])), run_dir=d, bar="30min", calendar="24/7").until_end()
        run = Runner(cross, bars=CsvBars(df.iloc[:20].set_axis(t[20:])), run_dir=d).until_end()
        self.assertEqual((run.grid.name, len(run.equity)), ("24/7", 40))


class PlantedBugs(Calendars):
    @unsynced()
    def test_a_missing_bar_not_seen_over_a_night(self):
        df = session_bars(WEEK[:2])
        data = df.drop(df.index[[12, 13]])  # the last bar of one session and the first of the next
        d = self.dir()
        quiet(self.go, cross, data, d)
        self.assertEqual([n for _, _, n in self.told(d)], [1, 1])
        real = expected.Missing.step

        def same_session_only(self, t, present, gone=()):
            if self.last is not None and self.grid.bar(t)[2] != self.date:
                self.last = self.grid.bar(t)[0]
            return real(self, t, present, gone)
        with mock.patch.object(expected.Missing, "step", same_session_only):
            d = self.dir()
            quiet(self.go, cross, data, d)
            self.assertEqual(self.told(d), [])


if __name__ == "__main__":
    unittest.main()
