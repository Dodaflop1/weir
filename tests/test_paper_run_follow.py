"""A paper run in real time (``weir.run.FollowBars`` and the runner's clock; design 0034, phase 2).

* **The run is the backtest**: bars written line by line while the clock moves give the same steps as the file replayed
  with the same arrival times, on both engines; so does a run killed or stopped in between.
* **Lines**: half a line isn't read; CSV and JSON lines, a file, a directory and standard input give the same bars.
* **The clock**: a cross-section closes at its deadline with nothing new written; a bar a little early is held until its
  end, one earlier than that stops the run.
* **What isn't whole is left**: a stop leaves the open cross-section, and the next start takes it.
* **Real processes**: a feed written by one while ``weir run`` follows it, stopped by a signal and continued.

Everything but the last runs on a clock of its own: nothing sleeps."""

import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from test_paper_run import CommandLine  # noqa: E402
from test_paper_run import (ENGINES, PYTHON, Runs, arriving, bars, bits, cells, cross, day_files,  # noqa: E402
                            feature_cases, panel_cases, quiet, random_cases, spacing, unsynced, us,
                            utc, with_delist)
from test_paper_run_restarts import QUARTER, Killed, killed_at, pair, record, two  # noqa: E402
import weir  # noqa: E402
from weir.run import CsvBars, DataError, FollowBars, Refused, Runner, replay  # noqa: E402
from weir.run import follow as follow_module  # noqa: E402
from weir.run import runner as runner_module  # noqa: E402
from weir.run.sources import iso  # noqa: E402

SECOND = 1_000_000


def lines(df, kind="csv") -> tuple:
    """``(header, a line per bar)`` of a frame with a column ``t``, floats exact."""
    names = [c for c in df.columns if c != "arrived"]
    rows = df[names].to_dict("records")
    if kind == "jsonl":
        return "", [json.dumps({k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}) + "\n"
                    for r in rows]
    return ",".join(names) + "\n", [",".join(repr(v) if isinstance(v, float) else str(v) for v in r.values()) + "\n"
                                    for r in rows]


def rows_so_far(path) -> int:
    """The rows in an output file that a run may still be writing: its whole lines, less the header. A file that isn't
    there, or has no whole header yet, has none."""
    try:
        with open(path, encoding="utf-8", newline="") as f:
            return max(f.read().count("\n") - 1, 0)
    except FileNotFoundError:
        return 0


def flat(df):
    """An indexed frame as columns ``t``, ``instrument`` and the inputs."""
    out = df.reset_index()
    out = out.rename(columns={out.columns[0]: "t"})
    out["t"] = us(pd.DatetimeIndex(out["t"]))
    return out


class Feed:
    """A program that writes bars, and the clock it lives by. ``when``: each line's time, in µs. Whenever the run
    waits, the clock moves to the next thing that happens: a line, or the end of the wait."""

    def __init__(self, path, header, rows, when, now=None):
        self.path = path
        self.todo = sorted(zip(when, range(len(rows)), rows))
        self.now = self.todo[0][0] - 1 if now is None else now
        self.on_end = None
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(header)
        self.write()

    def write(self):
        due = [x for x in self.todo if x[0] <= self.now]
        self.todo = self.todo[len(due):]
        if due:
            with open(self.path, "a", encoding="utf-8", newline="") as f:
                f.write("".join(x[2] for x in due))

    def pause(self, seconds):
        end = self.now + max(1, round(seconds * 1e6))
        if not self.todo and self.on_end is not None:
            self.on_end()
        # never past a line that is due
        self.now = min(end, self.todo[0][0]) if self.todo and self.todo[0][0] > self.now else end
        self.write()

    @contextlib.contextmanager
    def clock(self):
        hour = 3600 * SECOND  # one wait, not many short ones: until a line, or whatever the run waits for
        with mock.patch.object(follow_module, "_pause", self.pause), \
                mock.patch.object(follow_module, "STEP_S", 3600.0), \
                mock.patch.object(runner_module, "PATIENCE_US", hour), \
                mock.patch.object(runner_module, "_clock_us", lambda: self.now), \
                mock.patch.object(follow_module.time, "monotonic", lambda: self.now / 1e6):
            yield self


class Live(Runs):
    def path(self, name="feed.csv"):
        self.n += 1
        return os.path.join(self.tmp, f"{self.n}-{name}")

    def feed(self, data, when, kind="csv", **kw):
        return Feed(self.path(f"feed.{kind}"), *lines(data, kind), when, **kw)

    def follow(self, s, feed, d, **kw):
        """Run until everything is written and used."""
        run = Runner(s, bars=FollowBars(feed.path), run_dir=d, **kw)
        waits = [0]

        def on_end():
            waits[0] += 1
            if waits[0] > 3:
                run.stop()
        feed.on_end = on_end
        return run.forever()


def first_line(feed):
    """The feed, with its first line written (JSON has no header)."""
    feed.now = max(feed.now, feed.todo[0][0]) if feed.todo else feed.now
    feed.write()
    return feed


class TheRunIsTheReplay(Live):
    """The oracle is the replay of the same bars with the same arrival times (tests/test_paper_run.py: it is the
    backtest)."""

    @unsynced()
    def check(self, programs, late=0.0, kind="csv", kills=0):
        for k, (name, s, df) in enumerate(programs):
            engine = ENGINES[k % len(ENGINES)]
            step = spacing(df) if isinstance(df.index, pd.MultiIndex) else int(np.diff(us(df.index)).min())
            data = flat(df)
            data["arrived"] = data["t"] + step
            if late:
                data = arriving(df, k, late, step)
                data = data if "t" in data else flat(data)
            data = data.sort_values("arrived", kind="stable").reset_index(drop=True)
            # one line at a time: the feed's order is the order of arrival, and no two come at once
            data["arrived"] = np.maximum.accumulate(data["arrived"].to_numpy() + np.arange(len(data)) % 1000)
            panel = "instrument" in data
            kw = dict(bar=f"{step}us", engine=engine)
            if panel:
                kw["universe"] = sorted(set(data["instrument"]))
                kw["deadline"] = f"{step * 4 // 5}us"
            with self.subTest(name=name, engine=engine):
                a = quiet(lambda: Runner(s, bars=CsvBars(data), run_dir=self.dir(), **kw).until_end())
                d = self.dir()
                feed = self.feed(data, data["arrived"].tolist(), kind)
                if kind == "jsonl":
                    first_line(feed)
                rng = np.random.default_rng(k)
                with feed.clock():
                    for _ in range(kills):
                        with killed_at(int(rng.integers(20, 200)), float(rng.choice([0.0, 0.5, 1.0]))), \
                                contextlib.suppress(Killed):
                            quiet(self.follow, s, feed, d, **kw)
                    b = quiet(self.follow, s, feed, d, **kw)
                self.compare(a, b, panel, kills)
                quiet(replay, d, s, engine=ENGINES[ENGINES.index(engine) - 1])

    def compare(self, a, b, panel, kills):
        x, y = record(a.run_dir), record(b.run_dir)
        if panel and b.assembler.open is not None:  # the last one, which the replay closed at the file's end
            self.assertEqual(len(a.equity), len(b.equity) + 1)
            for day in y["bars"]:
                for f in ("bars", "outputs"):
                    self.assertTrue(x[f][day].startswith(y[f][day]))
            return
        for f in ("bars", "outputs", "steps", "trades.csv", "fills.csv"):
            self.assertEqual(x[f], y[f], f)
        if panel and not kills:
            when = [[r["kind"], r["t"], r["reason"], r["instrument"], r["missing"]] for r in cells(
                os.path.join(a.run_dir, "closes.csv"))]
            self.assertEqual(when, [[r["kind"], r["t"], r["reason"], r["instrument"], r["missing"]] for r in cells(
                os.path.join(b.run_dir, "closes.csv"))])

    def test_strategies(self):
        self.check(random_cases()[:4])

    def test_panels(self):
        self.check(panel_cases()[::4])

    def test_broker_features(self):
        self.check(feature_cases()[::3])

    def test_json_lines(self):
        self.check(random_cases()[4:6] + panel_cases()[1::6], kind="jsonl")

    def test_bars_that_come_late(self):
        self.check(panel_cases()[2::5], late=0.08)

    def test_killed_on_the_way(self):
        self.check(random_cases()[6:8] + panel_cases()[3::6], kills=3)


    def test_scaling_killed_on_the_way(self):
        """Adds, parts and target legs (design 0036, phase 5) through a run that is killed and continued, on both
        engines, and through its replay."""
        import scaling_golden_program as g
        import test_scaling
        cases = [("scaling", g.strategy(), utc(g.frame()))] * 2
        for sp, s, df, _ in [c for c in test_scaling.corpus() if "t" not in c[2]][:8]:
            cases.append((f"scaling{sp['seed']}", s, df))
        s = g.panel_strategy()
        cases.append(("scaling panel", s, utc(with_delist(s, g.panel_frame()))))
        self.check(cases, kills=3)


class Clock(Live):
    def data(self, n=6):
        return two(bars(n))

    def closes(self, run):
        return [(r["t"], r["reason"], int(r["at"])) for r in cells(os.path.join(run.run_dir, "closes.csv"))
                if r["kind"] == "close"]

    def test_a_deadline_with_nothing_more_written(self):
        data = self.data(2)
        t0 = int(data["t"][0])
        when = [t0 + QUARTER + SECOND, t0 + QUARTER + 2 * SECOND, t0 + 2 * QUARTER + SECOND]  # and never B's second
        feed = self.feed(data.iloc[:3], when)
        with feed.clock():
            run = self.follow(pair, feed, self.dir(), bar="15min", deadline="5s", universe=["A", "B"])
        self.assertEqual(self.closes(run), [(str(t0), "complete", t0 + QUARTER + 2 * SECOND),
                                            (str(t0 + QUARTER), "deadline", t0 + 2 * QUARTER + 6 * SECOND)])

    def test_early_bars(self):
        df = flat(bars(5))
        t0 = int(df["t"][0])
        when = [t + QUARTER for t in df["t"]]
        when[2] -= 300_000
        feed = self.feed(df, when)
        seen = []
        real = Runner._update

        def update(run, t, rows):
            seen.append((t, feed.now))
            return real(run, t, rows)
        with feed.clock(), mock.patch.object(Runner, "_update", update):
            run = self.follow(cross, feed, self.dir(), bar="15min")
        self.assertEqual(len(run.equity), 5)
        self.assertTrue(all(now >= t + QUARTER for t, now in seen), seen)
        self.assertEqual(self.events(run), ["start", "stop"])
        when[2] = t0 + 2 * QUARTER + SECOND  # a bar that is still being made
        feed = self.feed(df, when)
        d = self.dir()
        with feed.clock(), self.assertRaisesRegex(DataError, "before its end"):
            self.follow(cross, feed, d, bar="15min")
        self.assertEqual([e["event"] for e in cells(os.path.join(d, "events.csv"))], ["start", "early", "stop"])

    def test_an_unfinished_step_waits_for_the_next_start(self):
        data = self.data(6)
        whole = self.dir()
        quiet(lambda: Runner(pair, bars=CsvBars(data), run_dir=whole, bar="15min").until_end())
        d = self.dir()
        when = data["arrived"].tolist()
        feed = self.feed(data, when)
        with feed.clock():
            for now in (when[0], when[4], when[7], when[-1]):  # A's bar of a step is there, B's isn't
                feed.now = now
                feed.write()
                run = Runner(pair, bars=FollowBars(feed.path), run_dir=d, bar="15min", universe=["A", "B"]).until_end()
        self.assertEqual(len(run.equity), 6)
        self.assertEqual(record(d)["outputs"], record(whole)["outputs"])
        self.assertEqual([r for r in cells(os.path.join(d, "closes.csv")) if r["kind"] == "late"], [])
        self.assertEqual(replay(d, pair).steps, 6)

    def test_a_run_that_stalled_does_not_make_a_bar_late(self):
        """B's bar was there a second after A's; the run was suspended until long after the deadline."""
        data = self.data(2)
        t0 = int(data["t"][0])
        end = t0 + QUARTER
        feed = self.feed(data, [end + SECOND, end + 2 * SECOND, end + QUARTER + SECOND, end + QUARTER + 2 * SECOND])
        with feed.clock():
            run = Runner(pair, bars=FollowBars(feed.path), run_dir=self.dir(), bar="15min", deadline="5s",
                         universe=["A", "B"])
            real, stalled = Runner._take, []

            def take(self, b, now):
                real(self, b, now)
                if not stalled:
                    stalled.append(feed.now)
                    feed.now += 60 * SECOND
                    feed.write()
            with mock.patch.object(Runner, "_take", take):
                run.step()
            feed.on_end = run.stop
            run.forever()
        self.assertEqual([r["reason"] for r in cells(os.path.join(run.run_dir, "closes.csv"))], ["complete"] * 2)

    def test_a_computer_that_slept_does_not_make_a_bar_late(self):
        data = self.data(1)
        end = int(data["t"][0]) + QUARTER
        feed = self.feed(data, [end + SECOND, end + 2 * SECOND])
        real, slept = feed.pause, []

        def pause(seconds):
            if not slept and feed.now >= end + SECOND:
                slept.append(1)
                feed.now += 300 * SECOND  # the lid was closed; B's bar was written a second later
                feed.write()
            else:
                real(seconds)
        with feed.clock(), mock.patch.object(follow_module, "_pause", pause):
            run = Runner(pair, bars=FollowBars(feed.path), run_dir=self.dir(), bar="15min", deadline="5s",
                         universe=["A", "B"])
            feed.on_end = run.stop
            run.forever()
        self.assertEqual((slept, [r["reason"] for r in cells(os.path.join(run.run_dir, "closes.csv"))]),
                         ([1], ["complete"]))

    def test_the_clock_never_goes_back(self):
        df = flat(bars(4))
        feed = self.feed(df, [t + QUARTER for t in df["t"]], now=int(df["t"].iloc[-1]) + 2 * QUARTER)
        with feed.clock():
            run = Runner(cross, bars=FollowBars(feed.path), run_dir=self.dir(), bar="15min")
            run.step()
            was, feed.now = run.now, feed.now - 3 * SECOND
            run.step()
            self.assertGreaterEqual(run.now, was)
            run.until_end()
        self.assertEqual(len(run.equity), 4)


class Lines(Live):
    def polled(self, source, bar_us=QUARTER, single=True):
        source.subscribe(cross.inputs, None, bar_us, "x")
        return [(b.instrument, b.t_us, b.values, b.ends_us) for b in source.poll()]

    def write(self, path, text, mode="w"):
        with open(path, mode, encoding="utf-8", newline="") as f:
            f.write(text)

    def test_half_a_line_is_not_read(self):
        header, rows = lines(flat(bars(5)))
        path = self.path()
        self.write(path, header + rows[0] + rows[1][:20])
        source = FollowBars(path)
        self.assertEqual(len(self.polled(source)), 1)
        self.assertEqual(source.poll(), [])
        self.write(path, rows[1][20:-1], "a")
        self.assertEqual(source.poll(), [])  # even when only its end is missing
        self.write(path, "\n" + rows[2], "a")
        self.assertEqual([b.t_us for b in source.poll()], [int(t) for t in flat(bars(5))["t"][1:3]])

    def test_every_form_gives_the_same_bars(self):
        df = two(bars(8)).drop(columns="arrived")
        header, rows = lines(df)
        _, objects = lines(df, "jsonl")
        one, crlf, jsonl, folder = self.path(), self.path(), self.path("feed.jsonl"), self.path("feed")
        self.write(one, header + "".join(rows))
        self.write(crlf, "\ufeff" + (header + "".join(rows)).replace("\n", "\r\n"))
        self.write(jsonl, "".join(objects) + "\n")
        os.makedirs(folder)
        self.write(os.path.join(folder, "2024-01-01.csv"), header + "".join(rows[:5]))
        self.write(os.path.join(folder, "2024-01-02.jsonl"), "".join(objects[5:9]))
        self.write(os.path.join(folder, "notes.txt"), "not bars")
        source = CsvBars(df)
        source.subscribe(cross.inputs, None, QUARTER, None)
        want = []
        while got := source.poll():
            want += [(b.instrument, b.t_us, b.values, b.ends_us) for b in got]
        self.assertEqual(len(want), 15)
        for path in (one, crlf, jsonl):
            self.assertEqual(self.polled(FollowBars(path)), want)
        follow = FollowBars(folder)
        self.assertEqual(self.polled(follow), want[:9])
        self.write(os.path.join(folder, "2024-01-03.csv"), header + "".join(rows[9:]))  # a new file, while it runs
        self.assertEqual([(b.instrument, b.t_us, b.values, b.ends_us) for b in follow.poll()], want[9:])
        text = (header + "".join(rows)).encode()
        for fmt, data in ((None, text), ("csv", text), ("jsonl", "".join(objects).encode())):
            source = FollowBars("-", format=fmt, _stream=io.BytesIO(data))
            got = self.polled(source)
            while not source.ended:
                got += [(b.instrument, b.t_us, b.values, b.ends_us) for b in source.poll(1.0)]
            self.assertEqual(got, want)

    def test_numbers_and_times_as_a_file_has_them(self):
        path = self.path("feed.jsonl")
        self.write(path, '{"t": "2024-01-02 09:30", "open": 1, "high": 0.1, "low": null, '
                         '"close": 0.30000000000000004}\n')
        source = FollowBars(path, tz="America/New_York")
        (_, t, v, end), = self.polled(source)
        self.assertEqual((t, end), (1_704_205_800_000_000, 1_704_205_800_000_000 + QUARTER))
        want = (1.0, 0.1, float("nan"), 0.30000000000000004)
        self.assertEqual([bits(x) for x in v.values()], [bits(x) for x in want])

    def test_every_digit_and_no_warning(self):
        """Each way of reading a file, whatever pandas calls exact."""
        x = np.random.default_rng(5).random((3000, 4)) * 10.0 ** np.arange(-4, 4).repeat(375)[:, None]
        df = pd.DataFrame(x, columns=["open", "high", "low", "close"], index=bars(3000).index)
        path = self.path()
        self.write(path, "".join([lines(flat(df))[0], *lines(flat(df))[1]]))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            read, fed = CsvBars(path), self.polled(FollowBars(path))
            columns = read.columns([(c, False) for c in df])
        for c in df:
            self.assertEqual([bits(v) for v in columns[c]], [bits(v) for v in df[c]])
            self.assertEqual([bits(b[2][c]) for b in fed], [bits(v) for v in df[c]])

    def test_a_json_bar_without_a_price(self):
        """Refused whether it is read alone or with others; null is a missing price, and a delisting may be left out."""
        whole = '{"t": %d, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "_delist": 0}\n'
        for text, together in ((whole.replace(', "close": 1.0', ""), True), (whole.replace(', "close": 1.0', ""), False)):
            path = self.path("feed.jsonl")
            self.write(path, whole % 1_704_067_200_000_000)
            source = FollowBars(path)
            if not together:
                self.polled(source)
            self.write(path, text % (1_704_067_200_000_000 + QUARTER), "a")
            with self.assertRaisesRegex(DataError, "a bar without `close`"):
                self.polled(FollowBars(path)) if together else source.poll()
        path = self.path("feed.jsonl")
        self.write(path, whole % 1_704_067_200_000_000 + whole.replace(', "_delist": 0', "").replace(
            '"close": 1.0', '"close": null') % (1_704_067_200_000_000 + QUARTER))
        source = FollowBars(path)
        source.subscribe(pair.inputs, None, QUARTER, "x")
        a, b = source.poll()
        self.assertEqual(b.values["_delist"], 0.0)
        self.assertTrue(np.isnan(b.values["close"]))

    def test_daily_bars_of_no_certain_zone(self):
        path = self.path()
        self.write(path, "t,open,high,low,close\n2026-11-01T00:00:00-04:00,1,1,1,1\n")  # a day of 25 hours
        with self.assertRaisesRegex(DataError, "pass `tz=`"):
            self.polled(FollowBars(path), 96 * QUARTER)
        (_, t, _, end), = self.polled(FollowBars(path, tz="America/New_York"), 96 * QUARTER)
        self.assertEqual(end - t, 100 * QUARTER)

    def test_one_object_for_two_runs(self):
        """The second reads the feed from its beginning: the step that was open is taken whole."""
        data = two(bars(3))
        header, rows = lines(data)
        path, d = self.path(), self.dir()
        self.write(path, header + "".join(rows[:3]))
        source = FollowBars(path)
        kw = dict(run_dir=d, bar="15min", universe=["A", "B"])
        self.assertEqual(len(Runner(pair, bars=source, **kw).until_end().equity), 1)
        self.write(path, "".join(rows[3:]), "a")
        self.assertEqual(len(Runner(pair, bars=source, **kw).until_end().equity), 3)
        self.assertEqual(len(day_files(d, "bars", "# weir-bars 1")), 6)
        source = FollowBars("-", _stream=io.BytesIO((header + "".join(rows)).encode()))
        self.polled(source)
        with self.assertRaisesRegex(ValueError, "a second time"):
            self.polled(source)

    def test_what_is_wrong_with_a_feed(self):
        header, rows = lines(flat(bars(3)))
        with self.assertRaisesRegex(DataError, "no .* to follow"):
            FollowBars(self.path())
        path = self.path()
        self.write(path, header[:-1])
        with self.assertRaisesRegex(DataError, "nothing in it yet"):
            FollowBars(path)
        self.write(path, header + rows[0])
        with self.assertRaisesRegex(Refused, "needs `bar=`"):
            Runner(cross, bars=FollowBars(path), run_dir=self.dir())
        with self.assertRaisesRegex(ValueError, "format"):
            FollowBars(path, format="xml")
        for text, why in ((rows[1][:-20] + "\n", "cells"), (rows[1][:-1] + ",7\n", "6 cells"),
                          (rows[1].replace("1", "x", 1), "time")):
            source = FollowBars(path)
            self.polled(source)
            self.write(path, text, "a")
            with self.assertRaisesRegex(DataError, why):
                source.poll()
            self.write(path, header + rows[0])
        source = FollowBars(path)
        self.polled(source)
        os.remove(path)
        clock = [100.0]
        with mock.patch.object(follow_module.time, "monotonic", lambda: clock[0]):
            self.assertEqual(source.poll(), [])  # it may be back in a moment
            clock[0] += 6.0
            with self.assertRaisesRegex(DataError, "taken away"):
                source.poll()
        path = self.path("feed.jsonl")
        self.write(path, "\n \n")
        with self.assertRaisesRegex(DataError, "nothing in it yet"):
            FollowBars(path)
        self.write(path, "\n" + lines(flat(bars(2)), "jsonl")[1][0], "a")
        self.assertEqual(len(self.polled(FollowBars(path))), 1)
        path = self.path("feed.jsonl")
        for text, why in (("[1]\n", "each line is one bar"), ("{oops\n", "isn't JSON")):
            self.write(path, text)
            with self.assertRaisesRegex(DataError, why):
                FollowBars(path)
        self.write(path, header.replace("open", "opem") + rows[0])
        path = self.path()
        self.write(path, header.replace("open", "opem") + rows[0])
        with self.assertRaisesRegex(DataError, "no column `open`"):
            Runner(cross, bars=FollowBars(path), run_dir=self.dir(), bar="15min")
        path = self.path()
        self.write(path, "".join(lines(two(bars(2)))[0]))
        with self.assertRaisesRegex(Refused, "can't say which instruments"):
            Runner(pair, bars=FollowBars(path), run_dir=self.dir(), bar="15min")


class Replaced(Live):
    def write(self, path, text, how):
        """In place, or as another file put where the first was."""
        with open(path if how == "in place" else path + ".new", "w", encoding="utf-8", newline="") as f:
            f.write(text)
        if how != "in place":
            os.replace(path + ".new", path)

    def test_the_next_days_file_under_the_same_name(self):
        """Longer than the first, with lines of one width: by its length alone it would pass for the first, grown."""
        df = flat(bars(193))
        for c in ("open", "high", "low", "close"):
            df[c] = 10.0 + np.arange(len(df)) % 7 * 0.25
        header, rows = lines(df)
        rows = [r.replace(".0,", ".00,").replace(".5,", ".50,").replace(".0\n", ".00\n").replace(".5\n", ".50\n")
                for r in rows]
        self.assertEqual(len({len(r) for r in rows}), 1)
        end = int(df["t"].iloc[-1]) + 2 * QUARTER
        for how in ("in place", "another"):
            for again in (0, 5):  # with some of the first day's bars in it too
                feed = Feed(self.path(), header, [], [], now=end)
                self.write(feed.path, header + "".join(rows[:96]), "in place")
                with feed.clock():
                    run = Runner(cross, bars=FollowBars(feed.path), run_dir=self.dir(), bar="15min")
                    for _ in range(96):
                        run.step()
                    self.write(feed.path, header + "".join(rows[96 - again:]), how)
                    run.until_end()
                self.assertEqual(len(run.equity), 193, (how, again))
                self.assertEqual(self.events(run), ["start", "replaced", "stop"])
                self.assertEqual(replay(run.run_dir, cross).steps, 193)

    def test_a_file_written_anew_with_more(self):
        """The same feed: nothing is given twice, and nothing is noted."""
        header, rows = lines(flat(bars(40)))
        for how in ("in place", "another"):
            path = self.path()
            self.write(path, header + "".join(rows[:10]), "in place")
            run = Runner(cross, bars=FollowBars(path), run_dir=self.dir(), bar="15min")
            for n in (10, 11, 25, 40):
                self.write(path, header + "".join(rows[:n]), how)
                while len(run.equity) < n:
                    run.step()
            run.until_end()
            self.assertEqual((len(run.equity), self.events(run)), (40, ["start", "stop"]))

    def test_a_panel_with_a_step_open(self):
        """Its first bar is in the old file and again in the new one."""
        data = two(bars(8))
        header, rows = lines(data)
        path = self.path()
        self.write(path, header + "".join(rows[:3]), "in place")
        run = Runner(pair, bars=FollowBars(path), run_dir=self.dir(), bar="15min", universe=["A", "B"])
        run.step()
        self.assertIsNone(run._step(wait=False))
        self.write(path, header + "".join(rows[2:]), "another")
        run.until_end()
        self.assertEqual(len(run.equity), 8)
        self.assertEqual(len(day_files(run.run_dir, "bars", "# weir-bars 1")), 15)
        self.assertEqual(self.events(run), ["start", "replaced", "stop"])

    def test_an_old_day_tidied_away(self):
        folder = self.path("feed")
        os.makedirs(folder)
        header, rows = lines(flat(bars(20)))
        first = os.path.join(folder, "1.csv")
        self.write(first, header + "".join(rows[:10]), "in place")
        run = Runner(cross, bars=FollowBars(folder), run_dir=self.dir(), bar="15min")
        for _ in range(10):
            run.step()
        self.write(os.path.join(folder, "2.csv"), header + "".join(rows[10:]), "in place")
        os.remove(first)
        self.assertEqual(len(run.until_end().equity), 20)

    def details(self, run) -> list:
        return [e["detail"] for e in run.events if e["event"] == "replaced"]

    def test_a_byte_order_mark(self):
        """Windows programs begin a file with one: it is no part of the first line, in a feed's first file and in the
        one that replaces it. Anywhere else it is a mistake."""
        df = flat(bars(40))
        for kind in ("csv", "jsonl"):
            header, rows = lines(df, kind)
            for how in ("in place", "another"):
                with self.subTest(kind=kind, how=how):
                    path = self.path(f"feed.{kind}")
                    self.write(path, "\ufeff" + header + "".join(rows[:20]), "in place")
                    run = Runner(cross, bars=FollowBars(path), run_dir=self.dir(), bar="15min")
                    for _ in range(20):
                        run.step()
                    self.write(path, "\ufeff" + header + "".join(rows[15:]), how)
                    run.until_end()
                    self.assertEqual((len(run.equity), self.events(run)), (40, ["start", "replaced", "stop"]))
                    np.testing.assert_array_equal(run.equity, cross.backtest(bars(40)).equity)
        with self.subTest("standard input"):
            text = "\ufeff" + "".join(lines(df, "jsonl")[1])
            run = Runner(cross, bars=FollowBars("-", format="jsonl", _stream=io.BytesIO(text.encode())), run_dir=self.dir(),
                         bar="15min").until_end()
            self.assertEqual(len(run.equity), 40)
        rows = lines(df, "jsonl")[1]
        path = self.path("feed.jsonl")
        self.write(path, "".join(rows[:20]) + "\ufeff" + "".join(rows[20:]), "in place")
        with self.assertRaisesRegex(DataError, "isn't JSON"):
            Runner(cross, bars=FollowBars(path), run_dir=self.dir(), bar="15min").until_end()

    def test_what_the_first_file_got_while_the_run_was_busy(self):
        """It is read to its end where the system lets a file be replaced while it is open; where it can't be, the
        record says what may be missing."""
        header, rows = lines(flat(bars(60)))
        for start, seen in ((10, 10), (0, 0)):  # also when only its header was read
            for how in ("in place", "another"):
                path = self.path()
                self.write(path, header + "".join(rows[:start]), "in place")
                run = Runner(cross, bars=FollowBars(path), run_dir=self.dir(), bar="15min")
                for _ in range(seen):
                    run.step()
                with open(path, "a", encoding="utf-8", newline="") as f:
                    f.write("".join(rows[start:33]))
                self.write(path, header + "".join(rows[33:]), how)
                run.until_end()
                kept = how == "another" and follow_module.CAN_HOLD
                self.assertEqual(len(run.equity), 60 if kept else 27 + seen, (start, how))
                if seen or kept:
                    detail, = self.details(run)
                    self.assertEqual("may not have been read" in detail, not kept)
                self.assertEqual(replay(run.run_dir, cross).steps, len(run.equity))

    def test_without_the_first_file_open(self):
        """As on Windows."""
        header, rows = lines(flat(bars(40)))
        path = self.path()
        self.write(path, header + "".join(rows[:10]), "in place")
        with mock.patch.object(follow_module, "CAN_HOLD", False):
            run = Runner(cross, bars=FollowBars(path), run_dir=self.dir(), bar="15min")
            for _ in range(10):
                run.step()
            with open(path, "a", encoding="utf-8", newline="") as f:
                f.write("".join(rows[10:20]))
            self.write(path, header + "".join(rows[20:]), "another")
            run.until_end()
        self.assertEqual(len(run.equity), 30)
        self.assertRegex(self.details(run)[0], r"Lines added to the first one after \S+Z may not have been read$")

    def test_the_time_from_which_lines_may_be_missing(self):
        """Never too late: they were added as the run started, and it looked again only after the file was emptied."""
        header, rows = lines(flat(bars(40)))
        path, clock = self.path(), [1_700_000_000 * SECOND]
        with mock.patch.object(follow_module, "_now", lambda: clock[0]):
            self.write(path, header + "".join(rows[:10]), "in place")
            source, read = FollowBars(path), clock[0]
            clock[0] += SECOND
            with open(path, "a", encoding="utf-8", newline="") as f:
                f.write("".join(rows[10:20]))
            run = Runner(cross, bars=source, run_dir=self.dir(), bar="15min")
            for _ in range(10):
                clock[0] += SECOND
                run.step()
            self.write(path, header + "".join(rows[20:]), "in place")
            clock[0] += SECOND
            run.until_end()
        self.assertEqual(len(run.equity), 30)
        self.assertIn(f"after {iso(read)} may not have been read", self.details(run)[0])

    def test_a_day_file_that_is_away_for_a_moment(self):
        """The same one when it comes back: nothing is given twice, or noted."""
        folder = self.path("feed")
        os.makedirs(folder)
        header, rows = lines(flat(bars(30)))
        first, second = os.path.join(folder, "1.csv"), os.path.join(folder, "2.csv")
        self.write(first, header + "".join(rows[:10]), "in place")
        self.write(second, header + "".join(rows[10:20]), "in place")
        run = Runner(cross, bars=FollowBars(folder), run_dir=self.dir(), bar="15min")
        for _ in range(20):
            run.step()
        for name in (first, second):
            os.replace(name, name + ".away")
        self.assertIsNone(run._step(wait=False))
        self.write(first, header + "".join(rows[:10]), "in place")
        self.write(second, header + "".join(rows[10:]), "in place")
        run.until_end()
        self.assertEqual((len(run.equity), self.events(run)), (30, ["start", "stop"]))

    def test_many_day_files(self):
        """Only the last ones are kept open: a year of them would be more than a process may have."""
        folder = self.path("feed")
        os.makedirs(folder)
        header, rows = lines(flat(bars(30)))
        for i, row in enumerate(rows):
            self.write(os.path.join(folder, f"{i:03}.csv"), header + row, "in place")
        source = FollowBars(folder)
        run = Runner(cross, bars=source, run_dir=self.dir(), bar="15min").until_end()
        self.assertEqual(len(run.equity), 30)
        self.assertEqual(sum(f.held is not None for f in source.files.values()),
                         follow_module.HELD if follow_module.CAN_HOLD else 0)


    def told(self, run) -> list:
        """What a stop said of bars no later start can read: the first one's time and how many, as recorded and said."""
        got = [(int(e["t"]), int(e["detail"].partition(" ")[0])) for e in run.events if e["event"] == "unused" and e["t"]]
        self.assertEqual([x.partition(" ")[0] for x in run.left_out if "replaced or removed before the run came to t" in x or "came to it," in x], [str(n) for _, n in got])
        return got

    def unsure(self, run) -> list:
        """For each replacement noted: whether lines of the first file may be missing. Where the system lets a file that
        is open be replaced, the run reads the first one to its end; elsewhere it can't know what came after its last
        look."""
        return ["may not have been read" in x for x in self.details(run)]

    def test_a_stop_before_the_run_came_to_the_end_of_a_replaced_file(self):
        """The bars it can't come back to are counted, whatever it had read of the first file; and once they are back
        in the feed, the run takes them."""
        df = flat(bars(40))
        header, rows = lines(df)
        t = [int(x) for x in df["t"]]
        for how in ("in place", "another"):
            for look in (False, True):          # whether it looked at the feed again before the stop
                for again in (0, 5):            # bars of the first file that the second has too
                    with self.subTest(how=how, look=look, again=again):
                        path, d = self.path(), self.dir()
                        self.write(path, header + "".join(rows[:20]), "in place")
                        run = Runner(cross, bars=FollowBars(path), run_dir=d, bar="15min")
                        for _ in range(20 if look else 8):
                            run.step()
                        with open(path, "a", encoding="utf-8", newline="") as f:
                            f.write("".join(rows[20:30]))
                        if look:
                            run.step()
                        self.write(path, header + "".join(rows[30 - again:]), how)
                        run.close()
                        # in place, what was added since the last look is gone, and only the time can be told
                        kept = look or (how == "another" and follow_module.CAN_HOLD)
                        used = 21 if look else 8
                        want = (30 if kept else 20) - used - (again if kept else 0)
                        self.assertEqual(self.told(run), [(t[used], want)])
                        self.assertEqual(any("may not have been read" in x for x in self.details(run)),
                                         how == "in place" or not follow_module.CAN_HOLD)
                        self.assertEqual(run.events[-1]["event"], "stop")
                        self.write(path, header + "".join(rows), "another")
                        self.assertEqual(len(Runner(cross, bars=FollowBars(path), run_dir=d, bar="15min").until_end().equity),
                                         40)
                        self.assertEqual(replay(d, cross).steps, 40)

    def test_a_stop_after_the_replacement_was_noticed(self):
        """Bars of both files are waiting: the first file's are counted, the second's are not lost."""
        df = flat(bars(40))
        header, rows = lines(df)
        path = self.path()
        self.write(path, header + "".join(rows[:10]), "in place")
        run = Runner(cross, bars=FollowBars(path), run_dir=self.dir(), bar="15min")
        for _ in range(10):
            run.step()
        with open(path, "a", encoding="utf-8", newline="") as f:
            f.write("".join(rows[10:25]))
        self.write(path, header + "".join(rows[25:]), "another")
        run.step()
        run.close()
        kept = follow_module.CAN_HOLD
        self.assertEqual((self.told(run), self.unsure(run)), ([(int(df["t"][11]), 14)] if kept else [], [not kept]))
        self.assertEqual(run.equity.index[-1], pd.Timestamp(int(df["t"][10 if kept else 25]), unit="us", tz="UTC"))

    def test_a_bad_line_in_the_second_file(self):
        """The run stops itself on it, in the look that also read the first file's last bars."""
        df = flat(bars(40))
        header, rows = lines(df)
        bad = {"a cell too many": "1,2,3,4,5,6,7,8,9\n", "not a number": rows[33].replace(rows[33].split(",")[2], "x"),
               "another header": None, "not UTF-8": "\udcff\udcfe\n"}
        for what, line in bad.items():
            for look in (False, True):  # also when it stops before it has looked at all
                for again in (0, 3):    # bars the second file has too, before its bad line
                    with self.subTest(what=what, look=look, again=again):
                        path, d = self.path(), self.dir()
                        self.write(path, header + "".join(rows[:10]), "in place")
                        run = Runner(cross, bars=FollowBars(path), run_dir=d, bar="15min")
                        for _ in range(10 * look):
                            run.step()
                        with open(path, "a", encoding="utf-8", newline="") as f:
                            f.write("".join(rows[10:30]))
                        text = header + "".join(rows[30 - again:33]) + (line or "") + "".join(rows[34:])
                        if line is None:
                            text = text.replace("open", "opem")
                        with open(path + ".new", "wb") as f:
                            f.write(text.encode("utf-8", "surrogateescape"))
                        os.replace(path + ".new", path)
                        if look:
                            with self.assertRaises(DataError):
                                run.until_end()
                        else:
                            run.close()
                        shared = again if line is not None else 0  # nothing of a file with other columns is a bar
                        kept = follow_module.CAN_HOLD
                        n = 30 - 10 * look - shared if kept else 10 * (not look)  # else only what it had read before
                        self.assertEqual(self.told(run), [(int(df["t"][10 * look]), n)] if n else [])
                        self.assertEqual(self.unsure(run), [not kept] if look or not kept else [])
                        self.write(path, header + "".join(rows), "another")
                        again_run = Runner(cross, bars=FollowBars(path), run_dir=d, bar="15min").until_end()
                        self.assertEqual(len(again_run.equity), 40)

    def many(self, n, bad, where, again=None, kind="csv", look=False):
        """A run on ``n`` bars more than the 10 it used, a file in their place, and a stop: one of the two files
        (``where``) has the bad lines ``bad``, ``{after which bar: line}``. ``look``: the run has read the bars of the
        first file, and used one of them."""
        df = flat(pd.DataFrame({c: 10.0 + np.arange(n + 20) % 7 * 0.25 for c in ("open", "high", "low", "close")},
                               index=pd.date_range("2024-01-01", periods=n + 20, freq="15min", tz="UTC")))
        header, rows = lines(df, kind)
        path = self.path(f"feed.{kind}")
        self.write(path, header + "".join(rows[:10]), "in place")
        run = Runner(cross, bars=FollowBars(path), run_dir=self.dir(), bar="15min")
        for _ in range(10):
            run.step()
        old, new = rows[10:n + 10], rows[10:] if again else rows[n + 10:]
        old, new = ([x for i, r in enumerate(part) for x in ([bad[i]] if where == name and i in bad else []) + [r]]
                    for name, part in (("old", old), ("new", new)))
        with open(path, "a", encoding="utf-8", newline="") as f:
            f.write("".join(old))
        if look:
            run.step()
        self.write(path, header + "".join(new), "another")
        start = time.perf_counter()
        run.close()
        self.assertEqual(self.unsure(run), [] if follow_module.CAN_HOLD else [True])
        return run, int(df["t"][10 + look]), time.perf_counter() - start

    def test_many_bad_lines(self):
        kinds = {"csv": ("1,2\n", "1704067200000000,a,b,c,d\n", "x,1.0,1.0,1.0,1.0\n", "a,b,c,d,e\n"),
                 "jsonl": ("{\n", "[1]\n", '{"t": 1704067200000000}\n', '{"t": "x", "open": 1, "high": 1, "low": 1, "close": 1}\n')}
        for kind, texts in kinds.items():
            for n_bad in (20, 300):
                bad = {i * (1900 // n_bad): texts[i % len(texts)] for i in range(n_bad)}
                with self.subTest(kind=kind, bad=n_bad):
                    kept = follow_module.CAN_HOLD
                    run, first, _ = self.many(1900, bad, "old", kind=kind)
                    self.assertEqual(self.told(run), [(first, 1900)] if kept else [])
                    for look in (False, True):
                        run, first, _ = self.many(1900, bad, "new", kind=kind, look=look)
                        self.assertEqual(self.told(run), [(first, 1900 - look)] if kept or look else [])
                        run, _, _ = self.many(1900, bad, "new", again=True, kind=kind, look=look)
                        self.assertEqual((self.told(run), run.left_out), ([], []))

    def test_a_file_of_nothing_but_bad_lines(self):
        """A stop stays quick; and where it can't be known which bars the feed has, none is said to be lost."""
        for line, known in (("1,2\n", True), ("1704067200000000,a,b,c,d\n", True), ("x,1.0,1.0,1.0,1.0\n", False)):
            with self.subTest(line=line):
                run, first, took = self.many(50, {0: line * 200_000}, "new", again=False, look=True)
                self.assertLess(took, 60)
                self.assertEqual(self.told(run), [(first, 49)] if known else [])
                self.assertEqual([x for x in run.left_out if "too many lines" in x] != [], not known)

    def test_a_line_of_the_first_file_that_isnt_text(self):
        """The other bars of the first file are still counted."""
        df = flat(bars(40))
        header, rows = lines(df)
        path = self.path()
        self.write(path, header + "".join(rows[:10]), "in place")
        run = Runner(cross, bars=FollowBars(path), run_dir=self.dir(), bar="15min")
        for _ in range(10):
            run.step()
        with open(path, "ab") as f:
            f.write("".join(rows[10:20]).encode() + b"\xff\xfe\n" + "".join(rows[20:30]).encode())
        self.write(path, header + "".join(rows[30:]), "another")
        if follow_module.CAN_HOLD:
            with self.assertRaisesRegex(DataError, "UTF-8"):
                run.until_end()
            self.assertEqual((self.told(run), len(run.equity)), ([(int(df["t"][10]), 20)], 10))
        else:  # it never comes to those lines, and says so
            run.until_end()
            self.assertEqual((self.told(run), self.unsure(run), len(run.equity)), ([], [True], 20))

    def test_emptied_and_then_replaced_between_two_looks(self):
        """What the first file had after it was emptied is read from its beginning, and what it had before may be
        missing, which the record says."""
        header, rows = lines(flat(bars(60)))
        for between in (5, 25):    # shorter than what the run had read, and longer
            for stop in (False, True):
                with self.subTest(between=between, stop=stop):
                    path = self.path()
                    self.write(path, header + "".join(rows[:15]), "in place")
                    run = Runner(cross, bars=FollowBars(path), run_dir=self.dir(), bar="15min")
                    for _ in range(15):
                        run.step()
                    self.write(path, header + "".join(rows[20:20 + between]), "in place")
                    self.write(path, header + "".join(rows[50:]), "another")
                    run.close() if stop else run.until_end()
                    kept = between if follow_module.CAN_HOLD else 0
                    self.assertEqual(len(run.equity), 15 if stop else 25 + kept)
                    self.assertIn("may not have been read", self.details(run)[0])
                    self.assertEqual([n for _, n in self.told(run)], [kept] if stop and kept else [])

    def test_a_stop_that_loses_nothing_says_nothing(self):
        """But where the first file can't be read to its end once another has its place, all the run knows is that it
        used what it had read: the record says that there may have been more."""
        header, rows = lines(flat(bars(40)))
        for how in ("none", "grown", "anew", "used", "used, in place"):
            with self.subTest(how=how):
                path = self.path()
                self.write(path, header + "".join(rows[:20]), "in place")
                run = Runner(cross, bars=FollowBars(path), run_dir=self.dir(), bar="15min")
                used = how.startswith("used")
                for _ in range(20 if used else 5):
                    run.step()
                if how == "grown":
                    with open(path, "a", encoding="utf-8", newline="") as f:
                        f.write("".join(rows[20:]))
                elif how != "none":
                    self.write(path, header + "".join(rows[20:] if used else rows), "in place" if "in place" in how else "another")
                run.close()
                gone = how == "used, in place" or (how == "used" and not follow_module.CAN_HOLD)
                self.assertEqual((self.told(run), self.events(run)), ([], ["start", *["replaced"] * gone, "stop"]))
                self.assertEqual((self.unsure(run), run.left_out), ([True] * gone, []))

    def test_an_old_day_tidied_away_before_it_was_used(self):
        folder = self.path("feed")
        os.makedirs(folder)
        df = flat(bars(20))
        header, rows = lines(df)
        first = os.path.join(folder, "1.csv")
        self.write(first, header + "".join(rows[:10]), "in place")
        self.write(os.path.join(folder, "2.csv"), header + "".join(rows[10:]), "in place")
        run = Runner(cross, bars=FollowBars(folder), run_dir=self.dir(), bar="15min")
        for _ in range(4):
            run.step()
        os.remove(first)
        run.close()
        self.assertEqual(self.told(run), [(int(df["t"][4]), 6)])

    def test_a_step_left_open_whose_bar_is_gone(self):
        data = two(bars(4))
        header, rows = lines(data)
        path = self.path()
        self.write(path, header + "".join(rows[:3]), "in place")
        run = Runner(pair, bars=FollowBars(path), run_dir=self.dir(), bar="15min", universe=["A", "B"])
        run.step()
        self.assertIsNone(run._step(wait=False))
        self.write(path, header + "".join(rows[4:]), "another")
        run.close()
        self.assertEqual(self.told(run), [(int(data["t"][2]), 1)])

    def test_the_command_says_it(self):
        df = flat(bars(40))
        header, rows = lines(df)
        path, d, file = self.path(), self.dir(), self.path("cross.py")
        with open(file, "w", encoding="utf-8") as f:
            f.write("from test_paper_run import cross\n")
        self.write(path, header + "".join(rows[:30]), "in place")
        real = Runner._step

        def step(run, wait):
            if len(run.equity) == 12:
                self.write(path, header + "".join(rows[30:]), "another")
                run.stop()
            return real(run, wait)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(Runner, "_step", step), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            from weir.__main__ import main
            code = main(["run", file + ":cross", "--bars", f"follow:{path}", "--bar", "15min", "--run", d])
        self.assertEqual(code, 0, err.getvalue())
        self.assertRegex(err.getvalue(), r"weir: 18 bars of the feed not used, the first of .* at ")


class Stopping(Live):
    def test_stop_from_another_thread_or_a_step(self):
        for data in (CsvBars(bars(50)), None):
            if data is None:
                path = self.path()
                with open(path, "w", encoding="utf-8", newline="") as f:
                    f.write("".join([lines(flat(bars(50)))[0], *lines(flat(bars(50)))[1]]))
                data = FollowBars(path)
            run = Runner(cross, bars=data, run_dir=self.dir(), bar="15min")
            real = run._update

            def update(t, rows, real=real, run=run):
                if len(run._equity) == 20:
                    run.stop()
                return real(t, rows)
            run._update = update
            run.forever()
            self.assertEqual(len(run.equity), 21)
            self.assertEqual(self.events(run), ["start", "stop"])
            self.assertEqual(replay(run.run_dir, cross).uncommitted, [])

    def test_the_end_of_standard_input(self):
        header, rows = lines(flat(bars(30)))
        run = Runner(cross, bars=FollowBars("-", _stream=io.BytesIO((header + "".join(rows)).encode())),
                     run_dir=self.dir(), bar="15min").forever()
        self.assertEqual(len(run.equity), 30)


    def test_an_early_bar_when_standard_input_ends(self):
        """Nothing would give it again, so the run waits for its end."""
        header, rows = lines(flat(bars(3)))
        end = int(flat(bars(3))["t"].iloc[-1]) + QUARTER
        feed = Feed(self.path(), header, [], [], now=end - SECOND)
        with feed.clock():
            for how in ("until_end", "forever"):
                feed.now = end - SECOND
                source = FollowBars("-", _stream=io.BytesIO((header + "".join(rows)).encode()))
                while not source.ended:
                    source._read(1.0)
                run = getattr(Runner(cross, bars=source, run_dir=self.dir(), bar="15min"), how)()
                self.assertEqual(len(run.equity), 3)
                self.assertGreaterEqual(feed.now, end)


class Interrupted(CommandLine):
    def test_a_second_one_ends_it_at_once(self):
        d = self.dir()
        n = [0]
        real = Runner._update

        def update(run, t, rows):
            n[0] += 1
            if n[0] == 30:
                raise KeyboardInterrupt
            return real(run, t, rows)
        with mock.patch.object(Runner, "_update", update):
            code, _, err = self.weir("run", self.file, "--bars", self.bars, "--bar", "15min", "--run", d)
        self.assertEqual((code, err), (130, "weir: stopped at once; the next start puts the record right\n"))
        code, out, err = self.weir("run", self.file, "--bars", self.bars, "--bar", "15min", "--run", d)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("30 steps so far", out)  # that bar was in the journal already
        self.assertEqual(self.weir("replay", d)[0], 0)

    def test_the_first_one_before_the_first_new_bar(self):
        """While the record is read again: nothing is lost, so it is a clean stop."""
        d = self.dir()
        args = ("run", self.file, "--bars", self.bars, "--bar", "15min", "--run", d)
        self.assertEqual(self.weir(*args)[0], 0)
        os.remove(os.path.join(d, "state.json"))
        real, n = Runner._update, [0]

        def update(run, t, rows):
            n[0] += 1
            if n[0] == 20:
                signal.raise_signal(signal.SIGINT)
            return real(run, t, rows)
        with mock.patch.object(Runner, "_update", update):
            code, _, err = self.weir(*args)
        self.assertEqual((code, err), (0, "stopped before the first new bar; the next start begins here again\n"))
        self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler)
        self.assertEqual(self.weir(*args)[0], 0)
        self.assertEqual(self.weir("replay", d)[0], 0)

    def test_killed_while_it_wrote_its_settings(self):
        d = self.dir()
        os.makedirs(d)
        for name, text in ((".gitignore", "*\n"), ("run.toml", "[program\nna")):
            with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                f.write(text)
        code, out, err = self.weir("run", self.file, "--bars", self.bars, "--bar", "15min", "--run", d)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("new run of cross", out)


for _name in [n for n in dir(CommandLine) if n.startswith("test_")]:
    setattr(Interrupted, _name, None)
del CommandLine


class Processes(Live):
    STRATEGY = """
from weir import Orders, Price, lag, strategy, units, where

@strategy(size=units(1))
def fast(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=where(close > lag(close, 1), 1.0, -1.0))
"""

    def test_a_real_feed_stopped_and_continued(self):
        """Bars of a second, on the real clock: the only test that waits."""
        file, path, d = os.path.join(self.tmp, "fast.py"), self.path(), self.dir()
        with open(file, "w", encoding="utf-8") as f:
            f.write(self.STRATEGY)
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("t,open,high,low,close\n")
        done = threading.Event()
        written = []

        def writer():
            t = time.time_ns() // 1_000_000_000 * SECOND
            k = 0
            while not done.is_set():
                if time.time_ns() // 1000 >= t + SECOND + 20_000:
                    c = 1.0 + (k * 7 % 5) / 4
                    with open(path, "a", encoding="utf-8", newline="") as f:
                        f.write(f"{t},{c},{c},{c},{c}\n")
                    written.append(t)
                    t, k = t + SECOND, k + 1
                time.sleep(0.01)
        thread = threading.Thread(target=writer)
        thread.start()
        env = {**os.environ, "PYTHONPATH": PYTHON}
        command = [sys.executable, "-m", "weir", "run", file, "--bars", f"follow:{path}", "--bar", "1s", "--run", d]

        def steps():
            return sum(rows_so_far(os.path.join(d, "outputs", n)) for n in os.listdir(os.path.join(d, "outputs"))
                       ) if os.path.isdir(os.path.join(d, "outputs")) else 0
        try:
            for how in ((signal.SIGTERM, signal.SIGINT) if os.name != "nt" else (None,)):
                n = steps()
                p = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                limit = time.monotonic() + 40
                while steps() < n + 3 and p.poll() is None and time.monotonic() < limit:
                    time.sleep(0.05)
                p.kill() if how is None else p.send_signal(how)
                out, err = p.communicate(timeout=60)
                if how is not None:
                    self.assertEqual((p.returncode, err), (0, "stopping after the step in hand\n"), out)
        finally:
            done.set()
            thread.join()
        r = subprocess.run([*command, "--until-end"], env=env, capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stderr), (0, ""), r.stdout)
        self.assertIn("continuing the run of fast", r.stdout)
        got = [int(x["t"]) for n in sorted(os.listdir(os.path.join(d, "bars"))) for x in cells(
            os.path.join(d, "bars", n), "# weir-bars 1")]
        self.assertEqual(got, written)
        r = subprocess.run([sys.executable, "-m", "weir", "replay", d], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


    @unittest.skipIf(os.name == "nt", "a signal that can be handled can't be sent to a process there")
    def test_standard_input_still_open_at_a_stop(self):
        file = os.path.join(self.tmp, "fast.py")
        with open(file, "w", encoding="utf-8") as f:
            f.write(self.STRATEGY)
        env = {**os.environ, "PYTHONPATH": PYTHON}
        header, rows = lines(flat(bars(5)))
        for how in (signal.SIGTERM, signal.SIGINT):
            d = self.dir()
            p = subprocess.Popen([sys.executable, "-m", "weir", "run", file, "--bars", "follow:-", "--bar", "15min", "--run",
                                  d], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            p.stdin.write((header + "".join(rows)).encode())
            p.stdin.flush()
            path, limit = os.path.join(d, "outputs", "2024-01-01.csv"), time.monotonic() + 40
            while rows_so_far(path) != 5 and time.monotonic() < limit:
                time.sleep(0.05)
            p.send_signal(how)
            code = p.wait(timeout=40)  # its input stays open
            err = p.stderr.read().decode()
            for f in (p.stdin, p.stdout, p.stderr):
                f.close()
            self.assertEqual((code, err), (0, "stopping after the step in hand\n"))


class RowsSoFar(unittest.TestCase):
    def test_a_file_that_is_still_being_written(self):
        """Cut after every byte: never an error, and a row counts once its line is whole."""
        text = "t,signal\n1,0.5\n2,\n3,1.0\n"
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "outputs.csv")
            self.assertEqual(rows_so_far(path), 0)
            for n in range(len(text) + 1):
                with open(path, "w", encoding="utf-8", newline="") as f:
                    f.write(text[:n])
                self.assertEqual(rows_so_far(path), sum(n >= end for end in (15, 18, 24)), text[:n])
            self.assertEqual(rows_so_far(path), len(cells(path)))


class PlantedBugs(Live):
    def test_an_open_step_closed_at_a_stop(self):
        """The half that comes later would be late."""
        data = two(bars(4))
        feed = self.feed(data, data["arrived"].tolist())

        def go():
            d = self.dir()
            with feed.clock():
                feed.now = 0
                for now in (data["arrived"][2], data["arrived"].iloc[-1]):
                    with open(feed.path, "w", encoding="utf-8", newline="") as f:
                        head, rows = lines(data)
                        f.write(head + "".join(r for r, a in zip(rows, data["arrived"]) if a <= now))
                    feed.now = int(now)
                    run = quiet(lambda: Runner(pair, bars=FollowBars(feed.path), run_dir=d, bar="15min",
                                               universe=["A", "B"]).until_end())
            return sum(r["kind"] == "late" for r in cells(os.path.join(run.run_dir, "closes.csv")))
        self.assertEqual(go(), 0)
        real = Runner._fetch
        with mock.patch.object(Runner, "_fetch", lambda self, wait: real(self, wait) or self._flush()):
            self.assertEqual(go(), 1)

    def test_a_line_read_before_its_end(self):
        def greedy(self, hold=True):
            with open(self.path, "rb") as f:
                f.seek(self.at)
                data = f.read()
            self.at += len(data)
            self.replaced = False
            return self._headed(data.decode())
        header, rows = lines(flat(bars(3)))
        path = self.path()
        with mock.patch.object(follow_module._Lines, "read", greedy):
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(header + rows[0] + rows[1][:-5])
            source = FollowBars(path)
            source.subscribe(cross.inputs, None, QUARTER, "x")
            got = source.poll()
        self.assertEqual(len(got), 2)
        self.assertNotEqual(got[1].values["close"], float(bars(3)["close"].iloc[1]))


if __name__ == "__main__":
    unittest.main()
