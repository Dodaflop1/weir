"""A paper run's warm-up (``warmup=``; design 0034, phase 2).

* **The run with its warm-up is the backtest of both**: every output of a warmed-up run equals the backtest of the
  earlier bars and the run's own, on both engines, for programs of every kind; the ledger, ``trades.csv`` and
  ``fills.csv`` are that backtest's from the warm-up's end on.
* **Kills**: at every write; one in the warm-up starts over, one after it goes on.
* **The bars**: those of the warm-up that the run's file has too are skipped; a feed goes on from it.
* **Refusals**, the command line, and planted bugs."""

import contextlib
import os
import signal
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from test_paper_run import CommandLine as _CommandLine  # noqa: E402
from test_paper_run import (ENGINES, bars, bits, cells, cross, day_files, feature_cases, panel_cases, quiet,  # noqa: E402
                            random_cases, unsynced, us)
from test_paper_run_follow import Feed, flat, lines  # noqa: E402
from test_paper_run_restarts import (Killed, QUARTER, Restarts, killed_at, open_bytes, pair, record,  # noqa: E402
                                     short_days, tilt, two)
from weir.run import CsvBars, DataError, FollowBars, ParityError, Refused, Runner, replay  # noqa: E402
from weir.run import journal as journal_module  # noqa: E402
from weir.run.sources import iso  # noqa: E402


def split(df, at=0.5):
    """The frame before and after a step."""
    t = df.index.get_level_values(0) if isinstance(df.index, pd.MultiIndex) else df.index
    cut = t.unique().sort_values()[int(t.nunique() * at)]
    return df[t < cut], df[t >= cut]


class Warm(Restarts):
    def go(self, s, data, d, **kw):
        warmup = kw.pop("warmup", None)
        warmup = None if warmup is None else CsvBars(warmup)
        return quiet(lambda: Runner(s, bars=CsvBars(data), run_dir=d, warmup=warmup, **kw).until_end())


class TheRunIsTheBacktest(Warm):
    @unsynced()
    def check(self, programs):
        traded = 0
        for k, (name, s, df) in enumerate(programs):
            engine = ENGINES[k % len(ENGINES)]
            before, after = split(df, (0.3, 0.5, 0.7)[k % 3])
            kw = {}
            if isinstance(df.index, pd.MultiIndex):
                kw["universe"] = sorted(set(df.index.get_level_values(1)))
            with self.subTest(name=name, engine=engine):
                d = self.dir()
                run = self.go(s, after, d, warmup=before, engine=engine, **kw)
                res = quiet(s.backtest, df, engine=engine)
                n = before.index.get_level_values(0).nunique()
                self.assertEqual(run.warmed_up, n)
                equity = res.equity.to_numpy()
                self.assertEqual([bits(x) for x in run.equity], [bits(x) for x in equity[n:]])
                self.assertEqual(bits(run.start_equity), bits(equity[n - 1]))
                # every output of every bar, the warm-up's too
                b = res.bars
                t = us(b.index.get_level_values(0))
                inst = b.index.get_level_values(1) if kw else [s.name] * len(b)
                got = {(int(r["t"]), r["instrument"]): r for r in day_files(d, "outputs")}
                self.assertEqual(len(got), len(b))
                for c in b.columns:
                    want = b[c].to_numpy(dtype=float)
                    self.assertEqual([i for i in range(len(b)) if bits(float(got[(int(t[i]), inst[i])][c])) != bits(
                        want[i])], [], c)
                # the trades that closed after it, one opened in it included
                last = before.index.get_level_values(0).max()
                trades = res.trades[res.trades["exit_time"] > last] if len(res.trades) else res.trades
                self.assertEqual(sorted(bits(x) for x in run.ledger["pnl"]), sorted(bits(x) for x in trades["pnl"]))
                self.assertEqual(len(cells(os.path.join(d, "trades.csv"))), len(trades))
                fills = cells(os.path.join(d, "fills.csv"), "# weir-fills 1")
                self.assertTrue(all(pd.Timestamp(f["time"]) > last for f in fills))
                traded += len(trades)
                again = quiet(replay, d, s, engine=ENGINES[ENGINES.index(engine) - 1])
                self.assertEqual(again.uncommitted, [])
        self.assertGreater(traded, 40)

    def test_strategies(self):
        self.check(random_cases()[:6])

    def test_panels(self):
        self.check([c for c in panel_cases() if c[2].index.get_level_values(0).nunique() > 1])  # one step has no before

    def test_broker_features(self):
        self.check(feature_cases())


class Kills(Warm):
    @unsynced()
    def test_at_every_write(self):
        for k, (s, df) in enumerate(((cross, short_days(14)), (pair, two(short_days(10))), (tilt, two(short_days(10))))):
            t = df["t"] if "t" in df else us(df.index)
            cut = sorted(set(t))[6]
            before, after = df[t < cut], df[t >= cut]
            kw = dict(bar="15min", engine=ENGINES[k % len(ENGINES)])
            whole = self.dir()
            with killed_at(0, 0) as seen:
                self.go(s, after, whole, warmup=before, **kw)
            want = record(whole)
            for n in range(1, seen[0] + 1):
                d = self.dir()
                with killed_at(n, (0.0, 0.6, 1.0)[n % 3]), self.assertRaises(Killed):
                    self.go(s, after, d, warmup=before, **kw)
                path = os.path.join(d, "events.csv")
                warm = os.path.exists(path) and b",warm," in open_bytes(path).rpartition(b"\n")[0]  # a whole line
                if not warm:
                    with self.assertRaisesRegex(DataError, "in its warm-up"):
                        replay(d, s)
                # what goes on may leave the warm-up out: it is in the record
                run = self.go(s, after, d, warmup=None if warm and n % 2 else before, **kw)
                self.assertEqual(run.continued, warm)
                self.assertEqual(run.warmed_up, 6)
                got = record(d)
                for key in want:
                    self.assertEqual(got[key], want[key], (s.name, n, key))

    @unsynced()
    def test_a_long_one_goes_on_from_its_snapshot(self):
        for s, df in ((cross, bars(300)), (tilt, two(bars(300)))):
            t = df["t"] if "t" in df else us(df.index)
            cut = sorted(set(t))[150]
            before, after = df[t < cut], df[t >= cut]
            whole, d = self.dir(), self.dir()
            a = self.go(s, after, whole, warmup=before)
            for steps in (0, 1, 80):
                run = quiet(lambda: Runner(s, bars=CsvBars(after), run_dir=d, warmup=CsvBars(before)))
                for _ in range(steps):
                    run.step()
                run._abandon()
            b = self.go(s, after, d)
            self.assertNotIn("from the first bar", str(b.events))
            self.assertSameRecord(whole, d)
            self.assertTrue(a.ledger.equals(b.ledger) and a.equity.equals(b.equity))
            self.assertEqual((a.start_equity, a.warmed_up), (b.start_equity, b.warmed_up))


class KilledTwice(Warm):
    """Once in the warm-up or just after it, and once more while the directory is cleared and made again."""

    @unsynced()
    def test_at_every_removal(self):
        df = bars(140)
        before, after = df.iloc[:100], df.iloc[100:]
        whole = self.dir()
        self.go(cross, after, whole, warmup=before, bar="15min")
        real = os.remove, os.rmdir
        done = 0
        for first in ("in it", "after its snapshot"):
            for n in range(1, 40):
                d = self.dir()
                event = Runner._event

                def dies(run, name, *args, **kw):
                    if name == "warm":
                        raise Killed
                    return event(run, name, *args, **kw)
                with (killed_at(200, 1.0) if first == "in it" else mock.patch.object(Runner, "_event", dies)), \
                        self.assertRaises(Killed):
                    self.go(cross, after, d, warmup=before, bar="15min")
                left = [n]

                def one(fn, left=left):
                    def removing(path, *args, **kw):
                        left[0] -= 1
                        if left[0] == 0:
                            raise Killed
                        return fn(path, *args, **kw)
                    return removing
                with mock.patch.object(journal_module.os, "remove", one(real[0])), \
                        mock.patch.object(journal_module.os, "rmdir", one(real[1])), contextlib.suppress(Killed):
                    self.go(cross, after, d, warmup=before, bar="15min")
                if left[0] > 0:  # there was nothing more to remove
                    break
                done += 1
                self.assertFalse(journal_module.begun(d), n)
                with self.assertRaisesRegex(Refused, "give its warm-up again"):
                    self.go(cross, after, d, bar="15min")
                self.assertFalse(self.go(cross, after, d, warmup=before, bar="15min").continued)
                self.assertSameRecord(whole, d, (first, n))
                self.assertEqual({f for f in os.listdir(d) if f.startswith(".")}, {".lock", ".gitignore"})
        self.assertGreater(done, 25)


    @unsynced()
    def test_without_the_gitignore(self):
        """Which is the user's to take away: it says nothing about how far the run got."""
        df = bars(140)
        before, after = df.iloc[:100], df.iloc[100:]
        whole = self.dir()
        self.go(cross, after, whole, warmup=before, bar="15min")
        for n in (15, 60, 200, 300):
            d = self.dir()
            with killed_at(n, 1.0), self.assertRaises(Killed):
                self.go(cross, after, d, warmup=before, bar="15min")
            os.remove(os.path.join(d, ".gitignore"))
            run = self.go(cross, after, d, warmup=before, bar="15min")
            self.assertEqual((run.continued, run.warmed_up), (False, 100))
            self.assertSameRecord(whole, d)


class TheBars(Warm):
    @unsynced()
    def test_the_runs_file_may_have_them_too(self):
        df = bars(200)
        want = self.go(cross, df.iloc[120:], self.dir(), warmup=df.iloc[:120])
        run = self.go(cross, df, self.dir(), warmup=df.iloc[:120])
        self.assertSameRecord(want.run_dir, run.run_dir)
        self.assertEqual(self.events(run), ["start", "warm", "stop"])

    def test_a_feed_goes_on_from_it(self):
        df = bars(60)
        data = flat(df)
        feed = Feed(os.path.join(self.tmp, "feed.csv"), *lines(data.iloc[40:]),
                    [int(t) + QUARTER + 1000 for t in data["t"].iloc[40:]])
        with feed.clock():
            run = Runner(cross, bars=FollowBars(feed.path), run_dir=self.dir(), bar="15min", warmup=df.iloc[:40])
            feed.on_end = run.stop
            run.forever()
        self.assertEqual([bits(x) for x in run.equity], [bits(x) for x in cross.backtest(df).equity.iloc[40:]])
        self.assertEqual(replay(run.run_dir, cross).steps, 60)

    def test_a_bar_still_being_made(self):
        """Its end is ahead of the clock: the run would trade on a price that isn't final."""
        df = bars(60)
        data = flat(df)
        now = int(data["t"].iloc[40]) - 60_000_000
        feed = Feed(os.path.join(self.tmp, "feed.csv"), *lines(data.iloc[39:]),
                    [int(t) + QUARTER + 1000 for t in data["t"].iloc[39:]], now=now)
        with feed.clock():
            half = df.iloc[:40].copy()
            half.iloc[39, 3] = half.iloc[39, 2]  # its price so far
            run = Runner(cross, bars=FollowBars(feed.path), run_dir=self.dir(), bar="15min", warmup=half)
            self.assertEqual(run.warmed_up, 39)
            self.assertIn("of the warm-up not used", run.left_out[0])
            feed.on_end = run.stop
            run.forever()
            self.assertEqual([bits(x) for x in run.equity], [bits(x) for x in cross.backtest(df).equity.iloc[39:]])
            for data in (df.iloc[39:], df):  # and before a plain file
                feed.now, late = now, int(us(df.index)[-1]) + QUARTER
                d = self.dir()
                self.assertEqual(Runner(cross, bars=CsvBars(data), run_dir=d, bar="15min",
                                        warmup=half).until_end().equity.size, 0)
                feed.now = late
                run = Runner(cross, bars=CsvBars(data), run_dir=d).until_end()
                self.assertEqual([bits(x) for x in run.equity], [bits(x) for x in cross.backtest(df).equity.iloc[39:]])

    def test_the_disk_has_it_all_before_the_run_begins(self):
        waiting, real = {}, journal_module.os.fsync
        put = journal_module._File._put

        def watched(file, text):
            waiting[file.f.fileno()] = file.path
            return put(file, text)

        def fsync(fd):
            waiting.pop(fd, None)
            return real(fd)
        seen = []
        event = Runner._event

        def noted(run, name, *args, **kw):
            if name == "warm":
                seen.append(dict(waiting))
            return event(run, name, *args, **kw)
        with mock.patch.object(journal_module._File, "_put", watched), \
                mock.patch.object(journal_module.os, "fsync", fsync), mock.patch.object(Runner, "_event", noted):
            self.go(cross, bars(200).iloc[150:], self.dir(), warmup=bars(200).iloc[:150])
        self.assertEqual((seen, waiting), ([{}], {}))


    def test_a_last_line_without_its_end(self):
        """Its step isn't in the warm-up at all, so the run's own bars can give it whole."""
        path = os.path.join(self.tmp, "warm.csv")
        data = two(bars(30)).drop(columns="arrived")
        before, times = data[data["t"] <= data["t"].iloc[30]], sorted(set(data["t"]))
        t = times.index(before["t"].iloc[-1])
        text = before.to_csv(index=False, lineterminator="\n")
        index = pd.MultiIndex.from_arrays([pd.to_datetime(data["t"], unit="us", utc=True), data["instrument"]])
        own, frame = data[data["t"] >= times[t - 1]], data.drop(columns=["t", "instrument"]).set_axis(index)
        for s in (pair, tilt):
            want = quiet(s.backtest, frame).equity
            a, b = (len(x) for x in text.splitlines()[-2:])
            for cut, n in ((1, t), (4, t), (b - 5, t), (a + b - 4, t - 1)):  # the last two in the line's time
                with open(path, "w", encoding="utf-8", newline="") as f:
                    f.write(text[:-cut])
                run = self.go(s, own, self.dir(), warmup=path, bar="15min")
                self.assertEqual(run.warmed_up, n)
                self.assertIn(f"The warm-up ends before {iso(times[n])}", run.left_out[0])
                self.assertEqual([bits(x) for x in run.equity], [bits(x) for x in want.iloc[n:]])
                self.assertEqual(self.events(run).count("late"), 0)

    def test_one_with_the_newest_bar_first(self):
        """Without its last line's end no other bar is sure to come first: the error says what to do."""
        path = os.path.join(self.tmp, "warm.csv")
        text = flat(bars(20)).iloc[::-1].to_csv(index=False, lineterminator="\n")
        for cut in (1, 60):
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(text[:-cut])
            with self.assertRaisesRegex(DataError, "no line ending.*Add a line break at its end"):
                self.go(cross, bars(30).iloc[20:], self.dir(), warmup=path, bar="15min")
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        self.assertEqual(self.go(cross, bars(30).iloc[20:], self.dir(), warmup=path, bar="15min").warmed_up, 20)

    def test_a_bad_bar(self):
        """The warm-up starts over each time, so going on without the bar isn't offered: it wouldn't work."""
        data = two(bars(20)).drop(columns="arrived").assign(_delist=0.0)
        bad = data.copy()
        bad.loc[8, "_delist"] = 0.5
        d = self.dir()
        for skip in (False, True):
            with self.assertRaisesRegex(DataError, "a bar of the warm-up.*put it right there, or take it out") as e:
                self.go(pair, data.iloc[19:], d, warmup=bad.iloc[:19], bar="15min", skip_refused=skip)
            self.assertNotIn("skip", str(e.exception))
        self.assertEqual(self.go(pair, data.iloc[19:], d, warmup=data.iloc[:19], bar="15min").warmed_up, 10)


class Refusals(Warm):
    def test_other_bars(self):
        df = bars(60)
        before, after = df.iloc[:40], df.iloc[40:]
        for warmup, why in ((before.drop(columns="open"), "no column `open`"), (before.iloc[:0], "no bars"),
                            (before.assign(instrument="x"), "both name their instruments")):
            with self.assertRaisesRegex(DataError, why):
                self.go(cross, after, self.dir(), warmup=warmup)
        d = self.dir()
        self.go(cross, after.iloc[:10], d)
        with self.assertRaisesRegex(Refused, "began without a warm-up"):
            self.go(cross, after, d, warmup=before)
        d = self.dir()
        old, other = os.path.join(self.tmp, "old.csv"), os.path.join(self.tmp, "other.csv")
        before.to_csv(old, index_label="t")
        kw = dict(run_dir=d, bar="15min")
        Runner(cross, bars=after, warmup=old, **kw).until_end()
        os.remove(old)  # it is in the record, so it isn't read again
        Runner(cross, bars=after, warmup=old, **kw).until_end()
        with self.assertRaisesRegex(Refused, "the warm-up's file was '../old.csv' and is now '../other.csv'"):
            Runner(cross, bars=after, warmup=other, **kw)
        d = self.dir()
        os.makedirs(d)
        with self.assertRaises(FileNotFoundError):
            Runner(cross, bars=after, run_dir=d, warmup=os.path.join(self.tmp, "no.csv"))
        self.assertEqual(set(os.listdir(d)) - {".lock"}, set())

    def test_starting_over_removes_only_the_runs_files(self):
        df = bars(200)
        d = self.dir()
        with killed_at(500, 1.0), self.assertRaises(Killed):
            self.go(cross, df.iloc[150:], d, warmup=df.iloc[:150])
        note = os.path.join(d, "note.txt")
        with open(note, "w") as f:
            f.write("mine")
        self.go(cross, df.iloc[150:], d, warmup=df.iloc[:150])
        self.assertTrue(os.path.exists(note))


class FromAShell(_CommandLine):
    def test_what_it_says(self):
        old = os.path.join(self.tmp, "old.csv")
        df = bars(150)
        df.iloc[:100].to_csv(old, index_label="t")
        d = self.dir()
        code, out, err = self.weir("run", self.file, "--bars", self.bars, "--bar", "15min", "--run", d, "--warmup", old)
        self.assertEqual((code, err), (0, ""))
        res = cross.backtest(df)
        start, end = res.equity.iloc[99], res.equity.iloc[-1]
        first, second = out.splitlines()[:2]
        self.assertEqual(first, f"new run of cross in {d}, after a warm-up of 100 steps: equity {start:,.2f}")
        self.assertTrue(second.endswith(f"equity {end:,.2f} ({end - start:+,.2f} since the warm-up)"), second)
        self.assertTrue(second.startswith("cross: 50 steps, "), second)
        self.assertEqual(self.weir("run", d)[0], 0)
        self.assertEqual(self.weir("replay", d)[0], 0)
        d = self.dir()  # killed in it: the directory alone isn't enough to start over from
        with killed_at(200, 1.0), self.assertRaises(Killed):
            self.weir("run", self.file, "--bars", self.bars, "--bar", "15min", "--run", d, "--warmup", old)
        code, _, err = self.weir("run", d)
        self.assertEqual(code, 5)
        self.assertIn("in its warm-up", err)

    def test_ctrl_c_in_it(self):
        old = os.path.join(self.tmp, "old.csv")
        bars(150).iloc[:100].to_csv(old, index_label="t")
        d = self.dir()
        args = ("run", self.file, "--bars", self.bars, "--bar", "15min", "--run", d, "--warmup", old)
        real, n = Runner._update, [0]

        def update(run, t, rows):
            n[0] += 1
            if n[0] == 50:
                signal.raise_signal(signal.SIGINT)
            return real(run, t, rows)
        with mock.patch.object(Runner, "_update", update):
            code, _, err = self.weir(*args)
        self.assertEqual((code, err), (0, "stopped before the first new bar; the next start begins here again\n"))
        code, out, err = self.weir(*args)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("after a warm-up of 100 steps", out)


for _name in [n for n in dir(_CommandLine) if n.startswith("test_")]:
    setattr(FromAShell, _name, None)
del _CommandLine


class PlantedBugs(Warm):
    @unsynced()
    def test_the_account_started_again_after_it(self):
        """What the owner's decision K rules out: the backtest of the record would be another."""
        df = bars(200)
        real = Runner._warm_up

        def anew(run, history):
            real(run, history)
            run.live = run.strategy.live(engine=run.engine)
        with mock.patch.object(Runner, "_warm_up", anew), self.assertRaises(ParityError):
            self.go(cross, df.iloc[150:], self.dir(), warmup=df.iloc[:150])

    @unsynced()
    def test_its_trades_in_the_ledger(self):
        df = bars(200)
        real = Runner._booked

        def all_of_them(run, t, rows, booked):
            warm, run._warm = run._warm, -np.inf
            try:
                return real(run, t, rows, booked)
            finally:
                run._warm = warm
        with mock.patch.object(Runner, "_booked", all_of_them), self.assertRaises(ParityError):
            self.go(cross, df.iloc[150:], self.dir(), warmup=df.iloc[:150])

    @unsynced()
    def test_a_half_done_one_gone_on_from(self):
        df = bars(120)

        def go():
            whole, d = self.dir(), self.dir()
            self.go(cross, df.iloc[90:], whole, warmup=df.iloc[:90])
            with killed_at(200, 1.0), contextlib.suppress(Killed):
                self.go(cross, df.iloc[90:], d, warmup=df.iloc[:90])
            try:
                self.go(cross, df.iloc[90:], d, warmup=df.iloc[:90])
            except (ParityError, DataError):
                return False
            return record(whole) == record(d)
        self.assertTrue(go())
        real = journal_module.begun
        with mock.patch("weir.run.runner.begun", lambda d: real(d) or os.path.exists(os.path.join(d, "days.csv"))):
            self.assertFalse(go())


if __name__ == "__main__":
    unittest.main()
