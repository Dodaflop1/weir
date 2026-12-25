"""Rare ways a paper run went wrong (``weir.run``): a stop lost while it started, a bar after a delisting, a record
cut inside a cell, an odd line break in a feed, and a local midnight that comes twice."""

import json
import os
import subprocess
import sys
import time
import unittest

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from test_paper_run import PYTHON, Runs, quiet  # noqa: E402
from test_paper_run_follow import Feed  # noqa: E402
import weir  # noqa: E402
from weir import Orders, Price, lag, strategy, units, where  # noqa: E402
from weir.run import CsvBars, DataError, FollowBars, Runner, replay  # noqa: E402
from weir.run.journal import Reader  # noqa: E402

T, MINUTE = 1767603600000000, 60_000_000
ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])


@strategy(size=units(3))
def one(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(where(close > lag(close, 1), 1.0, -1.0))


@strategy(size=units(3), sleeves=3)
def three(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(where(close > lag(close, 1), 1.0, -1.0))


def bar(i, **more):
    return {**{c: 10.0 + i for c in ("open", "high", "low", "close")}, **more}


class AfterADelisting(Runs):
    """A's last bar is on step 1, where B has none, so the step is still open when A sends one more."""

    def rows(self, stray):
        return pd.DataFrame([{"t": T + i * MINUTE, "instrument": x, **bar(i, _delist=float(x == "A" and i == 1))}
                             for i in range(4) for x in "ABC"
                             if not (x == "B" and i == 1) and not (x == "A" and i > (2 if stray else 1))])

    def test_only_the_stray_bar_is_left_out(self):
        for engine in ENGINES:
            with self.subTest(engine=engine):
                want = quiet(lambda: Runner(three, bars=CsvBars(self.rows(False)), run_dir=self.dir(), bar="1min",
                                            engine=engine).until_end())
                d = self.dir()
                go = lambda: quiet(lambda: Runner(three, bars=CsvBars(self.rows(True)), run_dir=d,  # noqa: E731
                                                  bar="1min", engine=engine, skip_refused=True).until_end())
                with self.assertRaisesRegex(DataError, "'A' .*not in the universe; its last bar"):
                    go()
                run = go()
                self.assertEqual(run.equity.tolist(), want.equity.tolist())
                self.assertEqual(len(run.equity), 4)
                quiet(lambda: replay(d, three))

    def test_the_assembler_alone(self):
        for engine in ENGINES:
            live = three.live(universe=list("ABC"), engine=engine)
            asm = live.assembler()
            for x in "ABC":
                asm.push(x, T, bar(0))
            asm.push("A", T + MINUTE, bar(1, _delist=True))
            asm.push("C", T + MINUTE, bar(1))
            with self.assertRaisesRegex(KeyError, "not in the universe"):
                asm.push("A", T + 2 * MINUTE, bar(2))
            closed, = asm.push("B", T + 2 * MINUTE, bar(2))
            self.assertEqual((closed.reason, closed.missing), ("watermark", ["B"]))
            closed, = asm.push("C", T + 2 * MINUTE, bar(2))
            self.assertEqual((closed.reason, sorted(closed.values.steps)), ("complete", ["B", "C"]))


class CutRecords(Runs):
    def test_a_row_cut_inside_a_cell_with_line_breaks(self):
        path = os.path.join(self.tmp, "events.csv")
        head, whole, last = "t,event\n", '1,"a ""b""\nc"\n', '2,"first\nsecond\nthird"\n'
        for cut in range(len(last)):
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(head + whole + last[:cut])
            reader = Reader(path, ("t", "event"))
            self.assertEqual(reader.read(), [["1", 'a "b"\nc']], cut)
            self.assertEqual(reader.at, len(head + whole))
            with open(path, "a", encoding="utf-8", newline="") as f:
                f.write(last[cut:])
            self.assertEqual(reader.read(), [["2", "first\nsecond\nthird"]], cut)


    def test_a_stray_quote_is_damage_and_the_file_is_left_alone(self):
        """A cut last row can be told from it: taken for one, the restart deleted every row after the quote."""
        frame = pd.DataFrame([{"t": T + i * MINUTE, **bar(i)} for i in range(6)])
        go = lambda d, n: quiet(lambda: Runner(one, bars=CsvBars(frame.iloc[:n]), run_dir=d,  # noqa: E731
                                               bar="1min").until_end())
        for name in ("events.csv", "outputs", "steps", "bars"):
            for where_ in ("start of a cell", "inside a cell", "last row"):
                with self.subTest(file=name, where=where_):
                    d = self.dir()
                    go(d, 4)
                    path = os.path.join(d, name)
                    if os.path.isdir(path):
                        path = os.path.join(path, os.listdir(path)[0])
                    with open(path, "rb") as f:
                        lines = f.read().splitlines(keepends=True)
                    k = 2 if name == "bars" else 1
                    k = len(lines) - 1 if where_ == "last row" else k
                    at = lines[k].index(b",") + (2 if where_ == "inside a cell" else 1)
                    lines[k] = lines[k][:at] + b'"' + lines[k][at:]
                    data = b"".join(lines)
                    with open(path, "wb") as f:
                        f.write(data)
                    days = os.path.join(d, "days.csv")
                    with open(days, "rb") as f:
                        head = f.readline()
                    with open(days, "wb") as f:  # as if killed before the day was finished
                        f.write(head)
                    with self.assertRaisesRegex(DataError, "was changed after the run wrote it" if name == "bars" else
                                                f"damaged: line {k + 1} has a quotation mark"):
                        go(d, 6)
                    with open(path, "rb") as f:
                        self.assertEqual(f.read(), data)

    def test_a_long_file_is_read_in_one_pass(self):
        path = os.path.join(self.tmp, "events.csv")
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("at,event,t,instrument,detail\n" + '1,refused,2,A,"a, ""b"""\n' * 50_000 + '3,refused,4,A,"cut\nhere\n')
        start = time.perf_counter()
        self.assertEqual(len(Reader(path).read()), 50_000)
        self.assertLess(time.perf_counter() - start, 5.0)


class OddLineBreaks(Runs):
    def test_json_text_sequences(self):
        path = os.path.join(self.tmp, "feed.jsonl")
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("".join("\x1e" + json.dumps({"t": T + i * 5 * MINUTE, **bar(i)}) + "\n" for i in range(3)))
        run = quiet(lambda: Runner(one, bars=FollowBars(path), run_dir=self.dir(), bar="5min").until_end())
        self.assertEqual(len(run.equity), 3)

    def test_a_feed_reads_them_as_text(self):
        for kind in ("jsonl", "csv"):
            for odd in ("\u2028", "\u2029", "\x85", "\x0b", "\x0c", "\x1c"):
                for end in ("\n", "\r\n"):
                    if kind == "jsonl" and odd < " ":
                        continue  # JSON escapes these
                    rows = [{"t": T + i * 5 * MINUTE, **bar(i), "note": f"a{odd}b"} for i in range(3)]
                    lines = [json.dumps(r, ensure_ascii=False) for r in rows] if kind == "jsonl" else \
                        [",".join(rows[0])] + [",".join(map(str, r.values())) for r in rows]
                    path = os.path.join(self.tmp, f"feed.{kind}")
                    with open(path, "w", encoding="utf-8", newline="") as f:
                        f.write(end.join(lines) + end)
                    with self.subTest(kind=kind, odd=odd, end=end):
                        run = quiet(lambda: Runner(one, bars=FollowBars(path), run_dir=self.dir(),
                                                   bar="5min").until_end())
                        self.assertEqual(len(run.equity), 3)


class MidnightTwice(Runs):
    """Clocks that go back onto midnight (Havana), or skip it: a feed written bar by bar, in one run."""

    def follow(self, first, n, bar="1h", offset=False, zone="America/Havana", lines=None):
        path = os.path.join(self.tmp, "feed.csv")
        if lines is None:
            starts = pd.date_range(first, periods=n, freq=bar, tz="UTC").tz_convert(zone)
            form = "%Y-%m-%d %H:%M" + ("%z" if offset else "")
            lines = ([f"{t.strftime(form)},{i},{i},{i},{i}\n" for i, t in enumerate(starts, 1)],
                     [int(t.timestamp() * 1e6) + pd.Timedelta(bar) // pd.Timedelta("1us") for t in starts])
        lines, ends = lines
        feed = Feed(path, "t,open,high,low,close\n", lines, ends)
        with feed.clock():
            run = Runner(one, bars=FollowBars(path, tz=zone), run_dir=self.dir(), bar=bar)
            waits = []

            def on_end():
                waits.append(1)
                if len(waits) > 3:
                    run.stop()
            feed.on_end = on_end
            try:
                quiet(run.forever)
            except DataError as e:
                return run, str(e)
        return run, None

    def test_it_stops_as_at_any_other_repeated_hour(self):
        for first, zone, why in (("2025-11-02 03:00", "America/Havana", "2025-11-02 00:00 happens twice"),
                                 ("2025-11-02 04:00", "America/New_York", "2025-11-02 01:00 happens twice")):
            run, error = self.follow(first, 5, zone=zone)
            self.assertIn(why, error)
            self.assertIn(f"write all the feed's times with their offset from UTC, such as {why[:16]}-04:00, or in UTC "
                          "with a Z", error)
            self.assertNotIn("revised", self.events(run))

    def test_times_with_their_offset_go_on(self):
        run, error = self.follow("2025-11-02 03:00", 5, offset=True)
        self.assertEqual((error, len(run.equity)), (None, 5))

    def test_a_midnight_that_is_skipped(self):
        """9 March 2025 begins at 01:00: a bar stamped 00:00 took that place, and the real one was ignored."""
        for bar in ("1h", "30min"):
            lines = [f"2025-03-0{d},{x},{x},{x},{x}\n" for d, x in (("8 23:00", 1), ("9 00:00", 2), ("9 01:00", 3))]
            ends = [int(pd.Timestamp(t, tz="UTC").timestamp() * 1e6) for t in
                    ("2025-03-09 05:00", "2025-03-09 06:00", "2025-03-09 06:00:01")]
            run, error = self.follow(None, 0, bar=bar, lines=(lines, ends))
            self.assertIn("2025-03-09 00:00 never happens in America/Havana: the clocks skip it; that day begins at "
                          "01:00. Correct the bar's time, or write all", error)
            self.assertNotIn("revised", self.events(run))
            run, error = self.follow(None, 0, bar=bar, lines=(lines[::2], ends[::2]))  # a correct feed
            self.assertEqual((error, len(run.equity)), (None, 2))

    def test_daily_bars_are_dates(self):
        frame = pd.DataFrame({"t": ["2025-11-01", "2025-11-02", "2025-11-03"], **{c: [1.0, 2.0, 3.0] for c in
                                                                                  ("open", "high", "low", "close")}})
        run = quiet(lambda: Runner(one, bars=CsvBars(frame, tz="America/Havana"), run_dir=self.dir(),
                                   bar="1D").until_end())
        self.assertEqual(len(run.equity), 3)


@unittest.skipIf(sys.platform == "win32", "SIGTERM ends a process at once on Windows")
class StoppedWhileStarting(Runs):
    def test_a_stop_python_drops(self):
        """The signal comes inside a weak reference's callback, as an import's can: Python drops what it raises."""
        with open(os.path.join(self.tmp, "s.py"), "w", encoding="utf-8") as f:
            f.write("""\
import os, signal, weakref
from weir import Orders, Price, strategy

class A: pass
def callback(_):
    os.kill(os.getpid(), signal.SIGTERM)
    [None for _ in range(1000)]
a = A(); ref = weakref.ref(a, callback); del a

@strategy
def s(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(0.0)
""")
        with open(os.path.join(self.tmp, "f.csv"), "w", encoding="utf-8") as f:
            f.write("t,open,high,low,close\n2026-01-05 09:00,1,1,1,1\n")
        for bars in ("f.csv", "-"):  # "-": standard input, which has no line yet
            with self.subTest(bars=bars):
                self.stopped(bars)

    def stopped(self, bars):
        p = subprocess.Popen([sys.executable, "-m", "weir", "run", "s.py", "--bars", f"follow:{bars}", "--run", "r",
                              "--bar", "5min"], cwd=self.tmp, env={**os.environ, "PYTHONPATH": PYTHON}, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            p.wait(timeout=30)  # its standard input stays open
        except subprocess.TimeoutExpired:
            p.kill()
            p.communicate()
            self.fail("the run went on after it was asked to stop")
        _, err = p.communicate()
        self.assertNotIn("Error", err.replace("Exception ignored", ""))


if __name__ == "__main__":
    unittest.main()
