"""Continuing a paper run after a stop or a crash (``weir.run``; design 0034, §3.3, phase 2).

* **Kills**: a run killed at every write to its files, with none, half or all of that write on disk, then continued,
  equals the run that was never killed: every file, on both engines, for a strategy, a panel strategy and a portfolio.
  Then random programs of every broker feature, each killed several times, with bars that come late and twice.
* **A real kill**: a process killed by the system while it writes.
* **Daily batches**: a session per start gives the same files as one run of all of them, and both are the backtest.
* **What is given again** is skipped; what was missed is late; what was revised is noted.
* **Refusals**: other settings, a refused bar, a found difference, damaged files.
* **Planted bugs**, each caught and then reverted.
"""

import contextlib
import json
import json
import os
import shutil
import subprocess
import sys
import time
import unittest
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from test_paper_run import CommandLine as _CommandLine  # noqa: E402
from test_paper_run import (ENGINES, MIN, PYTHON, T0, Runs, arriving, bars, bits, cells, cross,  # noqa: E402
                            feature_cases, panel_cases, quiet, random_cases, spacing, unsynced, us)
import weir  # noqa: E402
from weir import Orders, Price, Weights, portfolio, strategy, units  # noqa: E402
from weir.run import CsvBars, DataError, ParityError, Refused, Runner, WriteError, replay  # noqa: E402
from weir.run import journal as journal_module  # noqa: E402
from weir.run import runner as runner_module  # noqa: E402
from weir.run import state as state_module  # noqa: E402

QUARTER = 15 * MIN


class Killed(BaseException):
    """The process dies here."""


@contextlib.contextmanager
def killed_at(n, part):
    """Kill the run at its ``n``-th write, with ``part`` (0 to 1) of that write's bytes on disk. Yields the count of
    writes so far."""
    real, real_state, seen = journal_module._File._put, state_module._write, [0]

    def put(file, text):
        seen[0] += 1
        if seen[0] == n:
            data = text.encode("utf-8")
            file.f.flush()
            with open(file.path, "ab") as f:
                f.write(data[:int(len(data) * part)])
            raise Killed
        return real(file, text)

    def write(path, content):
        seen[0] += 1
        if seen[0] == n:
            if part == 1.0:  # the rename is what makes it count
                real_state(path, content)
            elif part:
                with open(path + ".tmp", "w", encoding="utf-8") as f:
                    f.write("half of")
            raise Killed
        return real_state(path, content)
    with mock.patch.object(journal_module._File, "_put", put), mock.patch.object(state_module, "_write", write):
        yield seen


def open_bytes(path) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def record(run_dir) -> dict:
    """Everything a run directory says that a restart must not change, by file: all but the lines of the starts and the
    stops, and where they put ``events.csv``'s end in ``days.csv``."""
    out = {}
    for name in ("bars", "steps", "outputs"):
        out[name] = {}
        for day in sorted(os.listdir(os.path.join(run_dir, name))):
            with open(os.path.join(run_dir, name, day), "rb") as f:
                out[name][day] = f.read()
    for name in ("trades.csv", "fills.csv", "closes.csv"):
        with open(os.path.join(run_dir, name), "rb") as f:
            out[name] = f.read()
    for name in ("state.json", "state-day.json"):
        path = os.path.join(run_dir, name)
        out[name] = open_bytes(path) if os.path.exists(path) else None
    out["events"] = [tuple(e.values()) for e in cells(os.path.join(run_dir, "events.csv"))
                     if e["event"] not in ("start", "restart", "stop")]
    days = {r["day"]: r for r in cells(os.path.join(run_dir, "days.csv"))}
    out["days"] = [{k: v for k, v in r.items() if k not in ("events_bytes", "sha256_events")} for r in days.values()]
    return out


class Restarts(Runs):
    def assertSameRecord(self, a, b, msg=None):
        a, b = record(a), record(b)
        for k in a:
            self.assertEqual(a[k], b[k], f"{msg} {k}")

    def go(self, s, data, d, **kw):
        return quiet(lambda: Runner(s, bars=CsvBars(data), run_dir=d, **kw).until_end())


@strategy(size=units(3), sleeves=2)
def pair(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=weir.where(close > weir.lag(close, 1), 1.0, -1.0), stop=weir.from_entry(-0.001))


@portfolio(capital=1000.0, costs=weir.Costs(commission_pct=0.1), long_only=False)
def tilt(open: Price, close: Price) -> Weights:
    return Weights(weir.where(close > weir.lag(close, 1), 0.4, -0.2))


def two(df, late=()):
    """The bars of ``df`` for two instruments, with B's bar missing on row 3; the rows of B in ``late`` arrive after
    their cross-section's deadline of 5 seconds."""
    rows = []
    for i, (t, r) in enumerate(zip(us(df.index), df.to_dict("records"))):
        for j, inst in enumerate("AB"):
            if (i, inst) != (3, "B"):
                x = {k: round(v + j * (1 + i % 3) * 0.25, 6) for k, v in r.items()}
                wait = 6_000_000 if inst == "B" and i in late else j * 1_000_000
                rows.append({"t": t, "instrument": inst, "arrived": t + QUARTER + wait, **x})
    return pd.DataFrame(rows)


def short_days(n=9):
    """``n`` bars, the last ones of one day and the first ones of the next."""
    df = bars(96 + n // 2)
    return df.iloc[96 - (n - n // 2):]


class KilledAtEveryWrite(Restarts):
    def every_write(self, s, data, engine, **kw):
        """Kill at each write of the run, and at each of a restart's; every time the end is the same, the snapshot
        too."""
        whole = self.dir()
        with killed_at(0, 0) as seen:
            self.go(s, data, whole, engine=engine, **kw)
        writes = seen[0]
        self.assertGreater(writes, 30)
        want = record(whole)
        for n in range(1, writes + 1):
            for part in (0.0, 0.6, 1.0):
                d = self.dir()
                with killed_at(n, part), self.assertRaises(Killed):
                    self.go(s, data, d, engine=engine, **kw)
                if n % 5 == 0:  # and again, soon after it starts again
                    with killed_at(1 + n // 5 % 4, part), contextlib.suppress(Killed):
                        self.go(s, data, d, **kw)
                if n % 3 == 0 and part == 0.6 and journal_module.begun(d):  # what a killed run left can be replayed
                    with contextlib.suppress(DataError):  # before its first bar there is nothing to
                        quiet(replay, d, s)
                run = self.go(s, data, d, **kw)
                got = record(d)
                for k in want:
                    self.assertEqual(got[k], want[k], (n, part, k))
                self.assertEqual(run._closed_run, True)
                if n % 4 == 0:
                    self.assertEqual(quiet(replay, d, s).uncommitted, [])
                shutil.rmtree(d)
        return writes

    @unsynced()
    def test_a_strategy(self):
        for engine in ENGINES:
            self.every_write(cross, short_days(), engine, bar="15min")

    @unsynced()
    def test_a_panel_strategy(self):
        for engine in ENGINES:
            self.every_write(pair, two(short_days(8), late=(1, 5)), engine, bar="15min", deadline="5s")

    @unsynced()
    def test_a_portfolio(self):
        for engine in ENGINES:
            self.every_write(tilt, two(short_days(8), late=(6,)), engine, bar="15min", deadline="5s")

    def test_before_the_first_bar(self):
        """While the manifest is written, and between the first directories."""
        real, made = journal_module.write_manifest, os.makedirs
        df = bars(5)
        want = self.dir()
        self.go(cross, df, want)

        def half(path, tables):
            real(path, tables)
            with open(path, "rb+") as f:
                f.truncate(60)
            raise Killed

        def dies(name):
            def makedirs(path, **kw):
                made(path, **kw)
                if path.endswith(name):
                    raise Killed
            return makedirs
        for patch in (mock.patch.object(journal_module, "write_manifest", half),
                      *(mock.patch.object(journal_module.os, "makedirs", dies(x)) for x in ("bars", "outputs"))):
            d = self.dir()
            with patch, self.assertRaises(Killed):
                self.go(cross, df, d)
            self.go(cross, df, d)
            self.assertSameRecord(want, d)
            self.assertEqual([e["event"] for e in cells(os.path.join(d, "events.csv"))], ["start", "stop"])


class KilledAtRandom(Restarts):
    """Programs of every kind, each killed several times at random writes. The run they equal is the backtest: that is
    ``tests/test_paper_run.py``'s check, repeated here on the equity and the trades."""

    @unsynced()
    def check_all(self, programs, seed, **kw):
        rng = np.random.default_rng(seed)
        for name, s, df in programs:
            engine = ENGINES[int(rng.integers(len(ENGINES)))]
            with self.subTest(name=name, engine=engine):
                whole, d = self.dir(), self.dir()
                with killed_at(0, 0) as seen:
                    a = self.go(s, df, whole, engine=engine, **kw)
                for n in np.sort(rng.integers(1, seen[0], 3)).tolist():
                    with killed_at(max(1, n // 2), float(rng.choice([0.0, 0.3, 0.9, 1.0]))), \
                            contextlib.suppress(Killed):
                        self.go(s, df, d, engine=engine, **kw)
                b = self.go(s, df, d, engine=engine, **kw)
                self.assertSameRecord(whole, d, name)
                res = quiet(s.backtest, df.drop(columns="arrived", errors="ignore"), engine=engine)
                if "arrived" not in df:
                    self.assertEqual([bits(x) for x in b.equity], [bits(x) for x in res.equity])
                    self.assertEqual(len(b.ledger), len(res.trades))
                self.assertTrue(a.ledger.equals(b.ledger))
                self.assertTrue(a.equity.equals(b.equity))
                other = ENGINES[ENGINES.index(engine) - 1]
                self.assertEqual(quiet(replay, d, s, engine=other).uncommitted, [])

    def test_strategies(self):
        self.check_all(random_cases()[:6], 1)

    def test_panels(self):
        self.check_all(panel_cases()[::2], 2)

    def test_broker_features(self):
        self.check_all(feature_cases(), 3)

    def test_entries_held_back_by_old_costs(self):
        """What ``Costs(max_age=)`` holds back is in no output, so a replay, and a restart that reads the steps of the day
        back, work it out from the bars (``weir.orders.stale_costs``): with two costs, blank on different bars."""
        def rules(open: Price, high: Price, low: Price, close: Price, a: Price, b: weir.Ratio) -> Orders:
            return Orders(entry=weir.where(close > weir.lag(close, 1), 1.0, 0.0), entry_type=weir.limit(close * 0.998),
                          exit=close < weir.lag(close, 2), costs=weir.Costs(slippage=weir.ema(a, 1), half_spread_pct=b,
                                                                           max_age=2))
        rng = np.random.default_rng(0)
        programs = []
        for n in range(4):
            df = bars(150, seed=n)
            if n % 2:
                s = weir.orders.Strategy(rules, "sleeved", size=units(1), sleeves=2)
                df = pd.concat({"A": df, "B": df.iloc[7:] * 1.5}, names=["instrument", "t"]).swaplevel().sort_index()
            else:
                s = weir.orders.Strategy(rules, "one", size=units(1))
            blank = lambda v: np.where(rng.random(len(df)) < 0.7, np.nan, v)  # noqa: E731
            programs.append((s.name + str(n), s, df.assign(a=blank(0.01), b=blank(0.02))))
        for name, s, df in programs:
            live, held = s.live(**({"universe": ["A", "B"]} if "sleeved" in name else {})), 0
            for t, g in df.groupby(level=0):
                if "sleeved" in name:
                    steps = quiet(live.update, t, {i: r for (_, i), r in g.to_dict("index").items()}).steps.values()
                else:
                    steps = [quiet(live.update, **g.iloc[0].to_dict())]
                held += sum(st.values["next_entry"] != 0.0 and not any(i["reason"] == "entry" for i in st.intents)
                            for st in steps)
            self.assertGreater(held, 10, name)
        self.check_all(programs, 5)

    def test_bars_that_come_late(self):
        for k, (name, s, df) in enumerate(panel_cases()[1::4]):
            step = spacing(df)
            self.check_all([(name, s, arriving(df, k, 0.08, step))], 4 + k, bar=f"{step}us",
                           deadline=f"{step * 4 // 5}us")


class Snapshots(Restarts):
    def stopped(self, s, df, d, steps, **kw):
        run = quiet(Runner, s, bars=CsvBars(df), run_dir=d, **kw)
        for _ in range(steps):
            run.step()
        run._abandon()

    def restart(self, s, df, d):
        """Continue the run: what its restart said, and the steps the model was given up to then."""
        given = []
        real = Runner._update

        def update(run, t, rows):
            given.append(t)
            return real(run, t, rows)
        with mock.patch.object(Runner, "_update", update):
            run = quiet(Runner, s, bars=CsvBars(df), run_dir=d)
        n = len(given)
        run.until_end()
        return [e["detail"] for e in run.events if e["event"] == "restart"][-1], n

    def programs(self):
        return [("cross", cross, bars(230)), ("pair", pair, two(bars(230))), ("tilt", tilt, two(bars(230)))]

    @unsynced()
    def test_only_what_came_after_it_is_run_again(self):
        for name, s, df in self.programs():
            whole = self.dir()
            self.go(s, df, whole)
            for steps in (1, 95, 96, 97, 200):
                d = self.dir()
                self.stopped(s, df, d, steps)
                said, n = self.restart(s, df, d)
                self.assertEqual((n, "0 steps run again" in said, "from the first bar" in said), (0, True, False), said)
                self.assertSameRecord(whole, d, (name, steps))

    @unsynced()
    def test_without_it_everything_is(self):
        """Missing, cut short, a byte changed, of another version, or left behind by the journal."""
        def old(d):
            shutil.copy(os.path.join(d, "older.json"), os.path.join(d, "state.json"))

        def edit(name, change):
            def doing(d):
                path = os.path.join(d, name)
                data = change(open_bytes(path))
                with open(path, "wb") as f:
                    f.write(data)
            return doing
        flip = lambda data: data[:200] + bytes([data[200] ^ 1]) + data[201:]  # noqa: E731
        for name, s, df in self.programs():
            whole = self.dir()
            self.go(s, df, whole)
            for damage, why in ((lambda d: os.remove(os.path.join(d, "state.json")), "there is no state.json"),
                                (lambda d: os.remove(os.path.join(d, "state-day.json")), "there is no state-day.json"),
                                (edit("state.json", lambda data: data[:90]), "state.json is damaged"),
                                (edit("state.json", flip), "state.json is damaged"),
                                (edit("state-day.json", flip), "state-day.json is damaged"),
                                (edit("state.json", lambda data: b""), "state.json is damaged"),
                                (old, "state.json is older than state-day.json")):
                d = self.dir()
                self.stopped(s, df, d, 50)
                shutil.copy(os.path.join(d, "state.json"), os.path.join(d, "older.json"))
                run = quiet(Runner, s, bars=CsvBars(df), run_dir=d)
                for _ in range(150):
                    run.step()
                run._abandon()
                damage(d)
                said, n = self.restart(s, df, d)
                self.assertEqual(n, 200)
                self.assertIn(f"200 steps run again; from the first bar, because {why}", said)
                self.assertSameRecord(whole, d, (name, why))

    @unsynced()
    def test_one_that_cannot_be_written(self):
        """An older one is kept, and the steps after it are run again; the run itself goes on."""
        real, n = os.replace, [0]

        def busy(src, dst):
            n[0] += 1
            if n[0] > 140 and dst.endswith("state.json"):
                raise PermissionError(13, "in use")
            return real(src, dst)
        for name, s, df in self.programs():
            whole, d = self.dir(), self.dir()
            self.go(s, df, whole)
            n[0] = 0
            with mock.patch.object(state_module.os, "replace", busy):
                self.stopped(s, df, d, 180)
            said, given = self.restart(s, df, d)
            self.assertIn(f"{given} steps run again", said)
            self.assertNotIn("from the first bar", said)
            self.assertTrue(35 < given < 45, given)
            self.assertSameRecord(whole, d)

    def test_a_digit_edited_in_a_day_that_is_not_finished(self):
        """In an input that changes nothing the strategy gives, so no comparison of the outputs can tell."""
        d = self.dir()
        df = bars(60)
        self.stopped(cross, df, d, 40)
        path = os.path.join(d, "bars", "2024-01-01.csv")
        text = open_bytes(path).decode().splitlines(keepends=True)
        cell = text[12].split(",")
        cell[3] = repr(float(cell[3]) + 0.001)  # the high: this strategy has a stop below only
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("".join([*text[:12], ",".join(cell), *text[13:]]))
        for what in (lambda: self.go(cross, df, d), lambda: replay(d, cross)):
            with self.assertRaisesRegex(DataError, "changed after the run wrote it"):
                what()
        with mock.patch.object(state_module, "check_bars", lambda d: None):  # what it would come to
            self.assertEqual(replay(d, cross).steps, 40)

    @unsynced()
    def test_one_from_the_other_engine(self):
        """The engine's part of the state is the same from both (0006, §10)."""
        if len(ENGINES) < 2:
            self.skipTest("the Rust engine isn't built")
        for name, s, df in self.programs() + [(n, s, df) for n, s, df in feature_cases()[::3]]:
            a, b = self.dir(), self.dir()
            self.go(s, df, a, engine="python")
            self.go(s, df, b, engine="rust")
            self.assertEqual(open_bytes(os.path.join(a, "state.json")), open_bytes(os.path.join(b, "state.json")), name)

    def test_the_books_own_objects_come_back(self):
        x = {"a": (1.5, float("inf"), -0.0, None, True), "b": [{"n": np.int64(3), "s": "é"}], 7: {}}
        y = state_module._object(json.loads(json.dumps(state_module._plain(x))))
        self.assertEqual(repr(y), repr({"a": (1.5, float("inf"), -0.0, None, True), "b": [{"n": 3, "s": "é"}], 7: {}}))
        with self.assertRaisesRegex(TypeError, "can't hold a set"):
            state_module._plain({1, 2})


class ARealKill(_CommandLine):
    def test_a_process_killed_while_it_runs(self):
        bars(3000).to_csv(self.bars, index_label="t")
        whole, d = self.dir(), self.dir()
        env = {**os.environ, "PYTHONPATH": PYTHON}
        command = [sys.executable, "-m", "weir", "run", self.file, "--bars", self.bars, "--bar", "15min", "--run"]
        self.assertEqual(self.weir("run", self.file, "--bars", self.bars, "--bar", "15min", "--run", whole)[0], 0)
        kills = 0
        for days in (2, 6, 12):
            p = subprocess.Popen([*command, d], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            deadline = time.monotonic() + 60
            while p.poll() is None and time.monotonic() < deadline:
                folder = os.path.join(d, "bars")
                if os.path.isdir(folder) and len(os.listdir(folder)) > days:
                    p.kill()
                    kills += 1
                    break
                time.sleep(0.002)
            p.communicate()
        self.assertGreater(kills, 0)
        r = subprocess.run([*command, d], env=env, capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stderr), (0, ""))
        for k, v in record(whole).items():
            self.assertEqual(v, record(d)[k], k)


# the inherited tests of the command line run in tests/test_paper_run.py
for _name in [n for n in dir(_CommandLine) if n.startswith("test_")]:
    setattr(ARealKill, _name, None)


class DailyBatches(Restarts):
    def batches(self, df):
        t = df.index.get_level_values(0) if isinstance(df.index, pd.MultiIndex) else df.index
        day = t.floor("D")
        return [df[day == x] for x in day.unique()]

    @unsynced()
    def test_a_session_per_start_is_one_run(self):
        for name, s, df in random_cases()[:3] + panel_cases()[::5] + feature_cases()[::4]:
            universe = None if not isinstance(df.index, pd.MultiIndex) else sorted(set(df.index.get_level_values(1)))
            with self.subTest(name=name):
                whole, d = self.dir(), self.dir()
                self.go(s, df, whole)
                parts = self.batches(df)
                self.assertGreater(len(parts), 1)
                for i, part in enumerate(parts):
                    if i == 0 and universe is not None and set(part.index.get_level_values(1)) != set(universe):
                        part = pd.concat(parts[:2])  # a new run knows its instruments from its first bars
                        if set(part.index.get_level_values(1)) != set(universe):
                            part = df
                    run = self.go(s, part, d)
                self.assertEqual([bits(x) for x in run.equity], [bits(x) for x in quiet(s.backtest, df).equity])
                a, b = record(whole), record(d)
                # the last step of a batch is closed by its end, and in one run by the next day's first bar
                a.pop("closes.csv"), b.pop("closes.csv")
                for r in a["days"] + b["days"]:
                    r.pop("closes_bytes"), r.pop("sha256_closes")
                self.assertEqual(a, b)
                quiet(replay, d, s)

    def test_a_growing_file(self):
        """The same file with more in it each time, cut inside days too."""
        df = bars(250)
        whole, d = self.dir(), self.dir()
        self.go(cross, df, whole)
        for n in (30, 30, 70, 96, 97, 200, 250, 250):
            run = self.go(cross, df.iloc[:n], d)
            self.assertEqual(len(run.equity), n)
            self.assertEqual(replay(d, cross).steps, n)
        self.assertSameRecord(whole, d)
        rows = [r["day"] for r in cells(os.path.join(d, "days.csv"))]
        self.assertEqual(rows, ["2024-01-01"] * 3 + ["2024-01-02"] * 2 + ["2024-01-03"] * 2)
        self.assertEqual(self.events(run).count("restart"), 7)
        self.assertEqual(self.events(run).count("repeated"), 0)

    def test_two_rows_for_a_day_need_a_restart(self):
        d = self.dir()
        self.go(cross, bars(50), d)
        path = os.path.join(d, "days.csv")
        with open(path, encoding="utf-8") as f:
            last = f.read().splitlines()[-1]
        with open(path, "a", encoding="utf-8", newline="") as f:
            f.write(last + "\n")
        for what in (lambda: replay(d, cross), lambda: self.go(cross, bars(60), d)):
            with self.assertRaisesRegex(DataError, "is there twice"):
                what()


class GivenAgain(Restarts):
    def test_missed_and_revised_bars(self):
        df = bars(20)
        d = self.dir()
        self.go(cross, df.drop(df.index[[5, 11]]).iloc[:15], d)
        again = df.copy()
        again.iloc[7, 3] += 0.01
        with self.assertWarnsRegex(weir.WeirWarning, "W0903"):
            Runner(cross, bars=CsvBars(again), run_dir=d).until_end()
        t = us(df.index)
        late = [int(r["t"]) for r in cells(os.path.join(d, "closes.csv")) if r["kind"] == "late"]
        self.assertEqual(late, [t[5], t[11]])
        noted = [(e["event"], int(e["t"])) for e in cells(os.path.join(d, "events.csv")) if e["t"]]
        self.assertEqual(noted, [("revised", t[7])])
        self.go(cross, again, d)  # and each is said once
        self.assertEqual([r for r in cells(os.path.join(d, "closes.csv")) if r["kind"] == "late"], cells(
            os.path.join(d, "closes.csv")))
        self.assertEqual(len(cells(os.path.join(d, "closes.csv"))), 2)
        self.assertEqual([e["event"] for e in cells(os.path.join(d, "events.csv")) if e["t"]], ["revised"])
        self.assertEqual(replay(d, cross).steps, 18)

    def test_a_repeated_bar_of_the_open_cross_section(self):
        """Repeated before its step closed, then the run died: the first is used again and the second is skipped."""
        row = dict(open=1.0, high=1.0, low=1.0, close=1.0)
        rows = [("A", 0, 0), ("B", 0, 1), ("A", 1, 0), ("A", 1, 1), ("B", 1, 2), ("A", 2, 0), ("B", 2, 1)]
        df = pd.DataFrame([dict(t=T0 + i * MIN, instrument=inst, arrived=T0 + (i + 1) * MIN + s * 1_000_000, **row)
                           for inst, i, s in rows])
        whole, d = self.dir(), self.dir()
        run = self.go(pair, df, whole, bar="1min")
        self.assertEqual(self.events(run).count("repeated"), 1)
        run = quiet(Runner, pair, bars=CsvBars(df), run_dir=d, bar="1min")
        run.step()
        with mock.patch.object(run._journal.bars, "write", side_effect=Killed), self.assertRaises(Killed):
            run.step()
        self.assertEqual([e["event"] for e in cells(os.path.join(d, "events.csv"))], ["start", "repeated"])
        self.go(pair, df, d)
        self.assertSameRecord(whole, d)


class CannotContinue(Restarts):
    def test_other_settings(self):
        df = bars(40)
        d = self.dir()
        self.go(cross, df, d, bar="15min", instrument="EURUSD", engine="python", clock_tolerance="1s")
        before = record(d)
        for kw, what in ((dict(bar="5min"), "`bar`"), (dict(instrument="GBPUSD"), "instrument"),
                         (dict(clock_tolerance="2s"), "`clock_tolerance`"), (dict(engine="rust"), "`engine`")):
            if kw != dict(engine="rust") or "rust" in ENGINES:
                with self.assertRaisesRegex(Refused, what):
                    self.go(cross, df, d, **kw)
        with self.assertRaisesRegex(Refused, "time zone"):
            Runner(cross, bars=CsvBars(df, tz="America/New_York"), run_dir=d)
        with self.assertRaisesRegex(Refused, "name their instrument"):
            self.go(cross, df.assign(instrument="EURUSD"), d)
        with self.assertRaisesRegex(Refused, "time column"):
            Runner(cross, bars=CsvBars(df.assign(other=df.index), time="other"), run_dir=d)
        self.assertEqual(record(d), before)
        run = self.go(cross, bars(60), d)  # and none of them need be said again
        self.assertEqual((run.bar_us, run.name, run.engine, run.tolerance), (QUARTER, "EURUSD", "python", 1_000_000))
        self.assertEqual(replay(d, cross).steps, 60)

    def test_other_instruments(self):
        data = two(bars(10))
        d = self.dir()
        self.go(pair, data[data["t"] < us(bars(10).index)[6]], d, bar="15min", deadline="5s")
        with self.assertRaisesRegex(Refused, "`C`, which the run"):
            self.go(pair, data.replace({"instrument": {"B": "C"}}), d)
        with self.assertRaisesRegex(Refused, "`deadline`"):
            self.go(pair, data, d, deadline="6s")
        run = self.go(pair, data[data["instrument"] == "A"], d)  # one that has no bars today is absent
        self.assertEqual(len(run.equity), 10)
        self.assertEqual(run.universe, ["A", "B"])

    def test_a_refused_bar(self):
        @strategy(size=units(1))
        def ticked(open: Price(tick=0.25), high: Price(tick=0.25), low: Price(tick=0.25),
                   close: Price(tick=0.25)) -> Orders:
            return Orders(entry=weir.where(close > open, 1.0, -1.0))

        df = pd.DataFrame({k: [1.0, 1.25, 1.5, 1.3, 1.5, 1.25] for k in ("open", "high", "low", "close")},
                          index=bars(6).index)
        for kill in (False, True):  # before it could say that the bar was refused
            d = self.dir()
            if kill:
                with mock.patch.object(Runner, "_refuse", side_effect=Killed), self.assertRaises(Killed):
                    self.go(ticked, df, d)
                self.assertEqual(self.waiting(d), [])
            with self.assertRaisesRegex(DataError, "refused the bar"):
                self.go(ticked, df, d)
            self.assertEqual(len(self.waiting(d)), 1)
            self.assertEqual(cells(os.path.join(d, "events.csv"))[-1]["event"], "stop")
            with self.assertRaisesRegex(Refused, "skip_refused"):
                self.go(ticked, df, d)
            self.assertEqual(len(replay(d, ticked).refused), 1)
            run = self.go(ticked, df, d, skip_refused=True)
            self.assertEqual(len(run.equity), 5)
            self.assertEqual([bits(x) for x in run.equity], [
                bits(x) for x in ticked.backtest(df.drop(df.index[3])).equity])
            r = replay(d, ticked)
            self.assertEqual((r.steps, len(r.refused)), (5, 1))
            self.assertEqual(len(self.go(ticked, df, d).equity), 5)  # said once

    def waiting(self, d):
        return [e for e in cells(os.path.join(d, "events.csv")) if e["event"] == "refused"]

    def test_files_taken_away(self):
        for name in ("trades.csv", "fills.csv", "closes.csv", "events.csv", "days.csv"):
            d = self.dir()
            self.go(pair, two(bars(30)), d)
            os.remove(os.path.join(d, ".gitignore"))  # the user's to take away
            self.assertEqual(self.go(pair, two(bars(30)), d).continued, True)
            os.remove(os.path.join(d, name))
            with self.subTest(name=name), self.assertRaisesRegex(DataError, f"{name} is missing"):
                self.go(pair, two(bars(30)), d)

    def test_a_cross_section_cut_by_hand(self):
        d = self.dir()
        run = quiet(Runner, pair, bars=CsvBars(two(bars(30))), run_dir=d)
        for _ in range(20):
            run.step()
        run._abandon()
        path = os.path.join(d, "bars", "2024-01-01.csv")
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read().splitlines(keepends=True)
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("".join(text[:-1]))  # B's bar of the last step
        for start in ((), ("state.json",)):
            for name in start:
                with contextlib.suppress(FileNotFoundError):
                    os.remove(os.path.join(d, name))
            with self.assertRaises((DataError, ParityError)):
                self.go(pair, two(bars(30)), d)

    def test_a_disk_that_cannot_be_written(self):
        d = self.dir()
        self.go(cross, bars(20), d)

        def locked(path, *args, **kw):
            if str(path).endswith(".lock"):
                raise PermissionError(30, "Read-only file system")
            return open(path, *args, **kw)
        with mock.patch.object(journal_module, "open", locked, create=True):
            with self.assertRaisesRegex(WriteError, "Read-only"):
                self.go(cross, bars(30), d)
            self.assertEqual(replay(d, cross).steps, 20)  # which can be read all the same

    def test_a_difference_the_run_found(self):
        d = self.dir()
        real = Runner._as_booked

        def off(run, step):
            steps, equity, cash = real(run, step)
            return steps, equity + 1.0, cash
        with mock.patch.object(Runner, "_as_booked", off), self.assertRaises(ParityError):
            self.go(cross, bars(20), d)
        with self.assertRaisesRegex(ParityError, "can't be continued"):
            self.go(cross, bars(30), d)

    def test_another_version_that_gives_other_numbers(self):
        d = self.dir()
        self.go(cross, bars(20), d)
        real = Runner._as_booked

        def off(run, step):
            steps, equity, cash = real(run, step)
            return steps, equity + 1.0, cash
        for version, says in ((weir.__version__, False), ("9.9.9", True)):
            with contextlib.suppress(FileNotFoundError):
                os.remove(os.path.join(d, "state.json"))  # the same version goes on from its snapshot
            with mock.patch.object(Runner, "_as_booked", off), mock.patch.object(weir, "__version__", version), \
                    self.assertRaises(ParityError) as e:
                self.go(cross, bars(30), d)
            self.assertEqual("this is Weir 9.9.9" in str(e.exception), says)
        with mock.patch.object(weir, "__version__", "9.9.9"):  # one that gives the same goes on, and is recorded
            self.assertEqual(len(self.go(cross, bars(30), d).equity), 30)
        self.assertIn("Weir 9.9.9", [e for e in cells(os.path.join(d, "events.csv")) if e["event"] == "restart"][-1][
            "detail"])

    def test_files_changed_since(self):
        def damage(d, name, change):
            path = os.path.join(d, *name.split("/"))
            with open(path, encoding="utf-8", newline="") as f:
                text = f.read()
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(change(text))
        lines = lambda f: lambda text: "".join(f(text.splitlines(keepends=True)))  # noqa: E731
        for name, change, why in (
                ("bars/2024-01-01.csv", lines(lambda x: x[:-1]), "changed after its day"),
                ("steps/2024-01-02.csv", lines(lambda x: x[:1] + x[2:]), "steps of 2024-01-02"),
                ("outputs/2024-01-02.csv", lines(lambda x: x[:-3]), "outputs of 2024-01-02"),
                ("trades.csv", lines(lambda x: x[:4] + x[5:]), "trades of"),
                ("fills.csv", lines(lambda x: x[:-4]), "fills of"),
                ("days.csv", lines(lambda x: x[:1]), "lost a day"),
                ("closes.csv", lambda text: text + "x,late\n", "cells")):
            d = self.dir()
            run = quiet(Runner, cross, bars=CsvBars(bars(200)), run_dir=d)
            for _ in range(200 - 6):
                run.step()
            run._abandon()
            if name == "days.csv":
                self.assertEqual(len(cells(os.path.join(d, name))), 2)
            else:
                name = name.replace("2024-01-02", "2024-01-03") if name[0] in "so" else name
                why = why.replace("2024-01-02", "2024-01-03")
            damage(d, name, change)
            with self.subTest(name=name), self.assertRaisesRegex((DataError, ParityError), why):
                self.go(cross, bars(200), d)
            journal_module.Lock(d).release()  # it isn't left locked


class NotFinishedYet(Restarts):
    """A bar whose end is still to come, or whose line is, isn't used; the next start takes it as it ends up."""

    def at(self, us_):
        return mock.patch.object(runner_module, "_clock_us", lambda: int(us_))

    def test_a_bar_still_being_made(self):
        for s, df in ((cross, bars(40)), (pair, two(bars(40)).drop(columns="arrived")),
                      (tilt, two(bars(40)).drop(columns="arrived"))):
            t = us(bars(40).index)
            whole, d = self.dir(), self.dir()
            self.go(s, df, whole, bar="15min")
            now = t[30] + QUARTER - 1  # the 31st bar ends in a moment
            early = df[(df["t"] if "t" in df else t) <= t[30]].copy()
            last = (early["t"] == t[30]).to_numpy() if "t" in early else np.arange(len(early)) == 30
            early.loc[last, "close"] = early["low"][last]  # its price so far
            with self.at(now):
                run = self.go(s, early, d, bar="15min")
            self.assertEqual(len(run.equity), 30)
            self.assertIn("not used yet", run.left_out[0])
            self.assertIn("unfinished", self.events(run))
            with self.at(now + 1):  # it has ended, to the microsecond
                self.assertEqual(len(self.go(s, df.iloc[:len(early)], self.dir(), bar="15min").equity), 31)
            run = self.go(s, df, d, bar="15min")
            self.assertEqual((run.left_out, self.events(run).count("revised")), ([], 0))
            a, b = record(whole), record(d)
            for x in (a, b):
                x.pop("events"), x.pop("closes.csv")
                for r in x["days"]:
                    r.pop("closes_bytes"), r.pop("sha256_closes")
            self.assertEqual(a, b)
            self.assertEqual([bits(x) for x in run.equity], [bits(x) for x in quiet(s.backtest, self.indexed(df)).equity])

    def indexed(self, df):
        if "t" not in df:
            return df
        return df.assign(t=pd.to_datetime(df["t"], unit="us", utc=True)).set_index(["t", "instrument"])

    def test_without_a_bar_length_one_that_has_not_begun(self):
        with self.at(us(bars(10).index)[7] - 1):
            self.assertEqual(len(self.go(cross, bars(10), self.dir()).equity), 7)

    def test_half_a_last_line(self):
        df = bars(20)
        path, d = os.path.join(self.tmp, "bars.csv"), self.dir()
        text = df.to_csv(index_label="t", lineterminator="\n")
        want = self.go(cross, df, self.dir())
        for cut, n in ((1, 19), (2, 19), (len(text.splitlines()[-1]) + 1, 19)):
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(text[:-cut])
            run = quiet(lambda: Runner(cross, bars=path, run_dir=d).until_end())
            self.assertEqual((len(run.equity), len(run.left_out)), (n, cut < 10))
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        run = quiet(lambda: Runner(cross, bars=path, run_dir=d).until_end())
        self.assertEqual([bits(x) for x in run.equity], [bits(x) for x in want.equity])
        for ending in ("\r\n", "\r"):  # and every kind of line ending is one
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(text.replace("\n", ending))
            self.assertEqual(len(quiet(lambda: Runner(cross, bars=path, run_dir=self.dir()).until_end()).equity), 20)

    def layouts(self):
        """A file of two instruments' bars, by the order of its rows and columns: ``(name, frame, options)``."""
        df = two(bars(14), late=(6, 11))
        plain = df.drop(columns="arrived")
        yield "by time", plain, {}
        yield "the time last", plain[[c for c in plain if c != "t"] + ["t"]], {}
        yield "by instrument", plain.sort_values(["instrument", "t"], kind="stable"), {}
        yield "newest first", plain.iloc[::-1], {}
        yield "as they arrived", df.sort_values("arrived", kind="stable"), {"deadline": "5s"}
        yield "arrived last", df[[c for c in df if c != "arrived"] + ["arrived"]].sort_values(
            "arrived", kind="stable"), {"deadline": "5s"}

    def unlike(self, s, df, kw, cuts=None) -> list:
        """Where a file can be cut in a line so that the run, given the whole file later, isn't the uninterrupted one."""
        path, begun, whole = os.path.join(self.tmp, "cut.csv"), self.dir(), self.dir()
        kw = dict(bar="15min", universe=["A", "B"], **kw)
        first = df[df["t"] < df["t"].min() + 3 * QUARTER]
        text, out = df.to_csv(index=False, lineterminator="\n"), []
        with unsynced():
            self.go(s, df, whole, **kw)
            self.go(s, first, begun, **kw)
            want = record(whole)
            size, last = len(text), len(text.splitlines()[-1]) + 1
            for at in cuts or [*range(size - last + 1, size, 3), size - 1, size - 2 * last + 9]:
                if text[at - 1] == "\n":
                    continue
                d = self.dir()
                shutil.copytree(begun, d)
                with open(path, "w", encoding="utf-8", newline="") as f:
                    f.write(text[:at])
                run = self.go(s, path, d, **kw)
                self.assertRegex(run.left_out[0], r"No step from \S+ on is taken without it, so that its bar isn't late")
                self.go(s, df, d, **kw)
                got = record(d)
                got["events"] = [e for e in got["events"] if e[1] != "unfinished"]
                for x in got["days"], want["days"]:  # a stop counts the late bars before it in a row of its own
                    x[-1].pop("late", None)
                if got != want:
                    out.append((at, [k for k in want if want[k] != got[k]]))
        return out

    def test_half_a_last_line_of_several_instruments(self):
        """Its step waits for it, wherever the line is cut and whatever the file's order: the others' bars don't close
        it, so that its own isn't late."""
        for s in (pair, tilt):
            for name, df, kw in self.layouts():
                with self.subTest(program=s.name, file=name):
                    self.assertEqual(self.unlike(s, df, kw), [])

    def test_the_others_closing_its_step(self):
        """The bug this was: planted again, it is seen."""
        name, df, kw = next(self.layouts())
        real = Runner._flush

        def flush(run):
            with mock.patch.object(run.source, "torn", ""):
                return real(run)
        with mock.patch.object(CsvBars, "_before_torn", lambda self, keep, alone, whole: keep), \
                mock.patch.object(Runner, "_flush", flush), \
                mock.patch.object(NotFinishedYet, "assertRegex", lambda *a: None):
            self.assertTrue(self.unlike(pair, df, kw))

    def test_a_step_that_waits_is_said(self):
        df = two(bars(8)).drop(columns="arrived")
        path, d = os.path.join(self.tmp, "bars.csv"), self.dir()
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(df.to_csv(index=False, lineterminator="\n")[:-1])
        run = self.go(pair, path, d, bar="15min")
        self.assertEqual((len(run.equity), run.unfinished[1]), (7, ["B"]))
        self.assertEqual(run.left_out, [
            "the file's last line, which has no line ending, so it may be half written. No step from "
            "2024-01-01T01:45:00.000000Z on is taken without it, so that its bar isn't late. It isn't lost: the next "
            "start takes it once it has one. If the file is finished, add a line break at its end"])

    def test_a_daily_bar_whose_day_may_have_25_hours(self):
        """1 November 2026 in New York, by offsets alone: its day ends an hour later than 24 hours tell."""
        rows = ["2026-10-30T00:00:00-04:00", "2026-10-31T00:00:00-04:00", "2026-11-01T00:00:00-04:00"]
        path = os.path.join(self.tmp, "daily.csv")
        with open(path, "w", encoding="utf-8") as f:
            f.write("t,open,high,low,close\n" + "".join(f"{t},1.0,1.5,0.5,1.25\n" for t in rows))
        end = int(pd.Timestamp("2026-11-02T00:00:00-05:00").value // 1000)
        for tz in (None, "America/New_York"):
            for now, n in ((end - 1, 2), (end, 3)):
                with self.at(now):
                    run = quiet(lambda: Runner(cross, bars=CsvBars(path, tz=tz), run_dir=self.dir(),
                                               bar="1d").until_end())
                self.assertEqual((len(run.equity), len(run.left_out)), (n, 3 - n), (tz, now))
                if n == 2:
                    self.assertEqual("`--tz`" in run.left_out[0], tz is None)


class SkipRefused(Restarts):
    def test_a_price_off_the_grid_in_a_panel(self):
        cent = Price(tick=0.25)

        def rules(open: cent, high: cent, low: cent, close: cent) -> Orders:
            return Orders(entry=weir.where(close > weir.lag(close, 1), 1.0, -1.0))
        rules.__annotations__ = {**dict.fromkeys(("open", "high", "low", "close"), cent), "return": Orders}

        def weights(open, close):
            return Weights(weir.where(close > weir.lag(close, 1), 0.4, 0.0))
        weights.__annotations__ = {"open": cent, "close": cent, "return": Weights}
        rng = np.random.default_rng(3)
        rows = []
        for i in range(12):
            for inst in "AB":
                x = 20.0 + int(rng.integers(-3, 4)) * 0.25
                rows.append(dict(t=T0 + i * QUARTER, instrument=inst, open=x, high=x, low=x, close=x))
        good = pd.DataFrame(rows)
        bad = good.copy()
        bad.loc[[9, 14], ["high", "close"]] = 20.13  # B on row 4, A on row 7
        for s in (strategy(size=units(1), sleeves=2, name="rules")(rules), portfolio(name="weights")(weights)):
            d = self.dir()
            for n in (1, 2):
                for _ in range(2):  # without the word for it, it is tried again and stops again
                    with self.assertRaisesRegex(DataError, "--skip-refused"):
                        self.go(s, bad, d, skip_refused=n == 2 and _ == 0)
                self.assertEqual(len(quiet(replay, d, s).rejected), n)
            run = self.go(s, bad, d, skip_refused=True)
            index = pd.MultiIndex.from_arrays([pd.to_datetime(good["t"], unit="us", utc=True), good["instrument"]])
            want = quiet(s.backtest, good.drop(columns=["t", "instrument"]).set_axis(index).drop(index[[9, 14]]))
            self.assertEqual([bits(x) for x in run.equity], [bits(x) for x in want.equity])
            r = quiet(replay, d, s)
            self.assertEqual([(t[11:16], inst) for t, inst, _ in r.rejected], [("01:00", "B"), ("01:45", "A")])
            self.assertIn("not used: the bar of B at 2024-01-01T01:00", str(r))
            self.assertEqual(len(self.go(s, bad, d).equity), 12)  # said once

    def test_one_put_right_in_the_data(self):
        df = bars(10)
        bad = two(df).drop(columns="arrived").assign(_delist=0.0)
        bad.loc[8, "_delist"] = 0.5
        d = self.dir()
        with self.assertRaisesRegex(DataError, "_delist"):
            self.go(pair, bad, d)
        self.go(pair, bad.assign(_delist=0.0), d)
        self.assertEqual(quiet(replay, d, pair).rejected, [])
        # one instrument: the same, for a bar that didn't reach the record
        df, d = bars(10), self.dir()
        bad = df.set_axis([*df.index[:6], df.index[6] - pd.Timedelta("5min"), *df.index[7:]])
        with self.assertRaisesRegex(DataError, "Put the bar right in the data, or go on without it"):
            self.go(cross, bad, d, bar="15min")
        self.assertEqual(len(self.go(cross, df, d).equity), 10)

    def test_one_that_is_in_the_record(self):
        """The strategy itself refused it: another bar in the data doesn't change what the run was given."""
        cent = Price(tick=0.25)

        def rules(open: cent, high: cent, low: cent, close: cent) -> Orders:
            return Orders(entry=weir.where(close > weir.lag(close, 1), 1.0, -1.0))
        rules.__annotations__ = {**dict.fromkeys(("open", "high", "low", "close"), cent), "return": Orders}
        s = strategy(size=units(1), name="rules")(rules)
        x = 20.0 + np.arange(8) % 3 * 0.25
        good = pd.DataFrame({"open": x, "high": x, "low": x, "close": x}, index=bars(8).index)
        bad, d = good.copy(), self.dir()
        bad.iloc[5, 1] = 20.63
        with self.assertRaisesRegex(DataError, "the strategy refused the bar") as e:
            self.go(s, bad, d)
        self.assertNotIn("right in the data", str(e.exception))
        with self.assertRaisesRegex(Refused, "--skip-refused"):
            self.go(s, good, d)
        self.assertEqual(len(self.go(s, good, d, skip_refused=True).equity), 7)


class Phase1Directories(Restarts):
    """``tests/fixtures/paper_run_format1``: directories that phase 1's own code wrote (commit e0b1b0f), without their
    ``.gitignore``."""

    def test_they_replay_and_are_not_continued(self):
        for name, s, steps, uncommitted in (("finished", cross, 24, []), ("killed", pair, 9, ["2024-01-02"])):
            d = self.dir()
            shutil.copytree(os.path.join(HERE, "fixtures", "paper_run_format1", name), d)
            for engine in ENGINES:
                r = replay(d, s, engine=engine)
                self.assertEqual((r.steps, r.uncommitted), (steps, uncommitted))
            with self.assertRaisesRegex(Refused, "replayed but not continued"):
                self.go(s, short_days(24), d)
            path = os.path.join(d, "steps", "2024-01-01.csv")
            with open(path, "a", encoding="utf-8", newline="") as f:
                f.write("x\n")
            with self.assertRaisesRegex(DataError, "changed after its day"):
                replay(d, s)


class FromAShell(_CommandLine):
    def test_the_same_command_continues(self):
        d = self.dir()
        part = os.path.join(self.tmp, "part.csv")
        bars(100).to_csv(part, index_label="t")
        code, out, err = self.weir("run", self.file, "--bars", part, "--bar", "15min", "--run", d)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out.splitlines()[0], f"new run of cross in {d}")
        res = cross.backtest(bars(100))
        code, out, err = self.weir("run", self.file, "--bars", self.bars, "--bar", "15min", "--run", d)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out.splitlines()[0], f"continuing the run of cross in {d}: 100 steps so far, the last bar at "
                         f"2024-01-02 00:45:00 UTC, {len(res.trades)} closed trades, equity {res.equity.iloc[-1]:,.2f}")
        self.assertIn("cross: 150 steps (50 new)", out)

    def test_by_its_directory(self):
        d = self.dir()
        with open(self.bars, encoding="utf-8") as f:
            full = f.read()
        with open(self.bars, "w", encoding="utf-8") as f:
            f.write("".join(full.splitlines(keepends=True)[:61]))
        self.assertEqual(self.weir("run", self.file, "--bars", self.bars, "--bar", "15min", "--run", d)[0], 0)
        with open(self.bars, "w", encoding="utf-8") as f:
            f.write(full)
        code, out, err = self.weir("run", d)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("cross: 150 steps (90 new)", out)
        self.assertEqual(self.weir("replay", d)[0], 0)
        for args in (("run", d, "--run", d), ("run", self.file), ("run", self.file, "--run", d), ("run", self.tmp)):
            self.assertIn(self.weir(*args)[0], (4, 5))
        code, _, err = self.weir("run", d, "--bar", "5min")
        self.assertEqual(code, 5)
        os.remove(self.file)
        self.assertEqual(self.weir("run", d)[0], 4)


    def test_by_its_directory_before_the_first_bar(self):
        """What it was started with isn't guessed from what there is."""
        d = self.dir()
        real = journal_module._File.__init__

        def dies(file, path, *args, **kw):
            if path.endswith("trades.csv"):
                raise Killed
            return real(file, path, *args, **kw)
        with mock.patch.object(journal_module._File, "__init__", dies), self.assertRaises(Killed):
            self.weir("run", self.file, "--bars", self.bars, "--bar", "15min", "--instrument", "EURUSD", "--run", d)
        code, _, err = self.weir("run", d)
        self.assertEqual(code, 5)
        self.assertIn("no run has begun", err)
        code, out, _ = self.weir("run", self.file, "--bars", self.bars, "--bar", "15min", "--run", d)
        self.assertEqual((code, out.splitlines()[0]), (0, f"new run of cross in {d}"))


    def test_it_says_what_it_left_out(self):
        text = open_bytes(self.bars)
        for ending in (b"\n", b"\r\n"):  # Windows' has two characters, and either alone would end the line
            with open(self.bars, "wb") as f:
                f.write(text.rstrip(b"\r\n").replace(b"\r\n", b"\n").replace(b"\n", ending))
            code, out, err = self.weir("run", self.file, "--bars", self.bars, "--bar", "15min", "--run", self.dir())
            self.assertEqual((code, err), (0, ""))
            self.assertRegex(out, "left out: the file's last line, which has no line ending")
            self.assertIn("cross: 149 steps", out)


class PlantedBugs(Restarts):
    """Each bug is planted, must be caught, and is reverted when the patch ends."""

    def differs(self, s, data, n, part=1.0, **kw):
        """Whether a run killed at write ``n`` and continued differs from the whole one, or fails."""
        whole, d = self.dir(), self.dir()
        self.go(s, data, whole, **kw)
        with killed_at(n, part), contextlib.suppress(Killed):
            self.go(s, data, d, **kw)
        try:
            self.go(s, data, d, **kw)
        except (ParityError, DataError):
            return True
        return record(whole) != record(d)

    def some(self, s, data, **kw):
        with unsynced():
            return [self.differs(s, data, n, part, **kw) for n in range(8, 40) for part in (0.6, 1.0)]

    def test_half_a_cross_section_taken_for_a_whole_one(self):
        data, kw = two(short_days(6)), dict(bar="15min", deadline="5s")
        self.assertFalse(any(self.some(tilt, data, **kw)))
        with mock.patch.object(Runner, "_unclosed", lambda self: 0):
            self.assertTrue(any(self.some(tilt, data, **kw)))

    def test_an_unfinished_line_kept(self):
        def keep(file, size):
            file.f = open(file.path, "a", encoding="utf-8", newline="")
            with open(file.path, "rb") as f:
                data = f.read()
            file.sha, file.bytes = journal_module.hashlib.sha256(data), len(data)
        with mock.patch.object(journal_module._File, "_keep", keep):
            self.assertTrue(any(self.some(cross, short_days(6))))
        self.assertFalse(any(self.some(cross, short_days(6))))

    def test_the_last_step_not_finished(self):
        with mock.patch.object(Runner, "_complete", lambda self, file, day, want, whole: None):
            self.assertTrue(any(self.some(cross, short_days(6))))

    def test_the_book_started_anew(self):
        """The ids of the orders working at the restart would change."""
        real = Runner._run_again

        def forget(self, *args):
            out = real(self, *args)
            self._book = runner_module.Book(self.strategy, self.fingerprint, self.broker)
            return out
        with mock.patch.object(Runner, "_run_again", forget):
            self.assertTrue(any(self.some(cross, short_days(6))))

    def test_the_snapshot_written_before_the_step(self):
        """Then a crash between them would lose the step: it is ahead of the outputs, and isn't used."""
        real = Runner._booked

        def early(self, t, rows, booked):
            state_module.write_step(self.run_dir, t, self.live, self.single,
                                    (journal_module.day_of(t), *self._journal.bars.mark()))
            return real(self, t, rows, booked)
        with mock.patch.object(Runner, "_booked", early):
            self.assertFalse(any(self.some(cross, short_days(6))))
            with mock.patch.object(Runner, "_snapshot", lambda run, days: (s := state_module.read(
                    run.run_dir, run.strategy, run.fingerprint, run.engine, run.single), {
                        d: ({}, run._written(d, {}, s.t)) for d in days if d >= s.day})):
                self.assertTrue(any(self.some(cross, short_days(6))))

    def test_the_orders_of_the_snapshot_forgotten(self):
        real = state_module.read

        def forget(*args):
            s = real(*args)
            s.book = runner_module.Book(s.book.program, s.book.fp)
            return s
        with mock.patch.object(state_module, "read", forget):
            d = self.dir()
            with self.assertRaises((ParityError, DataError)):
                for n in range(100, 200, 7):
                    self.go(cross, bars(n), d)

    def test_bars_given_again_used_again(self):
        with mock.patch.object(Runner, "_skipped", lambda self, b, values: False):
            self.assertTrue(any(self.some(cross, short_days(6))))


for _name in [n for n in dir(_CommandLine) if n.startswith("test_")]:
    setattr(FromAShell, _name, None)
del _CommandLine

if __name__ == "__main__":
    unittest.main()
