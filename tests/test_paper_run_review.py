"""The paper runner (design 0034, phase 1): what its review found (LUC-167).

A replay that must not pass (a run that failed its own check, a refusal that wasn't one), order ids when capacity or
a missing borrow rate cuts a reversal, daily bars on a day of 23 or 25 hours, values the backtest refuses and live
takes, damaged and hand-edited files, and what the command line says when something is wrong."""

import io
import math
import os
import re
import subprocess
import sys
import tomllib
import unittest
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from test_paper_run import (MIN, PYTHON, STRATEGY, T0, CommandLine, Runs, bars, cells, cross, day_files,  # noqa: E402
                            quiet, random_cases, utc)
from weir import (Capacity, Category, Orders, Price, Ratio, Volume, Weights, portfolio, strategy, units,  # noqa: E402
                  where)
from weir.run import CsvBars, DataError, ParityError, Refused, Runner, compare, order_id, replay  # noqa: E402
from weir.run import journal as journal_module  # noqa: E402

DAY = 24 * 60 * MIN


def edit(path, change):
    with open(path, encoding="utf-8", newline="") as f:
        text = f.read()
    new = change(text)
    assert new != text, path
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(new)


class ReplayDoesNotPass(Runs):
    def test_a_run_that_failed_its_own_check(self):
        """Item 1. The failing bar was always taken for the last bar of a killed run, and left out."""
        real = Runner._as_booked

        def off(run, step):
            steps, equity, cash = real(run, step)
            return steps, equity + (1.0 if len(run._equity) == 19 else 0.0), cash
        df = bars(30).set_axis(pd.date_range("2024-01-01", periods=30, freq="1D", tz="UTC"))
        d = self.dir()
        with mock.patch.object(Runner, "_as_booked", off), self.assertRaises(ParityError):
            self.run_it(cross, df, run_dir=d)
        self.assertEqual([e["event"] for e in cells(os.path.join(d, "events.csv"))], ["start", "parity"])
        with self.assertRaisesRegex(ParityError, "2024-01-20"):
            replay(d, cross)

    def test_a_recorded_failure_is_enough(self):
        """Even when the files now agree (the bug is fixed, or the difference isn't in them)."""
        with mock.patch("weir.run.replay._same", side_effect=ParityError("planted")), self.assertRaises(ParityError):
            self.run_it(cross, bars(100), run_dir=(d := self.dir()))
        with self.assertRaisesRegex(ParityError, "found a difference itself.*planted"):
            replay(d, cross)

    def test_the_last_whole_bar_of_a_killed_run_is_checked(self):
        run = Runner(cross, bars=CsvBars(bars(50)), run_dir=self.dir())
        for _ in range(40):
            run.step()
        run._abandon()
        r = replay(run.run_dir, cross)
        self.assertEqual((r.steps, r.unchecked), (40, None))
        edit(os.path.join(run.run_dir, "outputs", "2024-01-01.csv"),
             lambda t: t[:t.rindex(",")] + ",7.0\n")
        with self.assertRaises(ParityError):
            replay(run.run_dir, cross)

    def test_a_refusal_that_was_not_one(self):
        """Item 2. The replay gives the refused bar to the strategy again."""
        for s, df in ((cross, bars(30)), (sleeved(), two(bars(30)))):
            real, n = Runner._update, [0]

            def refuse(run, t, rows):
                n[0] += 1
                if n[0] == 20:
                    raise ValueError("planted")
                return real(run, t, rows)
            d = self.dir()
            with mock.patch.object(Runner, "_update", refuse), self.assertRaises(DataError):
                self.run_it(s, df, run_dir=d)
            with self.assertRaisesRegex(ParityError, "the strategy takes that bar"):
                replay(d, s)

    def test_a_refusal_for_another_reason(self):
        run = Runner(TICKED, bars=CsvBars(ticks()), run_dir=self.dir())
        with self.assertRaises(DataError):
            run.until_end()
        for engine in ("python", weir.engine()):
            self.assertEqual(len(replay(run.run_dir, TICKED, engine=engine).refused), 1)
        edit(os.path.join(run.run_dir, "events.csv"), lambda t: t.replace("1.005", "1.006"))
        with self.assertRaisesRegex((ParityError, DataError), "refus|changed"):
            replay(run.run_dir, TICKED)


def sleeved():
    return strategy(size=units(1), sleeves=2, name="two")(cross.fn)


def two(df):
    return pd.concat([df.assign(instrument=x) for x in "AB"])


def _ticked():
    cent = Price(tick=0.01)

    def rules(open, high, low, close):
        return Orders(entry=where(close > open, 1.0, 0.0), exit=close < open)
    rules.__annotations__ = {**dict.fromkeys(("open", "high", "low", "close"), cent), "return": Orders}
    return weir.Strategy(rules, "ticked", size=units(1))


TICKED = _ticked()


def ticks():
    return pd.DataFrame({c: [1.0, 1.01, 1.02, 1.005, 1.03] for c in ("open", "high", "low", "close")},
                        index=pd.date_range("2024-01-01", periods=5, freq="1min", tz="UTC"))


# --- item 3: order ids ------------------------------------------------------------------------
class OneOrderPerBase(Runs):
    def check(self, s, df, name=""):
        """From the files alone. An entry's order is over once anything of it filled, was cut or was refused, or a
        market order's next open came: an entry listed after that is another order, with another base."""
        run = self.run_it(s, df)
        replay(run.run_dir, s)
        out = {(int(r["t"]), r["instrument"]): r for r in day_files(run.run_dir, "outputs")}
        rows, over, open_ = day_files(run.run_dir, "steps"), {}, {}
        sent = [r["id"] for r in rows if r["kind"] == "order"]
        self.assertEqual(len(sent), len(set(sent)), name)
        by = {}
        for r in rows:
            if r["kind"] != "step":
                by.setdefault((int(r["t"]), r["instrument"]), []).append(r)
        for (t, inst), o in sorted(out.items()):
            mine = by.get((t, inst), [])
            done = any(r["kind"] == "fill" and r["reason"] in ("entry", "reverse") for r in mine)
            done |= not math.isnan(float(o["entry_req"])) and float(o["entry_req"]) != 0.0
            refusals = ("borrow_refused", "stop_limit_refused", "cost_refused", "rule_refused", "margin_capped")
            done |= any(float(o.get(c, 0.0)) > 0.0 for c in refusals)
            was = open_.pop(inst, None)
            if was is not None and (done or was[1] == "market"):
                over.setdefault(inst, set()).add(was[0])
            for r in mine:
                if r["kind"] == "order" and r["reason"] == "entry":
                    base = r["id"].split(".")[0]
                    self.assertNotIn(base, over.get(inst, ()), f"{name}: {inst} at {t} lists a finished order again")
                    open_[inst] = (base, r["type"])
        return run

    def test_a_reversal_cut_by_capacity_and_asked_for_again(self):
        """The review's case: `.0` sold 10 to close, then `.1` sold 10 to open."""
        @strategy(size=units(10), capacity=Capacity(0.1))
        def flip(open: Price, high: Price, low: Price, close: Price, volume: Volume, go: Ratio) -> Orders:
            return Orders(entry=go, when_in_position="reverse")
        df = pd.DataFrame({"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.0, "go": [1.0, 0, -1, -1, 0, 0],
                           "volume": [1000.0, 1000, 100, 1000, 1000, 1000]},
                          index=pd.date_range("2024-01-01", periods=6, freq="1min", tz="UTC"))
        run = self.check(flip, df)
        fills = [r for r in day_files(run.run_dir, "steps") if r["kind"] == "fill"]
        self.assertEqual([f["reason"] for f in fills][:3], ["entry", "reverse", "entry"])
        self.assertEqual([f["id"] for f in fills][1:3], [order_id(run.fingerprint, T0 + i * MIN, "flip", "entry")
                                                          for i in (2, 3)])

    def test_random_programs_with_cuts_and_refusals(self):
        """Capacity limits, missing borrow rates and account margin over both policies and every entry type."""
        cut = 0
        for seed in range(60):
            rng = np.random.default_rng(seed)
            reverse = seed % 2 == 0
            kind = "market" if reverse else ("market", "limit", "stop")[seed % 3]
            kw = {"capacity": Capacity(0.1)} if seed % 4 < 2 else {}

            @strategy(size=units(10), name=f"cut{seed}", bar="1min", margin=weir.Margin(0.5, 0.25, 0.0)
                      if seed % 5 == 0 else None, borrow_pct=5.0, **kw)
            def rules(open: Price, high: Price, low: Price, close: Price, volume: Volume, go: Ratio, at: Price,
                      rate: Ratio) -> Orders:
                typ = {"market": "market", "limit": weir.limit(at), "stop": weir.stop(at)}[kind]
                return Orders(entry=go, entry_type=typ, borrow=rate,
                              when_in_position="reverse" if reverse else "ignore", stop=weir.from_entry(-0.02))
            n = 80
            c = 100.0 + np.cumsum(rng.integers(-8, 9, n)) / 8.0
            o = np.r_[c[:1], c[:-1]]
            df = pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.25, "low": np.minimum(o, c) - 0.25, "close": c,
                               "volume": rng.choice([0.0, 20.0, 60.0, 1000.0], n),
                               "at": c + rng.integers(-2, 3, n) / 8.0, "go": rng.choice([-1.0, 0.0, 1.0], n),
                               "rate": rng.choice([math.nan, 1.0], n)},
                              index=pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC"))
            run = self.check(rules, df, f"seed {seed}")
            out = day_files(run.run_dir, "outputs")
            cut += sum(float(r["borrow_refused"]) for r in out)
            cut += sum(abs(float(r["entry_qty"])) < abs(float(r["entry_req"])) for r in out)
        self.assertGreater(cut, 100)

    def test_the_rules_are_needed(self):
        """Planted: an entry kept through a cut or a refusal, and a market entry anchored to the one before it."""
        from weir.run.orders import StrategyOrders
        with mock.patch.object(StrategyOrders, "_entry_over", staticmethod(lambda step: False)):
            with self.assertRaisesRegex(AssertionError, "finished order"):
                self.test_random_programs_with_cuts_and_refusals()
        real = StrategyOrders._orders

        def resting(orders, now, step):
            out = real(orders, now, step)
            if orders.entry is not None and orders.last is not None and orders.entry[1][0] == "market":
                orders.entry = (orders.last, orders.entry[1])
                for o in out:
                    if o["reason"] == "entry":
                        o["id"] = orders._id(orders.last, "entry", orders.i)
            return out
        with mock.patch.object(StrategyOrders, "_orders", resting), self.assertRaises(AssertionError):
            self.test_a_reversal_cut_by_capacity_and_asked_for_again()

    def test_the_repos_own_programs(self):
        from test_paper_run import feature_cases
        for name, s, df in random_cases() + feature_cases():
            if isinstance(s, weir.Strategy):
                self.check(s, df, name)

    def test_a_flatten_after_a_gap_is_a_market_order(self):
        """Item 13: the flat-by flatten at the open after a gap (W0962) isn't a market-on-close."""
        import account_rules_golden_program as g
        seen = set()
        for name in ("", "cases_", "eod_", "worst_"):
            s, df = getattr(g, f"{name}strategy")(), getattr(g, f"{name}frame")()
            run = self.run_it(s, utc(df))
            gap = {r["t"]: float(r["flat_gap"]) for r in day_files(run.run_dir, "outputs")}
            for r in day_files(run.run_dir, "steps"):
                if r["kind"] == "fill" and r["reason"] == "flat_time":
                    seen.add((gap[r["t"]] != 0.0, r["type"]))
        self.assertEqual(seen, {(False, "moc"), (True, "market")})


# --- item 4: daily bars and the clocks ----------------------------------------------------------
class DailyBars(Runs):
    NY = "America/New_York"

    def frame(self, start, n, late_hours=0.0):
        """Daily New York bars, each arriving ``late_hours`` after its local midnight."""
        t = pd.date_range(start, periods=n + 1, freq="1D", tz=self.NY)
        return pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
                             "arrived": t[1:] + pd.Timedelta(hours=late_hours)}, index=t[:-1])

    def test_a_day_of_23_or_25_hours(self):
        for start in ("2024-03-08", "2024-11-01"):  # the clocks change on 10 March and 3 November
            self.assertEqual(len(self.run_it(cross, self.frame(start, 5), bar="1D").equity), 5)
            early = self.frame(start, 5)
            early.iloc[2, 4] -= pd.Timedelta(hours=1)
            with self.assertRaisesRegex(DataError, "before its end"):
                self.run_it(cross, early, bar="1D")

    def csv(self, df, how):
        path = os.path.join(self.tmp, "daily.csv")
        df = df.copy()
        if how == "utc":
            df["arrived"] = df["arrived"].dt.tz_convert("UTC")
            df.index = df.index.tz_convert("UTC")
        elif how == "naive":
            df["arrived"] = df["arrived"].dt.tz_localize(None)
            df.index = df.index.tz_localize(None)
        df.to_csv(path, index_label="t")
        return path

    def test_a_file_that_cannot_say_which_zone(self):
        good, early = self.frame("2024-11-01", 5), self.frame("2024-11-01", 5)
        early.iloc[2, 4] -= pd.Timedelta(hours=1)
        for how in ("offsets", "utc"):  # -04:00 then -05:00, and 04:00Z then 05:00Z
            with self.assertRaisesRegex(DataError, "tz="):
                self.run_it(cross, self.csv(good, how), bar="1D")
            source = CsvBars(self.csv(good, how), tz=self.NY)
            self.assertEqual(len(self.run_it(cross, source, bar="1D").equity), 5)
            with self.assertRaisesRegex(DataError, "before its end"):
                self.run_it(cross, CsvBars(self.csv(early, how), tz=self.NY), bar="1D")
        # times with no zone are UTC, and a UTC day has 24 hours; with tz= they are that zone's
        self.assertEqual(CsvBars(self.csv(good, "naive"), tz=self.NY).t.tolist(), CsvBars(good).t.tolist())
        utc_days = self.frame("2024-11-01", 5).tz_localize(None).tz_localize("UTC").assign(
            arrived=pd.date_range("2024-11-02", periods=5, tz="UTC"))
        self.assertEqual(len(self.run_it(cross, utc_days, bar="1D").equity), 5)

    def test_without_arrival_times_any_zone_will_do(self):
        for how in ("offsets", "utc"):
            path = self.csv(self.frame("2024-03-08", 5), how)
            pd.read_csv(path).drop(columns="arrived").to_csv(path, index=False)
            self.assertEqual(len(self.run_it(cross, path, bar="1D").equity), 5, how)


# --- item 5: values the backtest refuses ----------------------------------------------------------
class OddValues(Runs):
    def refused(self, s, df, why, **kw):
        run = Runner(s, bars=CsvBars(df), run_dir=self.dir(), **kw)
        with self.assertRaisesRegex(DataError, why):
            quiet(run.until_end)
        self.assertEqual(self.events(run), ["start", "rejected", "stop"])
        self.assertEqual(replay(run.run_dir, s).steps, 12)

    def test_splits_categories_and_delistings(self):
        splits = strategy(size=units(1), splits=True, name="splits")(cross.fn)

        @strategy(size=units(1))
        def sector(open: Price, high: Price, low: Price, close: Price, kind: Category) -> Orders:
            return Orders(entry=where(kind == 1.0, 1.0, 0.0))

        def odd(col, usual, v):
            x = np.full(20, usual)
            x[12] = v
            return bars(20).assign(**{col: x})
        for v in (math.nan, 0.0, -2.0, math.inf):
            self.refused(splits, odd("_split", 1.0, v), "`_split`")
        for v in (0.5, math.inf):
            self.refused(sector, odd("kind", 1.0, v), "`kind`")
        for v in (math.nan, 2.0, -1.0):
            df = pd.concat([odd("_delist", 0.0, v).assign(instrument="A"),
                            bars(20).assign(instrument="B", _delist=0.0)])
            self.refused(sleeved(), df, "`_delist`")
        self.run_it(sector, odd("kind", 1.0, math.nan))  # a missing category is a value


# --- item 6: which market --------------------------------------------------------------------------
class Instrument(Runs):
    def ids(self, run):
        return {r["id"] for r in day_files(run.run_dir, "steps") if r["id"]}

    def test_a_name_for_bars_that_have_none(self):
        df = bars(100)
        eur, usd, none = (self.run_it(cross, df, instrument=x) for x in ("EUR_USD", "USD_JPY", None))
        self.assertTrue(self.ids(eur))
        self.assertFalse(self.ids(eur) & self.ids(usd))
        self.assertEqual({r["instrument"] for r in day_files(eur.run_dir, "outputs")}, {"EUR_USD"})
        self.assertEqual({r["instrument"] for r in day_files(none.run_dir, "outputs")}, {"cross"})
        with open(os.path.join(eur.run_dir, "run.toml"), "rb") as f:
            m = tomllib.load(f)
        self.assertEqual((m["bars"]["instrument"], m["run"]["universe"]), ("EUR_USD", ["EUR_USD"]))
        for run in (eur, none):
            replay(run.run_dir, cross)
            self.assertEqual(compare(run.run_dir, df).bars, 100)
        with self.assertRaisesRegex(ValueError, "already name"):
            self.run_it(cross, df.assign(instrument="A"), instrument="B")

    def test_a_portfolio(self):
        @portfolio(capital=1000.0)
        def half(open: Price, close: Price) -> Weights:
            return Weights(where(close > weir.lag(close, 1), 0.5, 0.0))
        run = self.run_it(half, bars(50), instrument="GOLD")
        replay(run.run_dir, half)
        self.assertEqual({r["instrument"] for r in day_files(run.run_dir, "outputs")}, {"GOLD"})
        self.assertEqual(compare(run.run_dir, bars(50)).bars, 50)

    def test_names_that_break_a_line(self):
        """Item 7: a name with a line break would look like a torn row."""
        for name in ("A\nB", "A\rB", "A\x00"):
            with self.assertRaisesRegex(DataError, "line break|control"):
                self.run_it(cross, bars(5).assign(instrument=name))
            with self.assertRaisesRegex((DataError, ValueError), "line break|control"):
                self.run_it(cross, bars(5), instrument=name)


# --- items 7, 8, 12, 15: the files --------------------------------------------------------------------
class DamagedFiles(Runs):
    def test_a_torn_header(self):
        """A run killed while it opened a new day: the finished days still replay."""
        for name in ("bars", "steps", "outputs"):
            for keep in (0, 5, 14):
                run = Runner(cross, bars=CsvBars(bars(97)), run_dir=self.dir())
                for _ in range(97):
                    run.step()
                run._abandon()
                first = os.path.join(run.run_dir, "bars", "2024-01-02.csv")
                with open(first, "rb+") as f:  # the three files are opened before any row is written
                    f.truncate(len("# weir-bars 1\nt,instrument,open,high,low,close\n"))
                for later in ("bars", "steps", "outputs")[("bars", "steps", "outputs").index(name):]:
                    path = os.path.join(run.run_dir, later, "2024-01-02.csv")
                    if later != name:
                        os.remove(path)
                    else:
                        with open(path, "rb+") as f:
                            f.truncate(keep)
                for shared in ("trades.csv", "fills.csv"):  # nothing of the new day was written yet
                    path = os.path.join(run.run_dir, shared)
                    with open(path, encoding="utf-8") as f:
                        text = f.read()
                    with open(path, "w", encoding="utf-8", newline="") as f:
                        f.write("".join(x for x in text.splitlines(True) if "2024-01-02T" not in x))
                self.assertGreaterEqual(replay(run.run_dir, cross).steps, 96, (name, keep))

    def test_a_header_that_is_not_one(self):
        run = self.run_it(cross, bars(5))
        edit(os.path.join(run.run_dir, "fills.csv"), lambda t: "x" + t)
        with self.assertRaisesRegex(DataError, "fills.csv"):
            replay(run.run_dir, cross)

    def test_a_full_disk(self):
        """Item 8: its own exit code, and the lock is free."""
        from weir.run import WriteError
        for name in ("steps", "events"):
            run = Runner(cross, bars=CsvBars(bars(50)), run_dir=self.dir())
            for _ in range(10):
                run.step()
            real = journal_module.os.fsync

            def full(fd, path=getattr(run._journal, name).f):
                if fd == path.fileno():
                    raise OSError(28, "No space left on device")
                return real(fd)
            with mock.patch.object(journal_module.os, "fsync", full), self.assertRaises(WriteError) as e:
                run.until_end()
            self.assertEqual(e.exception.code, 8)
            self.assertIn("No space left", str(e.exception))
            journal_module.Lock(run.run_dir).release()
            self.assertGreaterEqual(replay(run.run_dir, cross).steps, 10)

    def test_files_that_were_there_before(self):
        """Item 12."""
        d = self.dir()
        os.makedirs(d)
        mine = os.path.join(d, ".gitignore")
        with open(mine, "w") as f:
            f.write("mine\n")
        self.run_it(cross, bars(5), run_dir=d)
        with open(mine) as f:
            self.assertEqual(f.read(), "mine\n")
        d = self.dir()
        os.makedirs(d)
        with open(os.path.join(d, "trades.csv"), "w") as f:
            f.write("my trades\n")
        with self.assertRaisesRegex(Refused, "trades.csv"):
            self.run_it(cross, bars(5), run_dir=d)
        self.assertEqual(os.listdir(d), ["trades.csv"])

    def test_the_commit_record(self):
        """Item 15: each edit is found."""
        rows = bars(300)
        arrived = rows.index.tz_convert("UTC") + pd.Timedelta("15min")
        rows = rows.assign(arrived=np.where(np.arange(300) == 20, arrived + pd.Timedelta("1h"), arrived))
        rows["arrived"] = pd.to_datetime(rows["arrived"], utc=True)

        def column(name, value):
            def change(text):
                lines = text.splitlines()
                j = lines[0].split(",").index(name)
                cells_ = lines[1].split(",")
                cells_[j] = value
                return "\n".join([lines[0], ",".join(cells_), *lines[2:]]) + "\n"
            return change
        edits = {
            "equity": ("days.csv", column("equity", "1.0")), "cash": ("days.csv", column("cash", "1.0")),
            "late": ("days.csv", column("late", "0")), "refused": ("days.csv", column("refused", "3")),
            "a late bar removed": ("closes.csv", lambda t: "".join(x for x in t.splitlines(True) if ",late," not in x)),
            "an event added": ("events.csv", lambda t: t.replace("\n", "\n1,revised,2,x,\n", 1)),
            "a day twice": ("days.csv", lambda t: t + t.splitlines()[-1] + "\n"),
            "the last day's row": ("days.csv", lambda t: "".join(t.splitlines(True)[:-1])),
        }
        for name, (file, change) in edits.items():
            run = self.run_it(cross, rows, bar="15min")
            self.assertEqual(sum(int(r["late"]) for r in cells(os.path.join(run.run_dir, "days.csv"))), 1)
            replay(run.run_dir, cross)
            edit(os.path.join(run.run_dir, file), change)
            with self.subTest(name), self.assertRaises(DataError):
                replay(run.run_dir, cross)
        run = self.run_it(cross, rows, bar="15min")  # the last day gone from every file
        last = "2024-01-04"
        for folder in ("bars", "steps", "outputs"):
            os.remove(os.path.join(run.run_dir, folder, f"{last}.csv"))
        for file, key in (("days.csv", last), ("fills.csv", last + "T"), ("trades.csv", last + "T")):
            path = os.path.join(run.run_dir, file)
            with open(path, encoding="utf-8") as f:
                text = f.read()
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write("".join(x for x in text.splitlines(True) if key not in x))
        with self.assertRaisesRegex(DataError, "days"):
            replay(run.run_dir, cross)


# --- item 16: times that aren't ------------------------------------------------------------------------
class Times(unittest.TestCase):
    def test_numbers_that_are_not_microseconds(self):
        for unit, x in (("seconds", 1_704_067_200), ("milliseconds", 1_704_067_200_000), ("a date", 20_240_101)):
            for arrived in (False, True):
                df = pd.DataFrame({"t": [T0, T0 + MIN] if arrived else [x, x + 1], "x": 1.0})
                if arrived:
                    df["arrived"] = [x, x + 1]
                with self.assertRaisesRegex(DataError, f"look like.*{unit}"):
                    CsvBars(df)
        with self.assertRaisesRegex(DataError, "nanoseconds"):
            CsvBars(pd.DataFrame({"t": [T0 * 1000], "x": 1.0}))
        self.assertEqual(CsvBars(pd.DataFrame({"t": [T0], "x": 1.0})).t.tolist(), [T0])
        self.assertEqual(CsvBars(pd.DataFrame({"t": ["1965-01-04"], "x": 1.0})).t[0], -157_507_200_000_000)


# --- items 9, 10, 14: the command line -------------------------------------------------------------------
class Messages(CommandLine):
    test_run_and_replay = test_as_a_process = test_exit_codes = test_a_difference_exits_with_2 = None

    def write(self, text):
        with open(self.file, "w", encoding="utf-8") as f:
            f.write(text)

    def test_errors_in_the_strategys_file(self):
        import textwrap
        good = textwrap.dedent(STRATEGY)
        for line, what in (("int('x')", "ValueError"), ("len(3)", "TypeError"), ("nope", "NameError"),
                           ("import not_there_at_all", "ModuleNotFoundError"), ("1 / 0", "ZeroDivisionError"),
                           ("def f(:", "SyntaxError"), ("raise SystemExit(3)", "SystemExit")):
            self.write(good + "\n" + line + "\n")
            n = (good + "\n").count("\n") + 1
            code, _, err = self.weir("run", self.file, "--bars", self.bars, "--run", self.dir())
            self.assertEqual(code, 4, line)
            self.assertIn(what, err)
            self.assertRegex(err, rf"mine\.py.*line {n}\b")

    def test_a_dataclass_with_postponed_annotations(self):
        import textwrap
        self.write("from __future__ import annotations\nfrom dataclasses import dataclass, KW_ONLY\n\n@dataclass\n"
                   "class P:\n    a: int = 1\n    _: KW_ONLY\n    b: int = 2\n" + textwrap.dedent(STRATEGY))
        code, _, err = self.weir("run", self.file, "--bars", self.bars, "--run", self.dir())
        self.assertEqual((code, err), (0, ""))

    def test_the_strategys_path(self):
        d = os.path.join(self.tmp, "runs", "one")
        self.assertEqual(self.weir("run", self.file, "--bars", self.bars, "--run", d)[0], 0)
        with open(os.path.join(d, "run.toml"), "rb") as f:
            self.assertEqual(tomllib.load(f)["program"]["source"], "../../mine.py:cross")
        self.assertNotIn(self.tmp, open(os.path.join(d, "run.toml"), encoding="utf-8").read())
        here = os.getcwd()
        try:
            os.chdir(tempfile_root())
            self.assertEqual(self.weir("replay", d)[0], 0)
        finally:
            os.chdir(here)
        os.rename(self.file, self.file + "x.py")
        code, _, err = self.weir("replay", d)
        self.assertEqual(code, 4)
        self.assertIn("--strategy", err)

    def test_the_instrument_and_the_zone(self):
        d = self.dir()
        self.assertEqual(self.weir("run", self.file, "--bars", self.bars, "--run", d, "--instrument", "EUR_USD",
                                   "--tz", "Europe/Paris")[0], 0)
        self.assertEqual({r["instrument"] for r in day_files(d, "outputs")}, {"EUR_USD"})
        self.assertEqual(self.weir("run", self.file, "--bars", self.bars, "--run", self.dir(), "--tz", "Mars")[0], 4)

    def test_output_that_cannot_say_it(self):
        """A non-ASCII path on a cp1252 console."""
        d = os.path.join(self.tmp, "прогон")
        r = subprocess.run([sys.executable, "-m", "weir", "run", self.file, "--bars", self.bars, "--run", d],
                           env={**os.environ, "PYTHONPATH": PYTHON, "PYTHONIOENCODING": "cp1252"}, capture_output=True)
        self.assertEqual((r.returncode, r.stderr), (0, b""))
        r = subprocess.run([sys.executable, "-m", "weir", "replay", d],
                           env={**os.environ, "PYTHONPATH": PYTHON, "PYTHONIOENCODING": "cp1252"}, capture_output=True)
        self.assertEqual((r.returncode, r.stderr), (0, b""))


def tempfile_root():
    import tempfile
    return tempfile.gettempdir()


if __name__ == "__main__":
    unittest.main()
