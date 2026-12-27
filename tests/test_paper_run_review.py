"""The paper runner (design 0034, phase 1): what its review found (LUC-167).

A replay that must not pass (a run that failed its own check, a refusal that wasn't one), order ids when capacity or
a missing borrow rate cuts a reversal, daily bars on a day of 23 or 25 hours, values the backtest refuses and live
takes, damaged and hand-edited files, and what the command line says when something is wrong."""

import gc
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
from weir import engine_py  # noqa: E402
from test_paper_run import (MIN, PYTHON, STRATEGY, T0, CommandLine, Runs, bars, bits, cells, cross,  # noqa: E402
                            day_files, quiet, random_cases, unsynced, us, utc)
from weir import (Capacity, Category, Orders, Price, Ratio, Volume, Weights, portfolio, strategy, units,  # noqa: E402
                  where)
from weir.account_rules import AccountRules  # noqa: E402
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


def fills_nobody_listed(run) -> list:
    """The fills whose id is on no order of the bar before. Only these may be: what fills on the bar it is decided on (a
    market-on-close, the flat-by flatten, a delisting), a strategy's liquidation, a stop, a target or an account level
    hit on its entry's own bar, and a target leg after an add on its bar: one of 0 units until the add made it larger
    (0036, phase 5)."""
    orders, fills = {}, {}
    for r in day_files(run.run_dir, "steps"):
        if r["kind"] != "step":
            (orders if r["kind"] == "order" else fills).setdefault((int(r["t"]), r["instrument"]), []).append(r)
    before, out = {}, []
    for t, inst in sorted((int(r["t"]), r["instrument"]) for r in day_files(run.run_dir, "outputs")):
        mine = fills.get((t, inst), [])
        entered = any(f["reason"] == "entry" for f in mine)
        for k, f in enumerate(mine):
            at_once = f["reason"] in ("close", "flat_time", "delist", "liquidation")
            at_once |= f["reason"] == "target" and '"leg":' in f["more"] and any(g["reason"] == "add" for g in mine[:k])
            at_once |= entered and f["reason"] in ("stop", "target", "account")
            if f["id"] not in before.get(inst, ()) and not at_once:
                out.append((t, inst, f["reason"], f["id"]))
        before[inst] = {o["id"] for o in orders.get((t, inst), [])}
    return out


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
        """From the files alone. An entry's order is over once anything of it filled or was cut, or a market order's
        next open with a price came: an entry listed after that is another order, with another base."""
        run = self.run_it(s, df)
        replay(run.run_dir, s)
        self.assertEqual(fills_nobody_listed(run), [], name)
        out = {(int(r["t"]), r["instrument"]): r for r in day_files(run.run_dir, "outputs")}
        no_price = {(int(r["t"]), r["instrument"]) for r in day_files(run.run_dir, "bars", "# weir-bars 1")
                    if "nan" in (r["open"], r["high"], r["low"], r["close"])}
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
            done |= float(o.get("margin_capped", 0.0)) > 0.0
            was = open_.pop(inst, None)
            if was is not None and (done or (was[1] == "market" and (t, inst) not in no_price)):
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

    @unsynced()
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
        with mock.patch.object(StrategyOrders, "_entry_over", lambda *a: False):
            with self.assertRaisesRegex(AssertionError, "finished order"):
                self.test_random_programs_with_cuts_and_refusals()
            with self.assertRaises(AssertionError):
                self.test_a_reversal_cut_by_capacity_and_asked_for_again()

    @unsynced()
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
        for v in (2.0, -1.0, math.inf):
            df = pd.concat([odd("_delist", 0.0, v).assign(instrument="A"),
                            bars(20).assign(instrument="B", _delist=0.0)])
            self.refused(sleeved(), df, "`_delist`")
        self.run_it(sector, odd("kind", 1.0, math.nan))  # a missing category is a value
        # and a blank `_delist` is no delisting, live and in a backtest
        df = pd.concat([odd("_delist", 0.0, math.nan).assign(instrument="A"),
                        bars(20).assign(instrument="B", _delist=0.0)])
        run = self.run_it(sleeved(), df)
        replay(run.run_dir, sleeved())
        want = self.run_it(sleeved(), df.fillna({"_delist": 0.0}))
        self.assertEqual(day_files(run.run_dir, "outputs"), day_files(want.run_dir, "outputs"))

    def test_live_and_the_backtest_agree_on_what_the_runner_takes(self):
        """Each value of an input the runner checks: refused here exactly when live or the backtest refuses it, or they
        read it two ways."""
        splits = strategy(size=units(1), splits=True, name="splits")(cross.fn)

        @strategy(size=units(1), sleeves=2)
        def sector(open: Price, high: Price, low: Price, close: Price, kind: Category) -> Orders:
            return Orders(entry=where(kind == 1.0, 1.0, 0.0))

        def outcome(fn):
            try:
                return [bits(x) for x in quiet(fn)]
            except (ValueError, KeyError, TypeError, DataError):
                return "refused"
        for s, col, usual in ((splits, "_split", 1.0), (sector, "kind", 1.0), (sleeved(), "_delist", 0.0)):
            for v in (math.nan, 0.0, 1.0, 2.0, -1.0, 0.5, math.inf, -math.inf):
                if col == "_delist" and v == 1.0:
                    continue  # the instrument's last bar, and here there are more
                x = np.full(20, usual)
                x[12] = v
                df = bars(20).assign(**{col: x})
                panel = s.sleeves is not None
                whole = df.set_index(pd.MultiIndex.from_arrays([df.index, ["A"] * 20])) if panel else df

                def live():
                    a = s.live(**({"universe": ["A"]} if panel else {}))
                    return [a.update(t, {"A": r}).equity if panel else a.update(**r).values["equity"]
                            for t, r in zip(df.index, df.to_dict("records"))]
                a, b = outcome(live), outcome(lambda: s.backtest(whole).equity)
                mine = outcome(lambda: self.run_it(s, df.assign(instrument="A") if panel else df).equity)
                with self.subTest(col=col, value=v):
                    self.assertEqual(mine, a if a == b else "refused")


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
                for _ in range(96):
                    run.step()
                snapshots = {}  # as they are when the new day opens: they are replaced only after its first step
                for snapshot in ("state.json", "state-day.json"):
                    with open(os.path.join(run.run_dir, snapshot), "rb") as f:
                        snapshots[snapshot] = f.read()
                run.step()
                run._abandon()
                for snapshot, content in snapshots.items():
                    with open(os.path.join(run.run_dir, snapshot), "wb") as f:
                        f.write(content)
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

    def test_a_full_disk_when_a_files_header_is_written(self):
        """The file is closed: what it still holds must not be tried again, and complained of, when Python lets it go."""
        from weir.run import WriteError

        class Full(io.RawIOBase):
            def writable(self):
                return True

            def write(self, data):
                raise OSError(28, "No space left on device")

        def full(path, mode="r", **kw):
            if mode == "x":
                return io.TextIOWrapper(io.BufferedWriter(Full()), encoding="utf-8")
            return open(path, mode, **kw)
        said = []
        with mock.patch.object(journal_module, "open", full, create=True), mock.patch.object(sys, "unraisablehook", said.append):
            with self.assertRaisesRegex(WriteError, "No space left"):
                journal_module._File(os.path.join(self.tmp, "2024-01-02.csv"), ("t", "close"))
            gc.collect()
        self.assertEqual(said, [])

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
        for unit, x in (("seconds", 1_704_067_200), ("milliseconds", 1_704_067_200_000), ("a date", 20_240_101),
                        ("a date such as 202401010930", 202_401_010_930)):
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



# --- the second look -------------------------------------------------------------------------------------
class EntriesAsTheEngineHasThem(Runs):
    """A resting entry keeps its id for as long as the engine keeps it, and never longer. The engine's own broker says
    which: an entry is over when the broker tries to fill it, whether or not anything filled."""

    @staticmethod
    def spy():
        """The Python broker, logging after every bar the number of the entry it holds (None: none)."""
        real_step, real_open, real_rest = (engine_py.Broker.step, engine_py.Broker._open,
                                           engine_py.Broker._rest_fill)
        logs = {}

        def opened(b, *a, **k):
            b.__dict__["_spy_tried"] = True
            return real_open(b, *a, **k)

        def rest_fill(b, o, h, l):
            waiting = not math.isnan(b.pend_trigger)
            raw = real_rest(b, o, h, l)
            b.__dict__["_spy_passed"] = waiting and math.isnan(b.pend_trigger)
            return raw

        def step(b, args):
            log = logs.setdefault(id(b), [])
            side, rests, trigger = b.pend, b._rests(), b.pend_trigger
            b.__dict__["_spy_tried"] = b.__dict__["_spy_passed"] = False
            out = real_step(b, args)
            skipped = any(math.isnan(args[i]) for i in range(4))
            n = log[-1][1] if log else 0
            if b.pend != 0.0:
                # a stop-limit whose stop was passed, before this bar or on it, and that waits for its stop again
                waits = not math.isnan(b.pend_trigger) and not math.isnan(b.pend_limit)
                fresh = waits and (math.isnan(trigger) or b._spy_passed)
                if (side == 0.0 or b._spy_tried or side != b.pend or (not rests and not skipped)
                        or (rests and fresh)):
                    n += 1
                log.append((n, n))
            else:
                log.append((None, n))
            keep.append(b)
            return out
        keep = []  # so no id is used twice
        return logs, mock.patch.multiple(engine_py.Broker, step=step, _open=opened, _rest_fill=rest_fill)

    def check(self, s, df, name=""):
        logs, patch = self.spy()
        with patch:
            run = self.run_it(s, df, engine="python")
        self.assertEqual(fills_nobody_listed(run), [], name)
        log = next(iter(logs.values()))  # the live stream's broker: the first to step
        entry = {int(r["t"]): r["id"].split(".")[0] for r in day_files(run.run_dir, "steps")
                 if r["kind"] == "order" and r["reason"] == "entry"}
        times = [int(r["t"]) for r in day_files(run.run_dir, "outputs")]
        self.assertEqual(len(times), len(log), name)
        base_of, order_of, before, kept = {}, {}, None, 0
        for t, (n, _) in zip(times, log):
            base = entry.get(t)
            if base is not None:
                self.assertIsNotNone(n, name)
                self.assertEqual(order_of.setdefault(base, n), n, f"{name}: two orders with one base at {t}")
                if before is not None and before[0] == n:  # listed on the bar before too, and still the same order
                    self.assertEqual(base, before[1], f"{name}: an order that still works changed its id at {t}")
                    kept += 1
            before = None if base is None else (n, base)
            base_of[base] = n
        return kept, len(order_of)

    def frame(self, seed, n=120):
        rng = np.random.default_rng(seed)
        c = 100.0 + np.cumsum(rng.integers(-8, 9, n)) / 8.0
        o = np.r_[c[:1], c[:-1]]
        some = lambda p: (rng.random(n) < p).astype(float)  # noqa: E731
        df = pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.25, "low": np.minimum(o, c) - 0.25, "close": c,
                           "volume": rng.choice([0.0, 20.0, 60.0, 1000.0], n), "go": rng.choice([-1.0, 0, 0, 1.0], n),
                           "at": np.round(c) + rng.integers(-3, 4, n) / 2.0, "cap": rng.integers(-1, 3, n) / 2.0,
                           "rate": rng.choice([math.nan, 1.0, 1.0], n), "off": some(0.08), "out": some(0.2),
                           "sl": rng.choice([math.nan, 0.98, 0.98], n), "slip": rng.choice([math.nan] * 5 + [0.1], n)},
                          index=pd.date_range("2024-01-01 14:30", periods=n, freq="1min", tz="UTC"))
        df["sl"] *= np.where(df["go"] < 0, 2.0 * c - 0.98 * c, c) / np.where(df["go"] < 0, 1.0, 1.0)
        gone = rng.random(n) < 0.08
        df.loc[gone, ["open", "high", "low", "close"][seed % 4]] = math.nan
        return df

    def program(self, seed):
        """Every way an entry can be placed, moved, held back, cut, refused, cancelled or let go."""
        kind = ("market", "limit", "stop", "stop_limit")[seed % 4]
        reverse = kind == "market" and seed % 8 == 0
        opts = {}
        what = seed // 4 % 6
        if what == 1:
            opts["capacity"] = Capacity(0.1)
        if what == 2:
            opts["margin"] = weir.Margin(0.5, 0.25, 0.0)
        if what == 3:
            opts["account_rules"] = AccountRules("24/7", max_trades_per_day=5, max_contracts=7)
        size = (units(10), weir.risk(50.0), weir.percent_of_equity(400))[seed // 24 % 3 if what != 3 else 0]
        costly = what == 4
        expire = 9 if seed % 3 == 0 and kind != "market" else None

        @strategy(size=size, name=f"any{seed}", bar="1min", borrow_pct=5.0 if what != 3 else None, **opts)
        def rules(open: Price, high: Price, low: Price, close: Price, volume: Volume, go: Ratio, at: Price, cap: Price,
                  rate: Ratio, off: weir.Bool, out: weir.Bool, sl: Price, slip: Price) -> Orders:
            typ = {"market": "market", "limit": weir.limit(at), "stop": weir.stop(at),
                   "stop_limit": weir.stop_limit(at, at + cap)}[kind]
            more = {} if kind == "market" else {"cancel": off, "expire": expire}
            if what != 3:
                more["borrow"] = rate
            if costly:
                more["costs"] = weir.Costs(slippage=slip, max_age=6)
            return Orders(entry=go, entry_type=typ, exit=out, stop=sl,
                          when_in_position="reverse" if reverse else "ignore", **more)
        return rules

    @unsynced()
    def test_random_programs_both_ways(self):
        kept = orders = 0
        for seed in range(144):
            k, n = self.check(self.program(seed), self.frame(seed), f"seed {seed}")
            kept, orders = kept + k, orders + n
        self.assertGreater(kept, 1500)
        self.assertGreater(orders, 2000)

    @unsynced()
    def test_planted(self):
        """The random programs reach every branch of the rule: each of these is caught."""
        from weir.run.orders import StrategyOrders
        real = StrategyOrders._entry_over

        def changed(**outputs):
            """The rule, blind to some outputs."""
            def over(orders, step, bar, split):
                class Blind:
                    values = {**step.values, **outputs}
                    expected_fills, unfilled = step.expected_fills, step.unfilled
                return real(orders, Blind, bar, split)
            return over

        def by_flag(orders, step, bar, split):  # the rule before this: any refusal ends the order
            return real(orders, step, bar, split) or step.values["borrow_refused"] != 0.0

        def no_level(orders, step, bar, split):  # a try whose size came to nothing isn't seen
            far = {"open": bar["open"], "high": bar["open"], "low": bar["open"], "close": bar["close"]}
            shown = any(f["kind"] == "entry" for f in step.expected_fills) or orders.entry[1]["type"] == "market" or \
                not math.isnan(step.values["entry_req"]) or step.values["margin_capped"] != 0.0
            return real(orders, step, bar, split) if shown else math.isnan(sum(far.values()))

        def no_gap(orders, step, bar, split):  # a bar without prices taken for one with
            return real(orders, step, {k: 100.0 if math.isnan(v) else v for k, v in bar.items()}, split)
        plants = {"by flag": by_flag, "no level": no_level, "no gap": no_gap, "stale costs": changed(cost_stale=0.0)}
        for name, plant in plants.items():
            with self.subTest(name), mock.patch.object(StrategyOrders, "_entry_over", plant):
                with self.assertRaises(AssertionError):
                    for seed in range(144):
                        self.check(self.program(seed), self.frame(seed))
        blind = changed(rule_refused=0.0)
        with mock.patch.object(StrategyOrders, "_entry_over", blind), self.assertRaises(AssertionError):
            self.test_an_entry_the_account_rules_hold_back()

    def test_an_entry_the_account_rules_hold_back(self):
        """Its level is reached on a bar that ends after the flat-by time, after a gap the rules couldn't expect. That
        bar is the day's last, so the entry is listed again for the next day: it was never let go of."""
        @strategy(size=units(1), bar="1min", account_rules=AccountRules("24/7", flat_by="23:00"))
        def held(open: Price, high: Price, low: Price, close: Price, go: Ratio) -> Orders:
            return Orders(entry=go, entry_type=weir.limit(close * 0.995))
        times = pd.DatetimeIndex(["2024-01-01 21:59", "2024-01-01 22:00", "2024-01-01 23:59", "2024-01-02 00:00",
                                  "2024-01-02 00:01"], tz="UTC")
        df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": [99.8, 99.8, 99.0, 99.8, 99.0], "close": 100.0,
                           "go": [1.0, 0, 0, 0, 0]}, index=times)
        self.check(held, df)
        run = self.run_it(held, df)
        steps = [r for r in day_files(run.run_dir, "steps") if r["reason"] == "entry"]
        self.assertEqual([(r["kind"], r["id"]) for r in steps],
                         [("order", order_id(run.fingerprint, us(times[:1])[0], "held", "entry", k)) for k in range(4)]
                         + [("fill", order_id(run.fingerprint, us(times[:1])[0], "held", "entry", 3))])

    def one(self, kind, rows, **kw):
        """Hand-written bars: the ids' bases of the entry listed on each (None: none)."""
        @strategy(size=units(1), bar="1min", borrow_pct=5.0)
        def hand(open: Price, high: Price, low: Price, close: Price, go: Ratio, at: Price, cap: Price,
                 rate: Ratio) -> Orders:
            typ = {"limit": weir.limit(at), "stop_limit": weir.stop_limit(at, at + cap), "market": "market"}[kind]
            return Orders(entry=go, entry_type=typ, borrow=rate)
        n = len(rows["go"])
        df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "at": 90.0, "cap": 0.5,
                           "rate": 1.0, **rows}, index=pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC"))
        self.check(hand, df)
        run = self.run_it(hand, df)
        ids = {int(r["t"]): r["id"] for r in day_files(run.run_dir, "steps") if r["kind"] == "order"
               and r["reason"] == "entry"}
        return [ids.get(T0 + i * MIN) for i in range(n)], lambda i, k: order_id(run.fingerprint, T0 + i * MIN, "hand",
                                                                                "entry", k)

    def test_a_refused_request_leaves_the_resting_order_alone(self):
        nan = math.nan
        got, oid = self.one("limit", {"go": [1.0, 0, -1, 0, 0], "rate": [1, 1, nan, 1, 1.0]})
        self.assertEqual(got, [oid(0, k) for k in range(5)])
        got, oid = self.one("stop_limit", {"go": [1.0, 0, 1, 0, 0], "at": 110.0, "cap": [1, 1, -1, 1, 1.0]})
        self.assertEqual(got, [oid(0, k) for k in range(5)])

    def test_a_stop_limit_past_its_stop_is_the_same_order(self):
        """An open beyond the limit triggers it into a limit order at that limit."""
        got, oid = self.one("stop_limit", {"go": [1.0, 0, 0, 0], "at": 101.0, "cap": 0.5,
                                           "open": [100, 105, 105, 105.0], "high": [100, 106, 106, 106.0],
                                           "low": [100, 104, 104, 104.0],
                                           "close": [100, 105, 105, 105.0]})
        self.assertEqual(got, [oid(0, k) for k in range(4)])

    def test_a_stop_limit_asked_for_again_as_its_stop_is_passed(self):
        """At that same close or a later one, it is another order: it waits for its stop anew."""
        wide = {"open": [100, 115, 115, 115.0], "high": [100, 116, 116, 116.0], "low": [100, 114, 114, 114.0],
                "close": [100, 115, 115, 115.0], "cap": 1.0}
        for again in (1, 2):
            go, at = [1.0, 0, 0, 0], [110.0] * 4
            go[again], at[again] = 1.0, 120.0
            got, oid = self.one("stop_limit", {**wide, "go": go, "at": at})
            self.assertEqual(got, [oid(0, k) for k in range(again)] + [oid(again, k) for k in range(4 - again)])
        # the same level again is another order too, and a stop not passed yet is not
        got, oid = self.one("stop_limit", {**wide, "go": [1.0, 1, 0, 0], "at": 110.0})
        self.assertEqual(got, [oid(0, 0), oid(1, 0), oid(1, 1), oid(1, 2)])
        got, oid = self.one("stop_limit", {**wide, "go": [1.0, 1, 1, 0], "at": [120.0, 121.0, 122.0, 122.0]})
        self.assertEqual(got, [oid(0, k) for k in range(4)])

    def test_the_other_side_is_another_order(self):
        got, oid = self.one("limit", {"go": [1.0, 0, -1, 0], "at": [90.0, 90, 120, 120]})
        self.assertEqual(got, [oid(0, 0), oid(0, 1), oid(2, 0), oid(2, 1)])

    def test_a_market_entry_waiting_for_a_price(self):
        nan = math.nan
        got, oid = self.one("market", {"go": [1.0, 0, 0, 0], "open": [100, nan, nan, 100.0]})
        self.assertEqual(got, [oid(0, 0), oid(0, 1), oid(0, 2), None])


class DaysInTheirZones(Runs):
    def run_days(self, starts, arrived, **kw):
        df = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "t": starts, "arrived": arrived})
        return self.run_it(cross, CsvBars(df, **kw), bar="1D")

    def test_midnights_that_do_not_exist_or_come_twice(self):
        from datetime import date, timedelta
        from weir import calendars
        for zone, start in (("America/Santiago", date(2024, 9, 5)), ("America/Santiago", date(2024, 4, 4)),
                            ("Africa/Cairo", date(2024, 4, 23)), ("Africa/Cairo", date(2024, 10, 29)),
                            ("Asia/Beirut", date(2024, 3, 28)), ("America/Havana", date(2024, 3, 8)),
                            ("America/Havana", date(2024, 11, 1)), ("America/Sao_Paulo", date(2018, 11, 2))):
            days = [start + timedelta(days=i) for i in range(6)]
            t = [calendars.instant(d, timedelta(0), calendars.zone(zone)) for d in days]
            self.assertEqual(len(set(np.diff(t).tolist())), 2, zone)  # one of them isn't 24 hours
            for starts in (t[:-1], [str(d) for d in days[:-1]]):
                with self.subTest(zone=zone, start=start, starts=starts[0]):
                    arrived = pd.to_datetime(t[1:], unit="us", utc=True)
                    self.assertEqual(len(self.run_days(starts, arrived, tz=zone).equity), 5)
                    early = arrived - pd.Timedelta(minutes=30)
                    with self.assertRaisesRegex(DataError, "before its end"):
                        self.run_days(starts, early, tz=zone)

    def test_a_display_zone_is_not_the_days_zone(self):
        """UTC days shown in another zone's time."""
        for zone in ("America/New_York", "Europe/London"):
            for start in ("2024-03-07", "2024-03-28", "2024-10-24", "2024-10-31", "2024-06-01"):
                t = pd.date_range(start, periods=6, freq="1D", tz="UTC")
                for late in (0, -60):
                    arrived = t[1:] + pd.Timedelta(minutes=late)
                    with self.subTest(zone=zone, start=start, late=late):
                        # London's own midnights are the same instants until its clocks change
                        same = zone == "Europe/London" and start in ("2024-03-07", "2024-10-31")
                        if same and late == 0:
                            self.assertEqual(len(self.run_days(t[:-1].tz_convert(zone), arrived).equity), 5)
                        else:
                            with self.assertRaisesRegex(DataError, "before its end" if same else "tz="):
                                self.run_days(t[:-1].tz_convert(zone), arrived.tz_convert(zone))
                        if late == 0:
                            self.assertEqual(len(self.run_days(t[:-1].tz_convert(zone), arrived, tz="UTC").equity), 5)

    def test_a_short_last_day_is_not_guessed(self):
        """London and UTC midnights are the same instants until the clocks change: only a later bar tells."""
        for n in (2, 3):
            t = pd.date_range("2024-03-30", periods=n + 1, freq="1D", tz="Europe/London")
            if n == 2:  # ends with the short day itself
                with self.assertRaisesRegex(DataError, "tz="):
                    self.run_days(t[:-1], t[1:])
            else:
                self.assertEqual(len(self.run_days(t[:-1], t[1:]).equity), 3)
            self.assertEqual(len(self.run_days(t[:-1], t[1:], tz="Europe/London").equity), n)

    def test_a_zone_the_days_do_not_fit(self):
        t = pd.date_range("2024-03-07", periods=6, freq="1D", tz="UTC")
        with self.assertRaisesRegex(DataError, "same time of day"):
            self.run_days(t[:-1], t[1:], tz="America/New_York")
        five = pd.date_range("2024-03-07 17:00", periods=6, freq="1D", tz="America/New_York")  # days that end at 17:00
        self.assertEqual(len(self.run_days(five[:-1], five[1:], tz="America/New_York").equity), 5)

    def test_times_near_1970(self):
        for text in ("1967-06-01", "1970-03-01", "1972-12-31"):
            x = int(pd.Timestamp(text).value // 1000)
            self.assertEqual(CsvBars(pd.DataFrame({"t": [x], "x": 1.0})).t.tolist(), [x])
        for year in (1962, 1975, 1990, 2024, 2090):
            s = int(pd.Timestamp(f"{year}-06-01").timestamp())
            for x in (s, s * 1000):
                with self.assertRaisesRegex(DataError, "dates and times"):
                    CsvBars(pd.DataFrame({"t": [x], "x": 1.0}))


class SmallThings(CommandLine):
    test_run_and_replay = test_as_a_process = test_exit_codes = test_a_difference_exits_with_2 = None

    def test_the_stored_time_column(self):
        df = bars(20).rename_axis('when').reset_index()
        run = self.run_it(cross, CsvBars(df, time='when'))
        self.assertEqual(compare(run.run_dir, df).bars, 20)

    def test_against_reads_the_file_as_the_run_did(self):
        path = os.path.join(self.tmp, "naive.csv")
        bars(60).tz_localize(None).to_csv(path, index_label="t")
        d = self.dir()
        self.assertEqual(self.weir("run", self.file, "--bars", path, "--run", d, "--tz", "Asia/Tokyo")[0], 0)
        code, out, _ = self.weir("replay", d, "--against", path)
        self.assertEqual(code, 0)
        self.assertIn("60 bars compared: 0 values differ, 0 bars the run never used, 0 bars the data doesn't have", out)

    def test_a_changed_verdict(self):
        run = self.run_it(cross, bars(5))
        edit(os.path.join(run.run_dir, "days.csv"), lambda t: t.replace(",ok,", ",no,"))
        with self.assertRaisesRegex(DataError, "parity"):
            replay(run.run_dir, cross)

    def test_killed_before_the_first_bar(self):
        run = self.run_it(cross, bars(5))
        names = [".gitignore", "run.toml", "bars", "steps", "outputs", "trades.csv", "fills.csv", "closes.csv",
                 "events.csv", "days.csv"]  # in the order they are made
        import shutil
        for k in range(1, len(names)):
            d = self.dir()
            os.makedirs(d)
            for n in names[:k]:
                src = os.path.join(run.run_dir, n)
                if os.path.isdir(src):
                    os.makedirs(os.path.join(d, n))
                else:
                    shutil.copy(src, d)
            with self.subTest(names[k]), self.assertRaisesRegex((DataError, Refused), "stopped before its first bar"):
                replay(d, cross)
        d = self.dir()
        os.makedirs(d)
        shutil.copy(os.path.join(run.run_dir, ".gitignore"), d)
        with open(os.path.join(run.run_dir, "run.toml"), "rb") as f, open(os.path.join(d, "run.toml"), "wb") as g:
            g.write(f.read()[:90])
        with self.assertRaisesRegex(DataError, "stopped before its first bar"):
            replay(d, cross)


# --- what changed on main: trades across a split, and durations as text ---------------------------------
class PortfolioSplits(Runs):
    def test_a_trade_held_across_a_split(self):
        """49.5 shares at 10, 2 for 1, 99 sold at 5: nothing made and nothing left open."""
        @portfolio(capital=1000.0, splits=True)
        def pf(open: Price, close: Price, w: Ratio) -> Weights:
            return Weights(w, rebalance=~weir.isnan(w))
        nan = math.nan
        px = [10.0, 10, 5, 5, 5, 5]
        df = pd.DataFrame({"open": px, "close": px, "w": [0.5, nan, nan, 0, nan, nan], "_split": [1.0, 1, 2, 1, 1, 1]},
                          index=pd.date_range("2024-01-01", periods=6, tz="UTC"))
        run = self.run_it(pf, df)
        self.assertEqual([(r["pnl"], r["reason"], r["fills"]) for r in cells(os.path.join(run.run_dir, "trades.csv"))],
                         [("0.0", "rebalance", "2")])
        replay(run.run_dir, pf)

    def test_random_portfolios_with_lots_and_missing_opens(self):
        from test_broker_splits import pf_panel, pf_split, random_pf
        trades = lieu = 0
        for seed in range(24):
            df, rng = pf_panel(900 + seed)
            df = pf_split(df, rng, n=3, qs=(2.0, 3.0, 0.25, 0.01, 1.0 / 3.0, 10.0)).assign(_delist=0.0)
            if seed % 2:
                df.loc[(df["_split"] != 1.0) & (rng.random(len(df)) < 0.5), "open"] = math.nan
            pf = random_pf(seed, lots=seed % 3 != 0)
            run = self.run_it(pf, utc(df))  # the check compares trades.csv with the backtest's own table
            got = cells(os.path.join(run.run_dir, "trades.csv"))
            trades, lieu = trades + len(got), lieu + sum(r["reason"] == "cash_in_lieu" for r in got)
            replay(run.run_dir, pf, engine="python")
        self.assertGreater(trades, 100)
        self.assertGreater(lieu, 0)


class Durations(CommandLine):
    test_run_and_replay = test_as_a_process = test_exit_codes = test_a_difference_exits_with_2 = None

    def test_one_way_to_write_them(self):
        for bar in ("5m", "15 min", "900000000"):
            code, _, err = self.weir("run", self.file, "--bars", self.bars, "--run", self.dir(), "--bar", bar)
            self.assertEqual(code, 4, bar)
            self.assertTrue(err)
        df = two(bars(20))
        self.run_it(sleeved(), df, bar="15min", deadline="0s", clock_tolerance="0s")
        for kw in ({"deadline": 2}, {"clock_tolerance": 2}, {"bar": 15 * MIN}):
            with self.assertRaises(ValueError):
                self.run_it(sleeved(), df, **kw)


# --- an exit that was filled whole, whatever the rounding ----------------------------------------------------
class ExitsFilledWhole(Runs):
    """``Step.unfilled`` lists an exit only when the broker really carries a rest of it (design 0021, D5, D12)."""

    @staticmethod
    def program(sleeves=None):
        @strategy(size=weir.risk(100.0), capacity=Capacity(0.1), capital=10_000.0, sleeves=sleeves, name="turn")
        def turn(open: Price, high: Price, low: Price, close: Price, volume: Volume, go: Ratio, out: weir.Bool,
                 sl: Price) -> Orders:
            return Orders(entry=go, exit=out, stop=sl, when_in_position="reverse")
        return turn

    @staticmethod
    def frame(x, y, volume=1e5):
        return pd.DataFrame({"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0, "volume": volume,
                             "go": [1.0, 0, -1, 0, 0, 0, 0], "out": [0.0, 0, 0, 0, 1, 0, 0],
                             "sl": [100.0 - x] * 2 + [100.0 + y] * 5},
                            index=pd.date_range("2024-01-01", periods=7, freq="1min", tz="UTC"))

    def test_a_full_reversal_is_not_cut(self):
        """The quantities are 100/x and 100/y, whose difference and sum are rounded."""
        s = self.program()
        for engine in ("python", weir.engine()):
            for x in np.arange(0.625, 7.5, 0.375):
                for y in np.arange(0.625, 7.5, 0.375):
                    live = s.live(engine=engine)
                    for row in self.frame(x, y).to_dict("records"):
                        step = live.update(**row)
                        self.assertEqual(step.unfilled, [], (engine, x, y))
                        for f in step.expected_fills:
                            self.assertEqual(f["requested"], f["qty"], (engine, x, y))

    def test_every_id_was_listed(self):
        for sleeves in (None, 2):
            s = self.program(sleeves)
            for x, y in ((0.625, 0.75), (0.75, 1.125), (1.375, 0.875), (2.125, 6.375), (3.0, 0.875), (7.375, 1.625)):
                df = self.frame(x, y)
                run = self.run_it(s, df if sleeves is None else two(df))
                self.assertEqual(fills_nobody_listed(run), [], (sleeves, x, y))

    def test_unfilled_is_what_the_broker_carries(self):
        """Random volumes, both engines, one instrument and a panel: an exit is listed exactly when it left a position,
        and the last one listed was cut by exactly what is held."""
        cut = whole = 0
        for seed in range(30):
            rng = np.random.default_rng(seed)
            n = 80
            c = 100.0 + np.cumsum(rng.integers(-8, 9, n)) / 8.0
            o = np.r_[c[:1], c[:-1]]
            go = rng.choice([-1.0, 0, 0, 1.0], n)
            df = pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.25, "low": np.minimum(o, c) - 0.25, "close": c,
                               "volume": rng.choice([0.0, 100.0, 300.0, 1e5, 1e5], n), "go": go,
                               "out": (rng.random(n) < 0.2).astype(float),
                               "sl": c - np.where(go < 0, -1.0, 1.0) * rng.integers(3, 50, n) / 8.0},
                              index=pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC"))
            sleeves = 2 if seed % 3 == 0 else None
            s = self.program(sleeves)
            live = s.live(engine=("python", weir.engine())[seed % 2], **({"universe": ["A"]} if sleeves else {}))
            held = 0.0
            for t, row in zip(df.index, df.to_dict("records")):
                step = live.update(t, {"A": row}).steps["A"] if sleeves else live.update(**row)
                now = step.values["position"]
                exits = [u for u in step.unfilled if u["kind"] != "entry"]
                entered = not math.isnan(step.values["entry_price"])
                # forwards from the position before, as the broker went: at most one exit here, before any entry
                left = 0.0 if entered or held == 0.0 else now
                due = step.values["exit_reason"] != 0.0
                self.assertEqual(len(exits), int(due and left != 0.0), (seed, t))
                for u in exits:
                    self.assertEqual((u["cut"], u["filled"] == 0.0 or u["filled"] * held < 0.0), (-left, True))
                    self.assertEqual(step.values["next_exit"], 1.0)
                    cut += 1
                whole += due and left == 0.0
                held = now
            self.assertEqual(fills_nobody_listed(self.run_it(s, two(df) if sleeves else df)), [], seed)
        self.assertGreater(cut, 100)
        self.assertGreater(whole, 100)


if __name__ == "__main__":
    unittest.main()
