"""The bull flag's shadow run (case-studies/bull-flag/shadow.py), with injected fetchers: no network.

The live API must give the backtest's trades bit for bit, a replayed day must give study.py's trades for that
day, non-sessions are skipped with Weir's NYSE calendar, re-running a day replaces its rows, and a change to
the rules is refused. With the study's cached download (case-studies/bull-flag/data/, git-ignored), the same
checks also run on every day the study traded; without it those tests are skipped.
"""

import contextlib
import datetime as dt
import importlib.util
import io
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.join(HERE, "..", "case-studies", "bull-flag")


def _load(name, path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


SH = _load("bull_flag_shadow", os.path.join(STUDY, "shadow.py"))
T = _load("test_bull_flag", os.path.join(HERE, "test_bull_flag.py"))   # its synthetic Yahoo-like bars
S, P = SH.S, SH.P

try:
    SH.calendar()
    HAVE_CALENDAR = True
except Exception:  # noqa: BLE001  exchange_calendars isn't installed
    HAVE_CALENDAR = False
needs_calendar = unittest.skipUnless(HAVE_CALENDAR, "needs exchange_calendars (pip install exchange_calendars)")
HAVE_CACHE = os.path.exists(os.path.join(S.DATA, "bars_5m.pkl")) and os.path.exists(os.path.join(S.DATA, "bars_1m.pkl"))
NOW = pd.Timestamp("2026-04-01 12:00", tz="UTC")
NO_SPLITS = pd.DataFrame(columns=["symbol", "date", "ratio"])


def synthetic():
    """15 sessions (2 to 20 March 2026) of two stocks, 5-minute and 1-minute bars, with flags on gap days."""
    b5 = T.history(days=15, gappers={("AAA", 12): dict(gap=0.3, vol=20000.0, flag_at=10),
                                     ("BBB", 12): dict(gap=0.25, vol=30000.0, flag_at=30),
                                     ("AAA", 13): dict(gap=0.6, vol=30000.0, flag_at=20)})
    b1 = T.history(days=15, minutes=1, gappers={("AAA", 12): dict(gap=0.3, vol=4000.0, flag_at=50),
                                                ("BBB", 12): dict(gap=0.25, vol=6000.0, flag_at=150),
                                                ("AAA", 13): dict(gap=0.6, vol=6000.0, flag_at=100)})
    return b5, b1


class Fake:
    """A fetcher over fixed bars; records the days it was asked for."""

    def __init__(self, b5, b1):
        self.b5, self.b1, self.asked = b5, b1, []
        self.d5, self.d1 = S.ny(b5.index.get_level_values(0))[2], S.ny(b1.index.get_level_values(0))[2]

    def __call__(self, day):
        self.asked.append(day)
        return SH.DayData(day, self.b1[self.d1 == day], self.b5[self.d5 <= day], NO_SPLITS, 2, 2, "test")


def run(day, fetch, ledger, **kw):
    """run_day, quiet: (exit code, what it printed)."""
    buf = io.StringIO()
    code = SH.run_day(day, fetch, ledger, now=kw.pop("now", NOW), say=lambda s="": buf.write(s + "\n"),
                      control_runs=kw.pop("control_runs", 10), **kw)
    return code, buf.getvalue()


def files(ledger) -> dict:
    out = {}
    for name in ("ledger.csv", "days.csv", "control.csv"):
        p = os.path.join(ledger, name)
        out[name] = open(p, "rb").read() if os.path.exists(p) else None
    return out


def study_trades(b5, b1, tf, variant="pattern", costs=SH.COST, first_day=None):
    """study.py's whole run on a timeframe: every stock-day of the history on the stacked clock."""
    ses = S.Sessions(b5)
    bars = b5 if tf == "5m" else b1
    long, _ = S.eligible_panel(S.stock_days(bars, S.TIMEFRAMES[tf], ses, first_day=first_day))
    return S.trade_table(S.backtest(long, variant, costs), long), long


class LiveEqualsBacktest(unittest.TestCase):
    """The live API, bar by bar, against Weir's backtest of the same bars."""

    @classmethod
    def setUpClass(cls):
        cls.b5, cls.b1 = synthetic()
        cls.day = dt.date(2026, 3, 18)
        cls.cands = SH.stock_days(Fake(cls.b5, cls.b1)(cls.day))

    def test_every_variant_and_cost_on_both_timeframes(self):
        for tf in S.TIMEFRAMES:
            for variant in S.VARIANTS:
                for costs in S.COSTS:
                    run_ = SH.live_run(SH.real_clock(self.cands[tf]), variant, costs)
                    self.assertEqual(run_.open, {})
                    self.assertEqual(SH.check_backtest_of_log(run_), [], (tf, variant, costs))
                    st = SH.study_backtest(self.cands[tf], variant, costs)
                    self.assertEqual(SH._same_trades(run_.trades, st["trades"]), [], (tf, variant, costs))
                    self.assertGreater(len(run_.trades), 0, (tf, variant, costs))

    def test_live_sees_the_bars_in_time_order_with_delisting_on_the_last_bar(self):
        frame = SH.real_clock(self.cands["5m"])
        ts = frame.index.get_level_values(0)
        self.assertTrue(ts.is_monotonic_increasing)
        self.assertEqual(ts.tz_convert(S.TZ).min().hour, 4)          # pre-market bars from 04:00
        last = frame.groupby(level="instrument")["_delist"].apply(lambda x: list(x.to_numpy()))
        for flags in last:
            self.assertEqual(flags[-1], 1.0)
            self.assertEqual(sum(flags), 1.0)

    def test_the_control_puts_random_entries_on_the_traded_stock_days(self):
        st = SH.study_backtest(self.cands["5m"], "pattern")
        runs = SH.control(st, "5m pattern", self.day, 20)
        self.assertEqual(len(runs), 20)
        n = len(st["trades"])
        self.assertTrue(all(r[3] == n for r in runs))                 # as many entries as the day really had
        self.assertGreater(len({r[1] for r in runs}), 1)              # and they differ from run to run
        self.assertEqual(runs, SH.control(st, "5m pattern", self.day, 20))   # seeded by the day

    def test_a_difference_is_caught(self):
        run_ = SH.live_run(SH.real_clock(self.cands["5m"]), "pattern")
        run_.trades.loc[0, "pnl"] = np.nextafter(run_.trades.loc[0, "pnl"], np.inf)    # one bit
        self.assertEqual(SH.check_backtest_of_log(run_), ["trades: pnl"])


class Replay(unittest.TestCase):
    """A past day through shadow.py, with an injected fetcher, gives study.py's trades for that day."""

    def setUp(self):
        self.b5, self.b1 = synthetic()
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)

    @needs_calendar
    def test_replayed_days_match_the_study(self):
        fetch = Fake(self.b5, self.b1)
        for day in (dt.date(2026, 3, 18), dt.date(2026, 3, 19)):
            code, out = run(day, fetch, self.dir)
            self.assertEqual(code, 0, out)
            self.assertIn("live == backtest, bit for bit", out)
        led = SH._read(os.path.join(self.dir, "ledger.csv"), SH.LEDGER_COLS)
        for variant, (tf, sv) in SH.HEADLINE.items():
            tr, long = study_trades(self.b5, self.b1, tf, sv)
            real = long["real_time"]
            mine = led[led["variant"] == variant].reset_index(drop=True)
            self.assertEqual(len(mine), len(tr), variant)
            self.assertGreater(len(tr), 0)
            for _, r in tr.iterrows():
                sym, day = r["instrument"].split(" ")
                at = pd.Timestamp(real.loc[(r["entry_time"], r["instrument"])]).tz_convert(S.TZ).strftime("%H:%M")
                row = mine[(mine["date"] == day) & (mine["symbol"] == sym) & (mine["entry_time"] == at)]
                self.assertEqual(len(row), 1, (variant, r["instrument"]))
                row = row.iloc[0]
                for col, want in (("entry_price", r["entry_price"]), ("exit_price", r["exit_price"]),
                                  ("pnl", r["pnl"]), ("R", r["R"]), ("stop", r["stop"]), ("qty", abs(r["qty"]))):
                    self.assertEqual(float(row[col]), float(want), (variant, col))   # exact: CSV keeps every digit
                self.assertEqual(row["reason"], r["reason"])
        days = pd.read_csv(os.path.join(self.dir, "days.csv"), dtype={"date": str})
        self.assertEqual(list(days["date"]), ["2026-03-18", "2026-03-19"])
        self.assertTrue(days["live_equals_backtest"].all())
        self.assertEqual(set(days["fingerprint"]), {SH.fingerprint()})

    @needs_calendar
    def test_rerunning_a_day_is_idempotent_and_says_so(self):
        fetch = Fake(self.b5, self.b1)
        run(dt.date(2026, 3, 18), fetch, self.dir)
        run(dt.date(2026, 3, 19), fetch, self.dir)
        before = files(self.dir)
        code, out = run(dt.date(2026, 3, 18), fetch, self.dir)
        self.assertEqual(code, 0)
        self.assertIn("2026-03-18 was already in the ledger: replaced its rows", out)
        self.assertEqual(files(self.dir), before)
        code, out = run(dt.date(2026, 3, 19), fetch, self.dir)
        self.assertEqual(files(self.dir), before)
        days = pd.read_csv(os.path.join(self.dir, "days.csv"), dtype={"date": str})
        self.assertEqual(list(days["date"]), ["2026-03-18", "2026-03-19"])   # one row per session

    @needs_calendar
    def test_a_fingerprint_change_is_refused(self):
        fetch = Fake(self.b5, self.b1)
        self.assertEqual(run(dt.date(2026, 3, 18), fetch, self.dir)[0], 0)
        before = files(self.dir)
        old = P.RETRACE_MAX
        P.RETRACE_MAX = 0.6
        try:
            self.assertNotEqual(SH.fingerprint(), pd.read_csv(os.path.join(self.dir, "days.csv"))["fingerprint"][0])
            code, out = run(dt.date(2026, 3, 19), fetch, self.dir)
        finally:
            P.RETRACE_MAX = old
        self.assertEqual(code, 2)
        self.assertIn("REFUSED", out)
        self.assertEqual(files(self.dir), before)
        self.assertEqual(fetch.asked, [dt.date(2026, 3, 18)])          # refused before any download
        self.assertEqual(run(dt.date(2026, 3, 19), fetch, self.dir)[0], 0)   # the rules restored: it appends

    def test_fingerprint_covers_code_and_parameters_but_not_comments(self):
        def a(x):
            return x + 1     # a comment

        def b(x):
            # another comment

            return x + 1

        def c(x):
            return x + 2

        self.assertEqual(SH._code(a).replace("a (", "b ("), SH._code(b))
        self.assertNotEqual(SH._code(b), SH._code(c).replace("c (", "b ("))
        fp = SH.fingerprint()
        self.assertEqual(len(fp), 16)
        old = SH.COST
        try:
            SH.COST = "0.2%"
            self.assertNotEqual(SH.fingerprint(), fp)
        finally:
            SH.COST = old
        self.assertEqual(SH.fingerprint(), fp)
        self.assertIn(P.bull_flag, SH.RULE_FUNCS)
        self.assertIn(S.stock_filter, SH.RULE_FUNCS)

    @needs_calendar
    def test_a_parity_failure_stops_the_run_loudly_and_writes_nothing(self):
        old = SH.check_backtest_of_log
        SH.check_backtest_of_log = lambda r: ["column position"]
        try:
            code, out = run(dt.date(2026, 3, 18), Fake(self.b5, self.b1), self.dir)
        finally:
            SH.check_backtest_of_log = old
        self.assertEqual(code, 1)
        self.assertIn("WEIR BUG: LIVE != BACKTEST", out)
        self.assertEqual(files(self.dir), {"ledger.csv": None, "days.csv": None, "control.csv": None})

    @needs_calendar
    def test_a_network_failure_exits_non_zero(self):
        def down(day):
            raise SH.FetchError("ConnectionError: no route to host")

        code, out = run(dt.date(2026, 3, 18), down, self.dir)
        self.assertEqual(code, 3)
        self.assertIn("NETWORK/DATA FAILURE", out)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "days.csv")))

    @unittest.skipUnless(importlib.util.find_spec("requests"), "needs requests")
    def test_yahoo_errors_become_fetch_errors(self):
        import requests
        y = SH.Yahoo.__new__(SH.Yahoo)
        y.now, y.full, y.F = pd.Timestamp("2026-12-06", tz="UTC"), False, None

        def boom(day):
            raise requests.ConnectionError("proxy refused")

        y.quick_scan = boom
        with self.assertRaises(SH.FetchError):
            y(dt.date(2026, 12, 4))
        with self.assertRaisesRegex(SH.FetchError, "30 days"):
            y(dt.date(2026, 10, 1))

    @needs_calendar
    def test_report_counts_nothing_until_approved(self):
        fetch = Fake(self.b5, self.b1)
        for d in (18, 19, 20):
            run(dt.date(2026, 3, d), fetch, self.dir, control_runs=20)
        buf = io.StringIO()
        out = SH.report(self.dir, say=lambda s="": buf.write(s + "\n"))
        self.assertIn("NOT APPROVED", buf.getvalue())
        self.assertEqual(out["5m pattern"]["sessions"], 3)
        self.assertEqual(out["5m pattern"]["trades"], 3)
        self.assertIsNone(out["5m pattern"]["verdict"])
        old = SH.COUNT_FROM, SH.STOP_SESSIONS
        SH.COUNT_FROM, SH.STOP_SESSIONS = "2026-03-19", 2
        try:
            out = SH.report(self.dir, say=lambda s="": None)
        finally:
            SH.COUNT_FROM, SH.STOP_SESSIONS = old
        self.assertEqual(out["5m pattern"]["sessions"], 2)              # from the approval on
        self.assertTrue(out["5m pattern"]["stopped"])
        self.assertTrue(out["5m pattern"]["verdict"].startswith(("EDGE", "NO EDGE")))


@needs_calendar
class Sessions(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)

    def test_weekends_and_holidays_are_skipped(self):
        fetch = Fake(*synthetic())
        for day in (dt.date(2026, 12, 5), dt.date(2026, 12, 6),          # a Saturday and a Sunday
                    dt.date(2026, 11, 26), dt.date(2026, 12, 25),        # Thanksgiving, Christmas
                    dt.date(2027, 1, 1), dt.date(2026, 7, 3)):           # New Year's Day; 4 July observed on a Friday
            code, out = run(day, fetch, self.dir, now=pd.Timestamp("2027-02-01", tz="UTC"))
            self.assertEqual(code, 0, day)
            self.assertIn("not a session", out)
        self.assertEqual(fetch.asked, [])
        self.assertEqual(files(self.dir), {"ledger.csv": None, "days.csv": None, "control.csv": None})

    def test_the_default_day_is_the_latest_completed_session(self):
        at = lambda s: SH.latest_session(pd.Timestamp(s, tz="America/New_York").tz_convert("UTC"))  # noqa: E731
        self.assertEqual(at("2026-12-06 12:00"), dt.date(2026, 12, 4))      # Sunday: Friday's
        self.assertEqual(at("2026-12-04 15:59"), dt.date(2026, 12, 3))      # before the close: the day before
        self.assertEqual(at("2026-12-04 16:00"), dt.date(2026, 12, 4))
        self.assertEqual(at("2026-11-27 13:30"), dt.date(2026, 11, 27))     # the early close after Thanksgiving
        self.assertEqual(at("2026-11-27 09:00"), dt.date(2026, 11, 25))     # Thanksgiving is skipped

    def test_a_session_that_has_not_closed_is_not_run(self):
        fetch = Fake(*synthetic())
        code, out = run(dt.date(2026, 3, 18), fetch, self.dir, now=pd.Timestamp("2026-03-18 15:00", tz="UTC"))
        self.assertEqual(code, 3)
        self.assertEqual(fetch.asked, [])


@unittest.skipUnless(HAVE_CACHE and HAVE_CALENDAR, "needs the study's download (python fetch_data.py) and "
                                                   "exchange_calendars")
class StudyDays(unittest.TestCase):
    """The study's cached days (data/): every day of both timeframes through the live API equals the backtest,
    and the ledger holds the study's trades for each day."""

    @classmethod
    def setUpClass(cls):
        cls.cache = SH.Cached()
        cls.dir = tempfile.mkdtemp()
        cls.study = {}
        b5 = cls.cache.b5
        ses = S.Sessions(b5, S.Splits(cls.cache.splits))
        for variant, (tf, sv) in SH.HEADLINE.items():
            bars = b5 if tf == "5m" else cls.cache.b1
            first = cls.cache.days("1m")[0] if tf == "1m" else None
            long, _ = S.eligible_panel(S.stock_days(bars, S.TIMEFRAMES[tf], ses, first_day=first))
            cls.study[variant] = S.trade_table(S.backtest(long, sv, SH.COST), long)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir)

    def test_every_study_day(self):
        days = sorted(set(self.cache.days("5m")) | set(self.cache.days("1m")))
        for day in days:
            code, out = run(day, self.cache, self.dir, now=pd.Timestamp("2026-12-07", tz="UTC"), control_runs=0)
            self.assertEqual(code, 0, f"{day}\n{out}")
        led = SH._read(os.path.join(self.dir, "ledger.csv"), SH.LEDGER_COLS)
        for variant, (tf, _) in SH.HEADLINE.items():
            tr = self.study[variant]
            trade_days = {str(d) for d in self.cache.days(tf)}
            mine = led[(led["variant"] == variant) & led["date"].isin(trade_days)]
            self.assertEqual(len(mine), len(tr), variant)
            want = sorted(zip(tr["instrument"].str.split(" ").str[1], tr["instrument"].str.split(" ").str[0],
                              tr["entry_price"], tr["exit_price"], tr["pnl"]))
            got = sorted(zip(mine["date"], mine["symbol"], mine["entry_price"], mine["exit_price"], mine["pnl"]))
            self.assertEqual(got, want, variant)


if __name__ == "__main__":
    unittest.main()
