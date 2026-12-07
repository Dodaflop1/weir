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
import json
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

    def test_a_one_bit_difference_in_any_broker_column_or_the_account_is_caught(self):
        run_ = SH.live_run(SH.real_clock(self.cands["5m"]), "pattern")
        for col in ("position", "equity", "stop"):
            r = SH.LiveRun(run_.strategy, run_.log, run_.values.copy(), run_.equity, run_.trades, run_.open)
            j = r.values.columns.get_loc(col)
            i = int(np.flatnonzero(np.isfinite(r.values[col].to_numpy(dtype=float)))[-1])
            r.values.iloc[i, j] = np.nextafter(r.values.iloc[i, j], np.inf)
            self.assertEqual(SH.check_backtest_of_log(r), [f"column {col}"], col)
        eq = run_.equity.copy()
        eq.iloc[-1] = np.nextafter(eq.iloc[-1], np.inf)
        r = SH.LiveRun(run_.strategy, run_.log, run_.values, eq, run_.trades, run_.open)
        self.assertEqual(SH.check_backtest_of_log(r), ["account equity"])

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
        self.assertEqual(code, SH.EXIT_REFUSED)
        self.assertIn("REFUSED", out)
        self.assertEqual(files(self.dir), before)
        self.assertEqual(fetch.asked, [dt.date(2026, 3, 18)])          # refused before any download
        self.assertEqual(run(dt.date(2026, 3, 19), fetch, self.dir)[0], 0)   # the rules restored: it appends

    def test_fingerprint_covers_every_source_file_but_not_comments(self):
        texts = SH.source_texts()
        self.assertTrue({"pattern.py", "study.py", "fetch_data.py", "shadow.py", "weir.research.stats"} <= set(texts))
        fp = SH.fingerprint(texts)
        self.assertEqual(fp, SH.fingerprint())
        self.assertEqual(len(fp), 16)
        for name, text in texts.items():
            commented = {**texts, name: text + "\n# a new comment\n\n   \n"}
            self.assertEqual(SH.fingerprint(commented), fp, name)
            code = {**texts, name: text.replace("\n", "\n_EXTRA = 1\n", 1)}
            self.assertNotEqual(SH.fingerprint(code), fp, name)
        # the pin's own line is left out, so pinning doesn't change what is pinned
        self.assertNotIn(SH.PINNED_FINGERPRINT, texts["shadow.py"])
        old = SH.COST
        try:
            SH.COST = "0.2%"
            self.assertNotEqual(SH.fingerprint(), fp)
        finally:
            SH.COST = old
        self.assertEqual(SH.fingerprint(), fp)

    def test_every_research_function_the_statistics_call_is_hashed(self):
        """stats delegates to _stats (since #95): a function it reaches but the fingerprint misses would let the
        Sharpe or Lo's bound change under the same fingerprint."""
        import ast
        import textwrap
        from weir import research
        texts = SH.source_texts()
        self.assertIn("weir.research._stats", texts)
        for key in [k for k in texts if k.startswith("weir.research.")]:
            tree = ast.parse(textwrap.dedent(texts[key]))
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    fn = getattr(research, node.id, None)
                    if callable(fn) and getattr(fn, "__module__", None) == research.__name__:
                        self.assertIn(f"weir.research.{node.id}", texts, f"{key} calls {node.id}")

    def test_the_stripped_sources_are_the_same_on_every_python_found(self):
        """Python 3.12 tokenizes f-strings differently: hashing tokens gave 3.11 another fingerprint."""
        import hashlib
        import inspect
        import shutil
        import subprocess
        texts = SH.source_texts()
        want = hashlib.sha256("\n".join(SH._strip(texts[k]) for k in sorted(texts)).encode()).hexdigest()
        script = ("import io, sys, tokenize, hashlib, json\n" + inspect.getsource(SH._strip)
                  + "texts = json.load(sys.stdin)\n"
                  + "print(hashlib.sha256('\\n'.join(_strip(texts[k]) for k in sorted(texts)).encode()).hexdigest())")
        found = 0
        for v in ("3.11", "3.12", "3.13", "3.14"):
            exe = shutil.which(f"python{v}")
            if not exe:
                continue
            r = subprocess.run([exe, "-c", script], input=json.dumps(texts), capture_output=True, text=True)
            if r.returncode == 0:
                found += 1
                self.assertEqual(r.stdout.strip(), want, v)
        self.assertGreaterEqual(found, 0)

    def test_a_missing_package_exits_4(self):
        import subprocess
        code = ("import sys, runpy; sys.modules['pandas'] = None; sys.argv = ['shadow.py', '--fingerprint']; "
                f"runpy.run_path({os.path.join(STUDY, 'shadow.py')!r}, run_name='__main__')")
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 4, r.stderr)
        self.assertIn("MISSING PACKAGE", r.stdout)

    @needs_calendar
    def test_days_csv_records_setups_not_trades(self):
        real = SH.study_backtest

        def more(cands, variant, costs=SH.COST):
            st = real(cands, variant, costs)
            st["setups"] += 5                           # setups that didn't become trades
            return st

        SH.study_backtest = more
        try:
            self.assertEqual(run(dt.date(2026, 3, 18), Fake(self.b5, self.b1), self.dir)[0], 0)
        finally:
            SH.study_backtest = real
        days = SH._read(os.path.join(self.dir, "days.csv"), SH.DAY_COLS).iloc[0]
        for v in SH.HEADLINE:
            self.assertEqual(days[f"setups_{v}"], days[f"trades_{v}"] + 5, v)

    @needs_calendar
    def test_a_parity_failure_stops_the_run_loudly_and_writes_nothing(self):
        old = SH.check_backtest_of_log
        SH.check_backtest_of_log = lambda r: ["column position"]
        try:
            code, out = run(dt.date(2026, 3, 18), Fake(self.b5, self.b1), self.dir)
        finally:
            SH.check_backtest_of_log = old
        self.assertEqual(code, SH.EXIT_PARITY)
        self.assertIn("WEIR BUG: LIVE != BACKTEST", out)
        self.assertEqual(files(self.dir), {"ledger.csv": None, "days.csv": None, "control.csv": None})

    @needs_calendar
    def test_a_network_failure_exits_non_zero(self):
        def down(day):
            raise SH.FetchError("ConnectionError: no route to host")

        code, out = run(dt.date(2026, 3, 18), down, self.dir)
        self.assertEqual(code, SH.EXIT_DATA)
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
    def test_sessions_before_count_from_are_not_counted(self):
        fetch = Fake(self.b5, self.b1)
        for d in (18, 19):
            run(dt.date(2026, 3, d), fetch, self.dir)
        buf = io.StringIO()
        # a fixed clock before COUNT_FROM: after its session closes, the report counts it (as lost, with no row)
        now = pd.Timestamp("2026-12-04 18:00", tz=SH.TZ)
        self.assertEqual(SH.report(self.dir, say=lambda s="": buf.write(s + "\n"), now=now), {})
        self.assertIn("2 sessions before 2026-12-07", buf.getvalue())
        self.assertIn("no counted sessions yet", buf.getvalue())

    @needs_calendar
    def test_a_run_against_the_study_that_differs_by_one_bit_is_caught(self):
        real = SH.study_backtest

        def off(cands, variant, costs=SH.COST):
            st = real(cands, variant, costs)
            if len(st["trades"]):
                st["trades"].loc[0, "pnl"] = np.nextafter(st["trades"].loc[0, "pnl"], np.inf)
            return st

        SH.study_backtest = off
        pin, SH.PINNED_FINGERPRINT = SH.PINNED_FINGERPRINT, None
        try:
            SH.PINNED_FINGERPRINT = SH.fingerprint()      # the patched code is fingerprinted too: pin it
            code, out = run(dt.date(2026, 3, 18), Fake(self.b5, self.b1), self.dir)
        finally:
            SH.study_backtest, SH.PINNED_FINGERPRINT = real, pin
        self.assertEqual(code, SH.EXIT_PARITY)
        self.assertIn("live vs study.py's backtest: pnl", out)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "days.csv")))

    @needs_calendar
    def test_a_rerun_keeps_the_replaced_rows_in_revisions(self):
        fetch = Fake(self.b5, self.b1)
        run(dt.date(2026, 3, 18), fetch, self.dir)
        led = open(os.path.join(self.dir, "ledger.csv")).read()
        code, out = run(dt.date(2026, 3, 18), fetch, self.dir, reason="data revised")
        rev = SH._read(os.path.join(self.dir, "revisions.csv"), SH.REVISION_COLS)
        self.assertEqual(set(rev["reason"]), {"data revised"})
        self.assertEqual(sorted(rev["file"].unique()), ["control.csv", "days.csv", "ledger.csv"])
        self.assertEqual((rev["file"] == "ledger.csv").sum(), led.count("2026-03-18,"))
        run(dt.date(2026, 3, 18), fetch, self.dir)
        self.assertEqual(len(SH._read(os.path.join(self.dir, "revisions.csv"), SH.REVISION_COLS)), 2 * len(rev))

    @needs_calendar
    def test_a_held_lock_fails_fast_and_a_dead_runs_lock_file_does_not(self):
        fetch = Fake(self.b5, self.b1)
        with SH.lock(self.dir):                            # another run holds it
            code, out = run(dt.date(2026, 3, 18), fetch, self.dir)
        self.assertEqual(code, SH.EXIT_LOCKED)
        self.assertEqual(fetch.asked, [])
        self.assertTrue(os.path.exists(os.path.join(self.dir, ".lock")))   # the file stays, unlocked
        self.assertEqual(run(dt.date(2026, 3, 18), fetch, self.dir)[0], 0)
        if os.name == "nt":                                 # below: POSIX flock and file modes
            return
        # a run killed with SIGKILL while holding the lock: the next run goes ahead
        import subprocess
        k = subprocess.Popen([sys.executable, "-c", "import sys, fcntl, os, time; f = open(sys.argv[1], 'a+'); "
                              "fcntl.flock(f.fileno(), fcntl.LOCK_EX); print('locked', flush=True); time.sleep(60)",
                              os.path.join(self.dir, ".lock")], stdout=subprocess.PIPE, text=True)
        self.assertEqual(k.stdout.readline().strip(), "locked")
        self.assertEqual(run(dt.date(2026, 3, 19), fetch, self.dir)[0], SH.EXIT_LOCKED)
        k.kill()
        k.wait()
        self.assertEqual(run(dt.date(2026, 3, 19), fetch, self.dir)[0], 0)
        self.assertFalse([f for f in os.listdir(self.dir) if f.endswith(".tmp")])
        mode = os.stat(os.path.join(self.dir, "days.csv")).st_mode & 0o777
        self.assertEqual(mode, 0o644)

    @needs_calendar
    def test_a_rerun_killed_before_days_csv_leaves_the_old_run_whole(self):
        fetch = Fake(self.b5, self.b1)
        run(dt.date(2026, 3, 18), fetch, self.dir)
        days0, led0, ctl0 = SH.load(self.dir)
        p = os.path.join(self.dir, "ledger.csv")
        led = SH._read(p, SH.LEDGER_COLS)
        # the re-run replaced ledger.csv (new run id, one more trade) and was killed before days.csv
        new = pd.concat([led, led.iloc[:1]]).assign(run_id="2026-03-19T00:00:00.000000Z", pnl=1.0)
        new.to_csv(p, index=False)
        days, l2, c2 = SH.load(self.dir)
        self.assertEqual(len(l2), 0)                        # the new rows don't match days.csv's run: ignored
        new = pd.concat([led, new])                         # (and when both are present, only the old run counts)
        new.to_csv(p, index=False)
        days, l2, c2 = SH.load(self.dir)
        self.assertEqual(l2.reset_index(drop=True).to_csv(), led0.reset_index(drop=True).to_csv())
        run(dt.date(2026, 3, 19), fetch, self.dir)          # the next run drops them
        self.assertNotIn("2026-03-19T00:00:00.000000Z", set(SH._read(p, SH.LEDGER_COLS)["run_id"]))

    @needs_calendar
    def test_rows_of_a_write_cut_short_are_ignored_and_dropped(self):
        fetch = Fake(self.b5, self.b1)
        run(dt.date(2026, 3, 18), fetch, self.dir)
        p = os.path.join(self.dir, "ledger.csv")
        led = SH._read(p, SH.LEDGER_COLS)
        orphan = led.assign(date="2026-03-19")            # trades of a day whose days.csv row never landed
        pd.concat([led, orphan]).to_csv(p, index=False)
        days, l2, _ = SH.load(self.dir)
        self.assertEqual(set(l2["date"]), {"2026-03-18"})
        run(dt.date(2026, 3, 20), fetch, self.dir)
        self.assertNotIn("2026-03-19", set(SH._read(p, SH.LEDGER_COLS)["date"]))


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

    def test_the_default_on_a_weekend_or_holiday_is_not_a_session(self):
        fetch = Fake(*synthetic())
        for now in ("2026-12-05 18:00", "2026-12-25 22:00"):        # a Saturday, Christmas
            code, out = run(None, fetch, self.dir, now=pd.Timestamp(now, tz="UTC"))
            self.assertEqual(code, 0)
            self.assertIn("not a session", out)
        self.assertEqual(fetch.asked, [])
        code, out = run(None, fetch, self.dir, now=pd.Timestamp("2026-03-18 21:00", tz="UTC"))
        self.assertEqual((code, fetch.asked), (0, [dt.date(2026, 3, 18)]))   # after the close: that day

    def test_a_session_that_has_not_closed_is_not_run(self):
        fetch = Fake(*synthetic())
        code, out = run(dt.date(2026, 3, 18), fetch, self.dir, now=pd.Timestamp("2026-03-18 15:00", tz="UTC"))
        self.assertEqual(code, 3)
        self.assertEqual(fetch.asked, [])


@contextlib.contextmanager
def prereg(**changes):
    """A pre-registration with some constants changed, pinned to its own fingerprint (as if approved so)."""
    old = {k: getattr(SH, k) for k in changes}
    pin = SH.PINNED_FINGERPRINT
    try:
        for k, v in changes.items():
            setattr(SH, k, v)
        SH.PINNED_FINGERPRINT = SH.fingerprint()
        yield
    finally:
        for k, v in old.items():
            setattr(SH, k, v)
        SH.PINNED_FINGERPRINT = pin


class Prereg(unittest.TestCase):
    def test_the_fingerprint_is_pinned_in_shadow_py_and_the_readme(self):
        self.assertEqual(SH.fingerprint(), SH.PINNED_FINGERPRINT)
        with open(os.path.join(STUDY, "README.md"), encoding="utf-8") as f:
            self.assertIn(f"`{SH.PINNED_FINGERPRINT}`", f.read())

    def test_every_pre_registered_number_is_in_the_fingerprint(self):
        fp = SH.fingerprint()
        bump = lambda v: (tuple(x + 1 for x in v) if isinstance(v, tuple) else str(dt.date.fromisoformat(v)  # noqa: E731
                          + dt.timedelta(days=1)) if isinstance(v, str) else v + 1)
        for name in ("HISTORY_DAYS", "COUNT_FROM", "STOP_SESSIONS", "STOP_SETUPS", "CONTROL_PCT", "CONTROL_RUNS",
                     "QUICK_GAIN", "QUICK_PRICE", "EMPTY_MAX", "QUICK_MISSING_MAX", "BOOT"):
            value = bump(getattr(SH, name))                     # any change, not one chosen value
            old = getattr(SH, name)
            setattr(SH, name, value)
            try:
                self.assertNotEqual(SH.fingerprint(), fp, name)
            finally:
                setattr(SH, name, old)
        for mod, name, value in ((S, "SEED", 1), (S, "RVOL_MIN", 4.0), (P, "FLAG_MAX", 5)):
            old = getattr(mod, name)
            setattr(mod, name, value)
            try:
                self.assertNotEqual(SH.fingerprint(), fp, name)
            finally:
                setattr(mod, name, old)
        self.assertEqual(SH.fingerprint(), fp)

    def test_the_cost_numbers_not_only_its_label(self):
        fp = SH.fingerprint()
        old = S.COSTS[SH.COST]
        S.COSTS[SH.COST] = S.Costs(commission_per_unit=0.02)      # the same label, 2 cents a share
        try:
            self.assertNotEqual(SH.fingerprint(), fp)
        finally:
            S.COSTS[SH.COST] = old
        self.assertEqual(SH.fingerprint(), fp)

    @needs_calendar
    def test_a_run_under_unpinned_rules_is_refused_even_on_an_empty_ledger(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        old = SH.STOP_SETUPS
        SH.STOP_SETUPS = 150
        try:
            fetch = Fake(*synthetic())
            code, out = run(dt.date(2026, 3, 18), fetch, d)
        finally:
            SH.STOP_SETUPS = old
        self.assertEqual(code, SH.EXIT_REFUSED)
        self.assertIn("not the pre-registered", out)
        self.assertEqual(fetch.asked, [])


# --- the universe, with a fake Yahoo ---------------------------------------------------------------------------
class FakeYahooF:
    """Stands in for fetch_data: a screener answer and chart requests served from synthetic bars."""
    PAUSE = 0.0

    def __init__(self, quotes=None, bars5=None, bars1=None, total=None):
        self.quotes, self.bars5, self.bars1 = quotes, bars5, bars1
        self.total = total
        self.charts = []

    def universe(self, s, fields=(), price=None):
        u = self.quotes.copy()
        u.attrs.update(total=self.total if self.total is not None else len(u), listed=len(u))
        return u

    def chart(self, s, sym, interval, **params):
        self.charts.append((sym, interval))
        b = self.bars5 if interval == "5m" else self.bars1
        if b is None or sym not in set(b.index.get_level_values("symbol")):
            return T.day_bars(dt.date(2026, 3, 18)).iloc[:0], []
        return b.xs(sym, level="symbol"), []


def yahoo(F, now="2026-03-19 02:00"):
    y = SH.Yahoo.__new__(SH.Yahoo)
    y.F, y.s, y.say, y.full, y.why_full = F, None, (lambda s="": None), False, None
    y.now = pd.Timestamp(now, tz="UTC")
    return y


def quotes(rows, day=dt.date(2026, 3, 18)):
    """Screener rows: (symbol, high, low, previous close[, quote day])."""
    t = lambda d: int(pd.Timestamp(d).tz_localize(S.TZ).value // 10**9) + 16 * 3600   # noqa: E731  at 16:00
    return pd.DataFrame([{"symbol": r[0], "exchange": "NMS", "regularMarketDayHigh": r[1], "regularMarketDayLow": r[2],
                          "regularMarketPreviousClose": r[3], "regularMarketTime": t(r[4] if len(r) > 4 else day)}
                         for r in rows])


class Universe(unittest.TestCase):
    DAY = dt.date(2026, 3, 18)

    def test_the_screener_keeps_highs_5pct_up_inside_1_to_25_dollars(self):
        q = quotes([("UPHI", 10.6, 9.0, 10.0),     # high 6% up, low under the previous close: kept
                    ("FLAT", 10.4, 10.0, 10.0),    # high 4% up: dropped
                    ("DEAR", 40.0, 30.0, 30.0),    # range over $25: dropped
                    ("PENY", 0.9, 0.5, 0.5),       # high under $1: dropped
                    ("EDGE", 26.0, 25.0, 20.0)])   # low exactly $25, high 30% up: kept
        syms, n, how = yahoo(FakeYahooF(q)).quick_scan(self.DAY)
        self.assertEqual(syms, ["EDGE", "UPHI"])
        self.assertEqual((n, how), (5, "screener"))

    def test_quotes_from_a_later_session_send_it_to_the_full_scan(self):
        q = quotes([("UPHI", 10.6, 9.0, 10.0), ("NEXT", 12.0, 9.0, 10.0, dt.date(2026, 3, 19))])
        y = yahoo(FakeYahooF(q), now="2026-03-19 13:31")
        self.assertIsNone(y.quick_scan(self.DAY))
        self.assertIn("after 2026-03-18", y.why_full)
        q = quotes([("UPHI", 10.6, 9.0, 10.0, dt.date(2026, 3, 17))] * 3)     # an earlier session's quotes
        self.assertIsNone(yahoo(FakeYahooF(q)).quick_scan(self.DAY))

    def test_quotes_without_a_high_low_or_previous_close_are_counted(self):
        rows = [("UPHI", 10.6, 9.0, 10.0)] + [(f"N{i}", float("nan"), 1.0, 1.0) for i in range(SH.QUICK_MISSING_MAX)]
        y = yahoo(FakeYahooF(quotes(rows)))
        self.assertEqual(y.quick_scan(self.DAY)[0], ["UPHI"])
        self.assertEqual(y.missing, SH.QUICK_MISSING_MAX)
        y = yahoo(FakeYahooF(quotes(rows + [("N", 2.0, 1.0, float("nan"))])))
        self.assertIsNone(y.quick_scan(self.DAY))                   # one more: the full scan
        self.assertIn("no high, low or previous close", y.why_full)

    def test_five_minute_history_counts_back_from_the_day(self):
        F = FakeYahooF()
        seen = []
        F.chart = lambda s, sym, interval, **kw: (seen.append(kw), (pd.DataFrame(), []))[1]
        y = yahoo(F, now="2026-12-06 12:00")
        y.bars_5m("X", dt.date(2026, 12, 4))       # 59 days before 4 Dec is past Yahoo's limit: from now - 59 days
        self.assertEqual(seen[-1]["period1"], int((pd.Timestamp("2026-12-06 12:00", tz="UTC")
                                                   - pd.Timedelta(days=59)).timestamp()))
        old = SH.HISTORY_DAYS
        SH.HISTORY_DAYS = 20
        try:
            y.bars_5m("X", dt.date(2026, 11, 20))
        finally:
            SH.HISTORY_DAYS = old
        self.assertEqual(seen[-1]["period1"], int((pd.Timestamp("2026-11-20", tz=S.TZ)
                                                   - pd.Timedelta(days=20)).timestamp()))

    def test_a_truncated_screener_fails(self):
        F = FakeYahooF(quotes([("UPHI", 10.6, 9.0, 10.0)]), total=250)
        with self.assertRaisesRegex(SH.FetchError, "cut short"):
            yahoo(F).quick_scan(self.DAY)

    def test_the_full_scan_finds_the_gappers_from_their_5_minute_bars(self):
        b5, b1 = synthetic()
        F = FakeYahooF(quotes([("AAA", 1, 1, 1), ("BBB", 1, 1, 1)]), bars5=b5, bars1=b1)
        syms, n, how = yahoo(F).full_scan(self.DAY)
        self.assertEqual(syms, ["AAA", "BBB"])                  # both gap on 18 March
        self.assertEqual(yahoo(F).full_scan(dt.date(2026, 3, 17))[0], [])
        self.assertEqual(yahoo(F).full_scan(dt.date(2026, 3, 19))[0], ["AAA"])

    def test_a_day_through_the_fake_yahoo(self):
        b5, b1 = synthetic()
        q = quotes([("AAA", 7.5, 6.0, 5.2), ("BBB", 8.0, 7.0, 6.0), ("QUIET", 5.0, 4.9, 5.0)])
        F = FakeYahooF(q, bars5=b5, bars1=b1)
        data = yahoo(F)(self.DAY)
        self.assertEqual((data.scan, data.candidates, data.empty), ("screener", 2, 0))
        self.assertEqual(sorted({s for s, _ in F.charts}), ["AAA", "BBB"])
        cands = SH.stock_days(data)
        self.assertEqual(sorted(cands["5m"].index.get_level_values("instrument").unique()),
                         ["AAA 2026-03-18", "BBB 2026-03-18"])
        F = FakeYahooF(q.assign(regularMarketDayHigh=9.0), bars5=b5, bars1=b1)   # QUIET too: it has no bars
        with self.assertRaisesRegex(SH.FetchError, "without bars"):
            yahoo(F)(self.DAY)


# --- the report and the judgement, on ledgers built by hand ----------------------------------------------------
def ledger(d, sessions):
    """sessions: [(date, eligible 5m, [(R, pnl), ...] 5m trades, [control P&L per run] or None)]. 5-minute only."""
    days, led, ctl = [], [], []
    for date, el, trades, runs in sessions:
        days.append({"date": date, "run_id": "r", "weir_version": "0.4.0", "engine_lib": "e", "research_py": "r",
                     "python": "3.13", "scan": "test", "symbols_scanned": 1, "candidates": 1, "empty_bars": 0,
                     "stock_days_1m": 0, "eligible_1m": 0, "stock_days_5m": el, "eligible_5m": el,
                     "setups_1m pattern": 0, "trades_1m pattern": 0, "pnl_1m pattern": 0.0,
                     "setups_5m pattern": len(trades), "trades_5m pattern": len(trades),
                     "pnl_5m pattern": sum(p for _, p in trades), "live_equals_backtest": True, "control_runs": 0,
                     "fingerprint": SH.fingerprint(), "run_utc": "x", "late": False})
        for i, (R, pnl) in enumerate(trades):
            led.append({"date": date, "run_id": "r", "variant": "5m pattern", "symbol": f"S{i}", "R": R, "pnl": pnl})
        for k, p in enumerate(runs or []):
            ctl.append({"date": date, "run_id": "r", "variant": "5m pattern", "run": k, "pnl": p, "sum_R": p / 100.0,
                        "n_R": 1 if p else 0})
    pd.DataFrame(days, columns=SH.DAY_COLS).to_csv(os.path.join(d, "days.csv"), index=False)
    pd.DataFrame(led, columns=SH.LEDGER_COLS).to_csv(os.path.join(d, "ledger.csv"), index=False)
    pd.DataFrame(ctl, columns=SH.CONTROL_COLS).to_csv(os.path.join(d, "control.csv"), index=False)


def sessions_from(start, n):
    return [str(x) for x, _, _ in SH._sessions(dt.date.fromisoformat(start), dt.date.fromisoformat(start)
                                               + dt.timedelta(days=3 * n))][:n]


@needs_calendar
class Report(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)

    def quiet(self, now=None):
        """The report as of the evening of the ledger's last day (unless `now`)."""
        if now is None:
            last = SH._read(os.path.join(self.dir, "days.csv"), SH.DAY_COLS)["date"].max()
            now = pd.Timestamp(last, tz="UTC") + pd.Timedelta(hours=23)
        buf = io.StringIO()
        return SH.report(self.dir, say=lambda s="": buf.write(s + "\n"), now=now), buf

    def test_sessions_missed_after_the_last_run_are_lost_too(self):
        d = sessions_from("2026-12-07", 5)
        ledger(self.dir, [(x, 1, [(1.0, 10.0)], None) for x in d[:2]])
        out, buf = self.quiet(now=pd.Timestamp(d[4], tz="UTC") + pd.Timedelta(hours=23))
        self.assertIn(f"LOST (no ledger row, counted as sessions without trades): {d[2]}, {d[3]}, {d[4]}",
                      buf.getvalue())
        self.assertEqual((out["5m pattern"]["sessions"], out["5m pattern"]["lost"]), (5, 3))

    def test_engine_changes_and_revisions_of_counted_days_are_listed(self):
        d = sessions_from("2026-12-07", 3)
        ledger(self.dir, [(x, 1, [(1.0, 10.0)], None) for x in d])
        p = os.path.join(self.dir, "days.csv")
        days = SH._read(p, SH.DAY_COLS)
        days.loc[2, "weir_version"] = "0.4.1"
        days.loc[1, "engine_lib"] = "abc"
        days.to_csv(p, index=False)
        pd.DataFrame([("2026-12-09T22:00Z", d[1], "ledger.csv", "data revised", "{}")],
                     columns=SH.REVISION_COLS).to_csv(os.path.join(self.dir, "revisions.csv"), index=False)
        out, buf = self.quiet()
        text = buf.getvalue()
        self.assertIn(f"CHANGED across counted sessions: Weir's version: 0.4.0 from {d[0]}, 0.4.1 from {d[2]}", text)
        self.assertIn("CHANGED across counted sessions: the Rust engine library", text)
        self.assertIn(f"revised counted sessions (old rows in revisions.csv): {d[1]} at 2026-12-09T22:00Z "
                      "('data revised', 1 rows)", text)

    def test_the_numbers(self):
        d = sessions_from("2026-12-07", 3)
        runs = [[0.0, 0.0, 100.0, -100.0]] * 3       # run 0 and 1 make nothing (a NaN Sharpe), 2 wins, 3 loses
        ledger(self.dir, [(d[0], 2, [(1.5, 150.0), (-1.0, -100.0)], runs[0]), (d[1], 4, [], runs[1]),
                          (d[2], 1, [(-1.0, -80.0)], runs[2])])
        out, _ = self.quiet()
        o = out["5m pattern"]
        self.assertEqual((o["sessions"], o["setups"], o["trades"], o["lost"]), (3, 3, 3, 0))
        self.assertAlmostEqual(o["win"], 100 / 3)
        self.assertAlmostEqual(o["avg_R"], (1.5 - 1.0 - 1.0) / 3)
        self.assertEqual(o["med_R"], -1.0)
        self.assertEqual(o["pnl"], -30.0)
        self.assertEqual(o["K"], 40_000.0)                       # $10,000 x the most eligible stock-days
        eq = np.cumsum([40_000.0, 50.0, 0.0, -80.0])
        r = np.diff(eq) / eq[:-1]
        daily = r.mean() / r.std(ddof=1)                         # Lo (2002): the standard error of the daily
        sr, se = daily * np.sqrt(252), np.sqrt((1 + daily ** 2 / 2) / 3) * np.sqrt(252)   # Sharpe, annualised
        self.assertAlmostEqual(o["sharpe"], sr, places=10)
        self.assertAlmostEqual(o["sharpe_lo"], sr - 1.96 * se, places=10)
        self.assertAlmostEqual(o["sharpe_hi"], sr + 1.96 * se, places=10)
        # beaten: run 3 (it loses every day); not runs 0 and 1 (NaN: counted as not beaten), nor run 2
        self.assertEqual(o["beats_sharpe"], 25.0)
        self.assertFalse(o["stopped"])
        self.assertIsNone(o["verdict"])

    def test_no_verdict_from_sessions_after_the_stopping_point(self):
        d = sessions_from("2026-12-07", 6)
        rows = [(x, 1, [(-1.0, -100.0)], [0.0]) for x in d[:3]] + [(x, 1, [(9.0, 900.0)], [0.0]) for x in d[3:]]
        with prereg(STOP_SESSIONS=3):
            ledger(self.dir, rows)
            out, buf = self.quiet()
        o = out["5m pattern"]
        self.assertTrue(o["stopped"])
        self.assertEqual((o["sessions"], o["trades"], o["last"]), (3, 3, d[2]))
        self.assertEqual(o["avg_R"], -1.0)
        self.assertTrue(o["verdict"].startswith("NO EDGE"))
        self.assertIn(f"STOPPED at {d[2]}", buf.getvalue())

    def test_the_setups_limit_stops_too(self):
        d = sessions_from("2026-12-07", 4)
        with prereg(STOP_SETUPS=3):
            ledger(self.dir, [(x, 1, [(1.0, 10.0), (1.0, 10.0)], None) for x in d])
            out, _ = self.quiet()
        self.assertEqual((out["5m pattern"]["sessions"], out["5m pattern"]["setups"]), (2, 4))

    def test_lost_sessions_are_listed_and_count_toward_the_stop(self):
        d = sessions_from("2026-12-07", 5)
        with prereg(STOP_SESSIONS=4):
            ledger(self.dir, [(d[0], 1, [(1.0, 10.0)], None), (d[3], 1, [(1.0, 10.0)], None),
                              (d[4], 1, [(1.0, 10.0)], None)])
            out, buf = self.quiet()
        self.assertIn(f"LOST (no ledger row, counted as sessions without trades): {d[1]}, {d[2]}", buf.getvalue())
        o = out["5m pattern"]
        self.assertEqual((o["sessions"], o["lost"], o["trades"], o["last"]), (4, 2, 2, d[3]))

    def test_a_verdict_is_refused_under_other_rules(self):
        d = sessions_from("2026-12-07", 2)
        with prereg(STOP_SESSIONS=2):
            ledger(self.dir, [(x, 1, [(1.0, 10.0)], [0.0]) for x in d])
        with prereg(STOP_SESSIONS=2):
            pin = SH.PINNED_FINGERPRINT
        try:
            SH.STOP_SESSIONS, SH.PINNED_FINGERPRINT = 2, pin
            SH.CONTROL_PCT = 90.0                                 # a rule changed after the ledger was written
            out, buf = self.quiet()
        finally:
            SH.STOP_SESSIONS, SH.CONTROL_PCT = 60, 97.5
            SH.PINNED_FINGERPRINT = Prereg_pin
        self.assertIn("REFUSED: no verdict", buf.getvalue())
        self.assertTrue(out["5m pattern"]["stopped"])
        self.assertIsNone(out["5m pattern"]["verdict"])

    def test_edge_needs_all_three(self):
        import itertools
        for avg, lo, beats in itertools.product((0.5, -0.5), (0.1, -0.1), (98.0, 97.0)):
            v = SH.judge({"avg_R": avg, "sharpe_lo": lo, "beats_sharpe": beats})
            want = avg > 0 and lo > 0 and beats >= 97.5
            self.assertEqual(v.startswith("EDGE"), want, (avg, lo, beats))
        self.assertTrue(SH.judge({"avg_R": 0.5, "sharpe_lo": 0.1, "beats_sharpe": 97.5}).startswith("EDGE"))
        self.assertTrue(SH.judge({"avg_R": 0.0, "sharpe_lo": 0.1, "beats_sharpe": 99}).startswith("NO EDGE"))


Prereg_pin = SH.PINNED_FINGERPRINT


@needs_calendar
class Daily(unittest.TestCase):
    """shadow.py --daily, which shadow_daily.sh runs: the latest session, the backfill, the summary."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        self.fetch = Fake(*synthetic())

    def daily(self, now, **kw):
        out = os.path.join(self.dir, "summary.md")
        code, target, wrote = SH.daily(self.fetch, os.path.join(self.dir, "ledger"), now=pd.Timestamp(now, tz="UTC"),
                                       summary=out, engine="test", control_runs=0, say=lambda s="": None, **kw)
        return code, target, wrote, open(out, encoding="utf-8").read()

    def test_the_latest_session_then_a_backfill_oldest_first_and_a_noop_rerun(self):
        with prereg(COUNT_FROM="2026-02-13"):
            code, target, wrote, md = self.daily("2026-03-20 21:30")
            self.assertEqual((code, target, wrote), (0, dt.date(2026, 3, 20), True))
            # within 29 days of 20 March 21:30 UTC (Yahoo's fetcher has the same limit): from 20 February on is
            # backfilled; 13, 17, 18 and 19 February are lost (16 February is Presidents' Day)
            want = [dt.date(2026, 3, 20)] + [d for d, _, _ in SH._sessions(dt.date(2026, 2, 20), dt.date(2026, 3, 19))]
            self.assertEqual(self.fetch.asked, want)
            self.assertIn("Lost (beyond Yahoo's 30 days, or failed today): 2026-02-13, 2026-02-17, 2026-02-18, 2026-02-19", md)
            self.assertIn("### 2026-03-18 (backfill): ok", md)
            self.assertIn("| 5m pattern | 2 | 2 | 2 | 2 |", md)          # 18 March: AAA and BBB
            self.assertIn("Engine: **test**", md)
            before = files(os.path.join(self.dir, "ledger"))
            code, target, wrote, md = self.daily("2026-03-20 22:30")
            self.assertEqual((code, wrote), (0, False))
            self.assertIn("2026-03-20 is already in the ledger: nothing to do", md)
            self.assertEqual(files(os.path.join(self.dir, "ledger")), before)
            self.assertEqual(len(self.fetch.asked), len(want))           # nothing fetched again

    def test_a_parity_failure_is_exit_2_and_said_in_the_summary(self):
        old = SH.check_backtest_of_log
        SH.check_backtest_of_log = lambda r: ["column position"]
        try:
            code, target, wrote, md = self.daily("2026-03-18 21:30")
        finally:
            SH.check_backtest_of_log = old
        self.assertEqual((code, wrote), (SH.EXIT_PARITY, False))
        self.assertIn("FAILED (exit 2)", md)
        self.assertIn("WEIR BUG", md)

    def test_a_network_failure_is_exit_3(self):
        def down(day):
            raise SH.FetchError("ConnectionError: no route to host")

        self.fetch = down
        code, target, wrote, md = self.daily("2026-03-18 21:30")
        self.assertEqual(code, SH.EXIT_DATA)
        self.assertIn("NETWORK/DATA FAILURE: ConnectionError", md)

    def test_a_weekend_checks_the_last_session(self):
        code, target, wrote, md = self.daily("2026-03-21 18:00")         # a Saturday
        self.assertEqual((code, target), (0, dt.date(2026, 3, 20)))
        self.assertIn("2026-03-21 is not a session", md)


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
