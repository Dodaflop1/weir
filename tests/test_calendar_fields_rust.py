"""LUC-119: calendar fields in the Rust engine and the C API (design 0003, §8).

A program with calendar fields (``hour(t, tz)``, ``weekday``, ``local_date``,
``session_open``, ``session_close`` in both forms, ...) saves as IR 24: the
file carries each zone's UTC offsets and each session calendar's table over
1970-2099, and the Rust engine computes the fields from them. Checked here:

- Compatibility: every digest of ``calendar_fields_compat.py`` (recorded on
  main before LUC-119) is unchanged, but that programs with calendar fields,
  which main refused to save (W0501), now save as IR 24 with the fingerprint
  they always had.
- Saved == in-process, bit for bit: every engine call a backtest, a live
  stream, a live panel or a snapshot restore makes is made on the saved file's
  program too (``mirrored``), with only the user's inputs, and must give the
  same bits (outputs, snapshots, fingerprints). Snapshots cross between the
  two and between the engines.
- The fields themselves, from the saved file in Rust, against
  ``clock.calendar_field`` at instants dense around every DST change from 1970
  to 2099 in zones with 30-minute and southern-hemisphere changes.
- The range: Rust refuses a row outside a zone's or a session calendar's range
  (a backtest and a live tick, changing nothing); Python keeps no limit.
- Causality: a row's field depends on its own timestamp alone.
- Files written by hand: a field that doesn't match its input's name, a field
  that isn't the last input, a zone where sessions are needed, pre-24 files.
"""

import ctypes
import datetime as dt
import json
import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import Ratio, Signal, Time, WeirWarning, load_state  # noqa: E402
from weir.account_rules import AccountRules, DailyLoss  # noqa: E402
from weir.clock import calendar_field  # noqa: E402
from weir.compiler import CALENDAR_IR_VERSION  # noqa: E402
from weir.snapshot import fingerprint  # noqa: E402

import calendar_fields_compat as C  # noqa: E402
from test_guarantees import same  # noqa: E402

RUST = weir.engine() == "rust"
FIELDS = ("year", "month", "day_of_month", "weekday", "hour", "minute", "minute_of_day", "local_date")
ZONES = ("UTC", "America/New_York", "Europe/London", "Australia/Sydney", "Australia/Lord_Howe", "Asia/Kolkata",
         "America/Sao_Paulo", "Pacific/Chatham", "Asia/Tehran", "Africa/Casablanca")


def _er():
    from weir import engine_rust
    return engine_rust


class IrView:
    """A program's IR as its saved file declares it: the user's inputs, without the fields' hidden columns."""

    def __init__(self, ir):
        self._ir = ir
        self.inputs = ir.inputs[:len(ir.inputs) - len(ir.derived)]

    def __getattr__(self, name):
        return getattr(self._ir, name)


class Mirror:
    """In place of a signal's Rust program: every call runs on the in-process program (the fields fed in as
    columns by Python) and on the saved file's (the fields computed by the engine), and the bits must agree."""

    def __init__(self, test, s):
        er = _er()
        self.test, self.ref = test, s._program(er)
        self.n = len(s.ir.inputs) - len(s.ir.derived)
        self.saved = er.RustProgram(IrView(s.ir), s.saved_ir())
        test.assertEqual(self.saved.fingerprint, self.ref.fingerprint)
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self.ref, name)

    def _check(self, a, b, what):
        self.calls += 1
        self.test.assertTrue(same(np.asarray(a), np.asarray(b)), what)
        return a

    def batch(self, columns, *args, **kw):
        return self._check(self.ref.batch(columns, *args, **kw), self.saved.batch(columns[:self.n], *args, **kw),
                           "batch")

    def batch_panel(self, columns, presence, rows=None):
        return self._check(self.ref.batch_panel(columns, presence, rows),
                           self.saved.batch_panel(columns[:self.n], presence, rows), "batch_panel")

    def batch_panel_long(self, columns, *args, **kw):
        return self._check(self.ref.batch_panel_long(columns, *args, **kw),
                           self.saved.batch_panel_long(columns[:self.n], *args, **kw), "batch_panel_long")

    def stream(self):
        return MirrorStream(self, self.ref.stream(), self.saved.stream())

    def panel_stream(self):
        return MirrorPanel(self, self.ref.panel_stream(), self.saved.panel_stream())

    def restore(self, data):
        return MirrorStream(self, self.ref.restore(data), self.saved.restore(data))

    def restore_panel(self, data):
        return MirrorPanel(self, self.ref.restore_panel(data), self.saved.restore_panel(data))


class MirrorStream:
    def __init__(self, m, ref, saved):
        self.m, self.ref, self.saved = m, ref, saved

    def __getattr__(self, name):
        return getattr(self.ref, name)

    def update(self, values):
        return self.m._check(self.ref.update(values), self.saved.update(list(values)[:self.m.n]), "update")

    def update_all(self, values):
        return self.m._check(self.ref.update_all(values), self.saved.update_all(list(values)[:self.m.n]),
                             "update_all")

    def feed(self, columns, events=None):
        return self.m._check(self.ref.feed(columns, events), self.saved.feed(columns[:self.m.n], events), "feed")

    def snapshot(self):
        a, b = self.ref.snapshot(), self.saved.snapshot()
        self.m.test.assertEqual(a, b, "snapshot")
        return a


class MirrorPanel(MirrorStream):
    def update(self, values, presence, listings=None):
        v = np.asarray(values, dtype=np.float64).reshape(len(presence), -1)
        return self.m._check(self.ref.update(values, presence, listings),
                             self.saved.update(v[:, :self.m.n], presence, listings), "panel update")


def mirrored(test, s) -> Mirror:
    """Install the mirror as ``s``'s Rust program."""
    er = _er()
    m = Mirror(test, s)
    s._programs[getattr(er, "__name__", "python")] = m
    return m


def calendar_cases():
    return [c for c in C.cases() if c[1].ir.derived]


def quiet(f, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return f(*a, **kw)


class Compatibility(unittest.TestCase):
    # the recorded programs with `session_close(t, at, tz, bar=)` in a zone whose clocks change
    CLOSES = ("field_panel1", "field_panel3", "field_strategy1", "field_strategy3", "field_strategy7",
              "fields_America/New_York", "fields_Australia/Lord_Howe", "fields_Australia/Sydney", "fields_Europe/London")

    def test_existing_programs_are_unchanged(self):
        """Every digest recorded on main before LUC-119 (``calendar_fields_compat.py``). The one change: a program
        with calendar fields, refused by main's ``save()`` (W0501), saves as IR 24; its text, fingerprint,
        outputs, trades and snapshots are as they were."""
        with open(os.path.join(HERE, "fixtures", "calendar_fields_compat.json")) as f:
            fixture = json.load(f)
        with C.before_the_fix():
            now = C.digests()
        self.assertEqual(sorted(set(fixture) - set(now)), [])
        saved_now = 0
        for name, d in fixture.items():
            for key, value in d.items():
                if key.endswith("_rust") and not RUST:
                    continue
                with self.subTest(case=name, key=key):
                    if key in ("saved", "version") and d["saved"] == "refused W0501" and now[name]["version"]:
                        self.assertEqual(now[name]["version"], f"weir-ir {CALENDAR_IR_VERSION}")
                        saved_now += key == "saved"
                        continue
                    self.assertEqual(now[name].get(key), value)
        self.assertEqual(saved_now, 79)  # every calendar case, and nothing else
        # `session_close(t, at, tz, bar=)` since: another text in the zones whose clocks change, and nothing else moves
        fixed = C.digests()
        self.assertEqual(sorted(k for k in now if fixed[k] != now[k]), sorted(self.CLOSES))
        self.assertEqual(sorted(fixed), sorted(now))

    def test_the_shadow_runs_fingerprint(self):
        sys.path.insert(0, os.path.join(HERE, "..", "case-studies", "bull-flag"))
        import shadow
        self.assertEqual(shadow.fingerprint(), "8ba095ba62282b60")

    def test_texts(self):
        """``to_text()`` and the program's text are as before; only ``save()`` writes IR 24, whose fingerprint is
        the program's."""
        for name, s, _ in calendar_cases():
            with self.subTest(name):
                saved = s.saved_ir()
                self.assertEqual(saved.split("\n", 1)[0], f"weir-ir {CALENDAR_IR_VERSION}")
                self.assertEqual(s.program_text(), s.ir.to_text())
                self.assertNotIn("derived", s.ir.to_text())
                self.assertEqual(fingerprint(saved), fingerprint(s.ir.to_text()))
                self.assertEqual(fingerprint(saved), s._program(None).fingerprint)


@unittest.skipUnless(RUST, "the Rust engine isn't built")
class SavedEqualsInProcess(unittest.TestCase):
    """Every calendar case of the fixture, run through the mirror: backtests, live streams fed row by row and in
    one go, live panels, and snapshots restored in both directions and across engines."""

    def test_backtests_and_live(self):
        for name, s, df in calendar_cases():
            with self.subTest(name):
                m = mirrored(self, s)
                quiet(s.backtest, df, engine="rust")
                if "inst" in (df.index.names or []):
                    universe = sorted(df.index.get_level_values(1).unique())
                    live = s.live(engine="rust", universe=universe)
                    quiet(live.warmup, df)
                else:
                    live = s.live(engine="rust")
                    quiet(live.warmup, df.iloc[:len(df) // 2])
                    for i in range(len(df) // 2, min(len(df), len(df) // 2 + 40)):
                        quiet(live.update, **_row(s, df, i))
                    live.state_bytes()
                self.assertGreater(m.calls, 1)

    def test_snapshots_cross_over(self):
        """A snapshot of the program as Python runs it restores into the saved file's program, and the other way
        round; they continue to the same bits as a run never split, on either engine."""
        for name, s, df in calendar_cases():
            if "inst" in (df.index.names or []) or len(df) < 20:
                continue
            k = len(df) // 3
            want = np.asarray(_values(quiet(s.backtest, df, engine="python")))
            for a in ("python", "rust"):
                live = s.live(engine=a)
                quiet(live.warmup, df.iloc[:k])
                snap = live.state_bytes()
                for b in ("python", "rust"):
                    with self.subTest(name, saved_on=a, restored_on=b):
                        if b == "rust":
                            mirrored(self, s)
                        again = load_state(s, snap, engine=b)
                        got = quiet(again.warmup, df.iloc[k:])
                        if got is not None:
                            self.assertTrue(same(np.asarray(_values(got)), want[k:]))


def other_inputs() -> list:
    """Programs with calendar fields next to each other kind of input a program declares or the engine derives:
    ``(name, program, data, keyword tables)``."""
    n, rng = 600, np.random.default_rng(12)
    index = pd.date_range("2024-02-26 00:00", periods=n, freq="1h", tz="UTC")
    c = 400 + np.cumsum(rng.integers(-4, 5, n))
    o = np.r_[c[:1], c[:-1]]
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c) + 2, "low": np.minimum(o, c) - 2, "close": c},
                      index=index) * 0.25
    ny, bars = "America/New_York", {"size": weir.units(10), "capital": 100_000}
    at = index[20::90] + pd.Timedelta("7min")
    news = pd.DataFrame({"known_at": at, "v": np.arange(len(at)) + 1.0})
    splits = pd.DataFrame({"kind": ["split", "dividend"], "value": [2.0, 1.5], "known_at": index[[100, 300]],
                           "effective": index[[120, 320]]})
    P = weir.Price(tick=0.25)
    day = weir.Calendar.session(ny, "09:30", "16:00", start="2024-01-01", end="2024-12-31", name="other inputs")

    @weir.signal
    def events(t: Time, close: P, ev: weir.Events(v=Ratio, bar="1h")) -> {"a": Ratio, "b": P}:
        return {"a": ev.v * weir.hour(t, ny), "b": weir.where(weir.weekday(t, ny) < 3, close, close + 1.0)}

    @weir.signal
    def adjusted(t: Time, close: P) -> {"a": Ratio, "b": P}:
        a = weir.adjusted(close)
        return {"a": weir.where(weir.hour(t, ny) < 12, a / weir.ema(a, 5), weir.minute_of_day(t, ny) / 60.0),
                "b": close}

    @weir.signal
    def timeframes(t: Time, close: P) -> {"a": P, "b": weir.Bool}:
        d = weir.timeframe("1D", bar="1h")
        return {"a": weir.where(weir.hour(t, ny) < 12, d.last(close), close), "b": weir.session_open(t, "09:30", ny)}

    def rules(t: Time, open: P, high: P, low: P, close: P) -> weir.Orders:
        return weir.Orders(entry=weir.where(weir.hour(t, ny) % 5 == 1, 1.0, 0.0), stop=weir.from_entry(-0.02),
                           exit=weir.session_close(t, bar="1h", calendar=day))
    timetable = weir.by_time([("09:30", "11:00", 0.5)], 0.25, tz=ny)
    strategies = {
        "timetable": {"costs": weir.Costs(slippage=timetable)},
        "splits": {"splits": True},
        "margin": {"margin": weir.Margin(initial=0.5, maintenance=0.25, liquidation_fee_pct=1.0), "borrow_pct": 3.0,
                   "cash_pct": 5.0, "bar": "1h"},
        "account rules": {"bar": "1h", "account_rules": AccountRules(calendar=day, daily_loss=DailyLoss(500.0))}}
    out = [("events", events, df, {"ev": news}), ("adjusted", adjusted, df, {"actions": splits}),
           ("timeframes", timeframes, df, {})]
    for name, kw in strategies.items():
        out.append((name, weir.strategy(**bars, **kw)(rules), df, {"actions": splits} if name == "splits" else {}))
    return out


@unittest.skipUnless(RUST, "the Rust engine isn't built")
class WithOtherInputs(unittest.TestCase):
    def test_backtests_and_live(self):
        """The saved file gives the bits the program gives in Python, on a backtest and row by row."""
        for name, s, df, tables in other_inputs():
            with self.subTest(name):
                self.assertGreater(len(s.ir.derived), 1)
                want = np.asarray(_values(quiet(s.backtest, df, engine="python", **tables)))
                m = mirrored(self, s)
                self.assertTrue(same(np.asarray(_values(quiet(s.backtest, df, engine="rust", **tables))), want))
                quiet(s.live(engine="rust").warmup, df, **tables)
                self.assertGreater(m.calls, 1)


def _row(s, df, i) -> dict:
    row = {name: df[name].iloc[i] for name, _ in s.inputs if name in df.columns}
    for name, ty in s.inputs:
        if ty.is_time and name not in df.columns:
            row[name] = df.index[i]
    return row


def _values(res):
    if hasattr(res, "bars"):
        return res.bars.to_numpy(dtype=float)
    if isinstance(res, (pd.DataFrame, pd.Series)):
        return res.to_numpy(dtype=float)
    return np.asarray(res, dtype=float)


def all_fields(tz):
    def fields(t: Time) -> {f: Ratio for f in FIELDS + ("time_of_day",)}:
        out = {f: getattr(weir, f)(t, tz) for f in FIELDS}
        out["time_of_day"] = weir.expr._calendar("time_of_day", t, tz)
        return out
    return Signal(fields, name=f"all_{tz.replace('/', '_')}")


def transitions(tz):
    from weir.calendars import _zone_offsets
    a, _ = _zone_offsets(tz)
    return [int(x) for x in a[1:]]


class SavedProgram:
    """A saved file loaded through the C API, as a C program would: ``weir_compile`` and ``weir_batch``."""

    def __init__(self, text):
        er = _er()
        self.lib, self.er = er._load(), er
        err = ctypes.create_string_buffer(512)
        self.h = self.lib.weir_compile(text.encode(), err, len(err))
        if not self.h:
            raise ValueError(err.value.decode())
        self.n_out = self.lib.weir_program_outputs(self.h)

    def __del__(self):
        if getattr(self, "h", None):
            self.lib.weir_program_free(self.h)

    def batch(self, columns):
        cols, ptrs = self.er._col_ptrs(columns)
        T = len(cols[0])
        out = np.empty((self.n_out, T))
        err = ctypes.create_string_buffer(512)
        rc = self.lib.weir_batch(self.h, ptrs, len(cols), T, out.ctypes.data_as(self.er._dptr), err, len(err))
        if rc:
            raise ValueError(err.value.decode())
        return out

    def stream_rows(self, column):
        """Each row through ``weir_stream_update_into``; the first refused row raises (nothing changed)."""
        lib, er = self.lib, self.er
        st = lib.weir_stream_new(self.h)
        out = (ctypes.c_double * self.n_out)()
        rows = []
        try:
            for v in column:
                buf = (ctypes.c_double * 1)(v)
                if lib.weir_stream_update_into(st, buf, 1, out, self.n_out) != 0:
                    msg = ctypes.create_string_buffer(512)
                    lib.weir_stream_last_error(st, ctypes.byref(er._TickError()), msg, len(msg))
                    raise ValueError(msg.value.decode())
                rows.append(list(out))
        finally:
            lib.weir_stream_free(st)
        return np.array(rows).T


@unittest.skipUnless(RUST, "the Rust engine isn't built")
class Fields(unittest.TestCase):
    def test_every_field_against_python_around_every_dst_change(self):
        """In ten zones (30-minute changes on Lord Howe, 45-minute offsets on Chatham, Tehran's and
        Casablanca's changing rules, the southern hemisphere), every field from the saved file in Rust, through
        both schedules, equals ``calendar_field`` at instants on both sides of every change of offset from 1970
        to 2099, at random instants over the whole range, and at the range's ends."""
        from weir.calendars import DEFAULT_END, DEFAULT_START, instant, zone
        rng = np.random.default_rng(0)
        n = 0
        for tz in ZONES:
            s = all_fields(tz)
            z, zero = zone(tz), dt.timedelta(0)
            lo, hi = instant(DEFAULT_START, zero, z), instant(DEFAULT_END + dt.timedelta(days=1), zero, z)
            near = [e + d for e in transitions(tz) for d in (-3_600_000_001, -1, 0, 1, 1_799_999_999, 3_600_000_000)]
            us = np.array(sorted({u for u in near + list(rng.integers(lo, hi, 2000)) + [lo, hi - 1]
                                  if lo <= u < hi}), dtype=np.float64)
            prog = SavedProgram(s.saved_ir())
            got = prog.batch([us])
            want = np.array([calendar_field(f, tz, us) for f in s.output_type])
            with self.subTest(tz):
                self.assertTrue(same(got, want))
                self.assertTrue(same(prog.stream_rows(us[::17]), want[:, ::17]))
            n += len(us)
        self.assertGreater(n, 20_000)

    def test_session_fields(self):
        """``session_close(..., calendar=)``'s two fields from the saved file: the close of the session holding
        each row, NaN between sessions (pre-market, after the close, weekends), early closes included."""
        from test_sessions import HALF_DAYS, ny_calendar
        cal = ny_calendar()

        from weir import calendars as cals
        from weir.expr import CALENDAR_FIELDS, TIMEZONES, Expr
        key = cals.register_session_table(cals.table_for(cals.resolve(cal, "UTC"), "1D", 86_400_000_000.0))
        if key not in TIMEZONES:
            TIMEZONES.append(key)

        def both(t: Time) -> {"end": Ratio, "left": Ratio}:
            k = float(TIMEZONES.index(key))
            return {f: Expr("cal", (t,), (float(CALENDAR_FIELDS.index(n)), k), Ratio, None)
                    for f, n in (("end", "session_end"), ("left", "to_session_end"))}
        s = Signal(both, name="session_fields")
        idx = pd.date_range("2023-06-01 13:30", "2025-12-30", freq="17min", tz="UTC")   # from the first session
        us = (idx.as_unit("us").asi8).astype(np.float64)
        got = SavedProgram(s.saved_ir()).batch([us])
        end = calendar_field("session_end", key, us)
        self.assertTrue(same(got[0], end))
        self.assertTrue(same(got[1], calendar_field("to_session_end", key, us)))
        self.assertGreater(int(np.isnan(end).sum()), 1000)
        early = pd.to_datetime(end[~np.isnan(end)].astype(np.int64), unit="us", utc=True).tz_convert(
            "America/New_York")
        self.assertEqual({d.strftime("%Y-%m-%d") for d in early[early.hour == 13]}, HALF_DAYS)

    def test_causal(self):
        """A row's field reads its own timestamp alone: rows after k changed, nothing at or before k moves."""
        s = all_fields("America/New_York")
        prog = SavedProgram(s.saved_ir())
        t = C.times(400, 3)
        us = (t.as_unit("us").asi8).astype(np.float64)
        base = prog.batch([us])
        for k in (0, 57, 200, 398):
            later = np.r_[us[:k + 1], us[k] + np.cumsum(np.random.default_rng(k).integers(1, 10**10, 399 - k))]
            self.assertTrue(same(prog.batch([later])[:, :k + 1], base[:, :k + 1]))


@unittest.skipUnless(RUST, "the Rust engine isn't built")
class Range(unittest.TestCase):
    def test_rows_outside_the_zone_are_refused_in_rust_only(self):
        """Rust refuses a row before 1970-01-01 or from 2100-01-01 local time, in a backtest and live (where the
        stream is unchanged); the Python engine, as before LUC-119, has no limit."""
        from weir.calendars import DEFAULT_END, DEFAULT_START, instant, zone
        tz = "America/New_York"
        z, zero = zone(tz), dt.timedelta(0)
        lo, hi = instant(DEFAULT_START, zero, z), instant(DEFAULT_END + dt.timedelta(days=1), zero, z)
        prog = SavedProgram(C.field_signal("hour", tz).saved_ir())
        for bad in ([lo - 1, lo], [hi - 1, hi], [-1e15, 0.0]):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "calendar field's zone"):
                    prog.batch([np.array(bad, dtype=np.float64)])
                with self.assertRaisesRegex(ValueError, "calendar field's zone"):
                    prog.stream_rows(np.array(bad, dtype=np.float64))
        ok = prog.batch([np.array([lo, hi - 1], dtype=np.float64)])
        self.assertEqual(ok[0].tolist(), [0.0, 23.0])
        s = C.field_signal("hour", tz)
        old = pd.DatetimeIndex(["1960-06-01 12:00", "2150-06-01 12:00"], tz="UTC")
        self.assertEqual(list(s.backtest(pd.DataFrame(index=old), engine="python")), [8.0, 8.0])

    def test_session_calendar_range(self):
        from test_sessions import ny_calendar
        s = C.calendar_close_signal(ny_calendar())
        prog = SavedProgram(s.saved_ir())
        late = pd.DatetimeIndex(["2026-03-02 15:30"], tz="UTC").as_unit("us").asi8.astype(np.float64)
        with self.assertRaisesRegex(ValueError, "calendar field's zone or sessions"):
            prog.batch([late])


@unittest.skipUnless(RUST, "the Rust engine isn't built")
class HandWritten(unittest.TestCase):
    def text(self):
        with C.before_the_fix():  # a file with one zone, as 0.8.1 saved it
            return C.fields_signal("Europe/London").saved_ir()

    def refused(self, text, pattern):
        with self.assertRaisesRegex(ValueError, pattern):
            SavedProgram(text)

    def test_files_written_by_hand(self):
        text = self.text()
        SavedProgram(text)
        derived = [ln for ln in text.splitlines() if ln.startswith("derived ")]
        self.refused(text.replace(derived[0], derived[0].replace(" hour ", " minute ")
                                  .replace(" weekday ", " hour ")), "its `derived` line makes it")
        self.refused(text.replace(derived[0], derived[0].replace("derived 2 ", "derived 3 ")), "last inputs")
        self.refused(text.replace(" zone 0", " sessions 0", 1), "reads a zone")
        self.refused(text.replace(derived[0], derived[0].replace(" 0 zone", " 1 zone")), "`time` input")
        self.refused(text.replace("weir-ir 24", "weir-ir 23"), "needs IR 24")
        # without its `derived` line, a field's column is an input again, as in the program's in-process text
        # (which Rust loads too, Python feeding the fields in): same lines, same fingerprint
        self.assertEqual(SavedProgram(text.replace(derived[0] + "\n", "")).batch(
            [np.zeros(1), np.zeros(1), np.full(1, 7.0)])[0].tolist(), [7.0])
        self.refused(text.replace("zone 0 Europe/London", "zone 0 Europe/Paris"), "makes it")
        offsets = [ln for ln in text.splitlines() if ln.startswith("offset ")]
        self.refused(text.replace(offsets[1] + "\n", "", 1), "expected `offset")
        self.refused(text.replace("label 0 wd", "label 0 h"), "once per output and name")
        # a second section for one zone (Tokyo's offsets under London's name) would keep the fingerprint
        zone = [ln for ln in text.splitlines() if ln.startswith("zone 0 ")][0]
        tokyo = zone.replace("zone 0", "zone 1").rsplit(" ", 1)[0] + " 1\noffset " + zone.split()[3] + " 32400000000"
        self.refused(text.replace(derived[0], tokyo + "\n" + derived[0].replace("zone 0", "zone 1")), "repeats zone")
        from test_sessions import ny_calendar
        close = C.calendar_close_signal(ny_calendar()).saved_ir()
        lines = close.splitlines()
        i, j = lines.index(next(ln for ln in lines if ln.startswith("sessions 0 "))), lines.index(
            next(ln for ln in lines if ln.startswith("derived ")))
        again = [ln.replace("sessions 0 ", "sessions 1 ").replace("calendar 0 ", "calendar 1 ") for ln in lines[i:j]]
        self.refused("\n".join(lines[:j] + again + lines[j:]) + "\n", "repeats calendar")

    def test_outputs_keep_their_names(self):
        er = _er()
        s = C.fields_signal("UTC")
        prog = SavedProgram(s.saved_ir())   # keeps the program alive
        h = prog.h
        buf = ctypes.create_string_buffer(64)
        lib = er._load()
        lib.weir_program_output_name.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
        lib.weir_program_input_name.argtypes = lib.weir_program_output_name.argtypes
        names = []
        for j in range(len(s.output_type)):
            lib.weir_program_output_name(h, j, buf, 64)
            names.append(buf.value.decode())
        self.assertEqual(names, list(s.output_type))
        lib.weir_program_inputs.argtypes = [ctypes.c_void_p]
        lib.weir_program_inputs.restype = ctypes.c_size_t
        self.assertEqual(lib.weir_program_inputs(h), 2)   # t and x: the fields are computed, not inputs


class Goldens(unittest.TestCase):
    """``tests/golden/v24_calendar_fields*`` (IR 24) were written once from ``calendar_fields_golden_program`` by the
    Python engine: its programs and data still match them (``cargo test`` and the C smoke test reproduce them from
    the files alone)."""

    def lines(self, name):
        with open(os.path.join(HERE, "golden", name), encoding="utf-8") as f:
            return [ln for ln in f if not ln.startswith("#")]

    def strip(self, text):
        return [ln for ln in text.splitlines() if not ln.startswith(("#", "writer "))]

    def test_one_instrument(self):
        import calendar_fields_golden_program as g
        from test_margin_rust import _unhex
        with C.before_the_fix():
            old = g.columns()
        with open(os.path.join(HERE, "golden", "v24_calendar_fields.weir-ir"), encoding="utf-8") as f:
            self.assertEqual(self.strip(f.read()), self.strip(old[0].saved_ir()))
        golden = self.lines("v24_calendar_fields.golden")
        # the file's own text, and today's source: no bar here ends across a clock change, so both give its bits
        for s, cols, full in (old, g.columns()):
            out = np.asarray(quiet(s._program(None).batch, full))
            self.assertEqual(len(golden), len(cols[0]))
            for i, line in enumerate(golden):
                ins, outs = line.split("->")
                self.assertTrue(same(np.array([_unhex(v) for v in ins.split()]), np.array([c[i] for c in cols])), i)
                self.assertTrue(same(np.array([_unhex(v) for v in outs.split()]), out[:, i]), i)
        trades = quiet(s.backtest, g.frame(), engine="python").trades
        self.assertGreaterEqual(len(trades), 20)
        self.assertEqual(set(trades["side"]), {-1, 1})

    def test_panel(self):
        import calendar_fields_golden_program as g
        from test_margin_rust import _unhex
        s, grids, full, presence = g.panel_columns()
        with open(os.path.join(HERE, "golden", "v24_calendar_fields_panel.weir-ir"), encoding="utf-8") as f:
            self.assertEqual(self.strip(f.read()), self.strip(s.saved_ir()))
        cube = np.asarray(quiet(s._program(None).batch_panel, full, presence))
        golden = self.lines("v24_calendar_fields_panel.panel-golden")
        self.assertEqual(golden[0].split(), ["lanes", str(g.LANES), "rows", str(presence.shape[0])])
        self.assertEqual(len(golden) - 1, int(presence.sum()))
        for line in golden[1:]:
            head, rest = line.split(":", 1)
            r, lane = (int(x) for x in head.split())
            self.assertTrue(same(np.array([_unhex(v) for v in rest.split("->")[1].split()]), cube[:, r, lane]),
                            (r, lane))
        self.assertGreaterEqual(len(quiet(s.backtest, g.panel_frame(), engine="python").trades), 15)


if __name__ == "__main__":
    unittest.main()
