"""Higher timeframes, phase 3 (design 0018, LUC-72): the Rust engine and IR 12.

* **The calendar encoding** (§5.2, §13): a table over its calendar's whole
  stated range, compressed losslessly into runs (and groups of runs), decodes
  to ``Table.arrays()`` / ``part_arrays()`` bit for bit, on XNYS, CMES, XLON and
  XHKG for every spec, on ``"FX"``, on ``"24/7"`` in zones with DST and on
  random calendars; the encoder is deterministic and the text never names the
  process-global table id; the table, range included, is in the fingerprint.
* **Rust == Python**, bit for bit, on phase 1's and phase 2's random program
  generators, in every schedule (batch, tick by tick, warm-up, panels), and
  snapshots: the same bytes from both engines, restored across engines and in
  the middle of a bucket.
* **Errors**: a row outside the table or closer than ``bar=`` is rejected by
  the Rust engine with the Python engine's message, before anything changes.
* **Compatibility**: programs without a timeframe keep their saved text, IR
  text, fingerprint and outputs (``tests/fixtures/timeframes_compat.json``,
  recorded on main before this phase).
"""

import json
import os
import random
import subprocess
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import Calendar, Ratio, Time, WeirWarning, calendars, rolling_mean, signal, timeframe  # noqa: E402
from weir import snapshot as _snap  # noqa: E402

from test_calendars import calendar_cases, describe, random_desc  # noqa: E402
from test_guarantees import same  # noqa: E402
from test_timeframes import random_cases  # noqa: E402

HAS_RUST = weir.engine() == "rust"
try:
    import exchange_calendars as xc
except ImportError:  # pragma: no cover
    xc = None
MIN = 60_000_000
H = 60 * MIN


def i64(a):
    return np.asarray(a, dtype=np.float64).astype(np.int64)


def decode_chunks(enc):
    """The buckets of an encoding, one entry at a time: ``(starts, ends, dates)``, and the parts'
    ``(starts, ends)``, without expanding the whole table at once (a one-minute "FX" table is 49 million
    buckets)."""
    one = calendars.Encoding(enc.shapes, None, 0)
    for entry in enc.entries:
        one.entries = [entry]
        s, e, d, ps, pe, _ = calendars.decode(one)
        yield s, e, d, ps, pe


def check_round_trip(test, tab, label=None):
    """The encoding of ``tab`` decodes to its arrays bit for bit, piece by piece (so tables of any size)."""
    enc = tab.encoding()
    want = ((i64(a) for a in tab.piece(k)) for k in range(tab.first_year, tab.last_year + 1))
    parts = ((i64(a) for a in tab.parts(k)[:2]) for k in range(tab.first_year, tab.last_year + 1))
    got_b = [np.concatenate(x) for x in zip(*[c[:3] for c in decode_chunks(enc)])]
    got_p = [np.concatenate(x) for x in zip(*[c[3:] for c in decode_chunks(enc)])]
    want_b = [np.concatenate(x) for x in zip(*[tuple(w) for w in want])]
    want_p = [np.concatenate(x) for x in zip(*[tuple(p) for p in parts])]
    for g, w, what in zip(got_b + got_p, want_b + want_p, ("starts", "ends", "dates", "part starts", "part ends")):
        test.assertTrue(np.array_equal(g, w), f"{label or tab.label}: {what} differ")
    test.assertEqual(enc.buckets, len(want_b[0]))
    if HAS_RUST:  # and the Rust parser accepts it: the encoder writes the form the parser checks
        from weir import engine_rust

        class Bare:
            inputs = []
        text = ("weir-ir 12\ninput 0 t Time time\noutput 0 y Ratio\ninputs 1\n" + "\n".join(enc.lines(0))
                + "\nnodes 2\ninput 0 1 0.0\ntf 2 0 0 6 6.0 0.0 0.0 0.0 1.0 0.0\noutput 1\n")
        engine_rust.RustProgram(Bare(), text)


class Encoding(unittest.TestCase):
    @unittest.skipIf(xc is None, "exchange_calendars is not installed")
    def test_exchange_tables_round_trip(self):
        for code in ("XNYS", "CMES", "XLON", "XHKG"):
            cal = calendars.resolve(code)
            for spec in ("1D", "1W", "month", "1h", "30min", "1min"):
                with self.subTest(code=code, spec=spec):
                    tab = cal.table(spec)
                    check_round_trip(self, tab)
                    self.assertEqual(calendars.decode(tab.encoding())[0][0], tab.bounds()[0])
            calendars.clear_cache()  # the one-minute pieces are large

    def test_fx_tables_round_trip(self):
        for spec in ("1D", "1W", "month", "1h", "30min", "1min"):
            with self.subTest(spec=spec):
                check_round_trip(self, calendars.fx().table(spec))
                calendars.clear_cache()

    def test_local_tables_round_trip_across_dst(self):
        for tz in ("America/New_York", "Australia/Lord_Howe", "Europe/London", "Asia/Kolkata"):
            cal = Calendar(tz, start="1995-01-01", end="2030-12-31")
            for spec in ("1D", "1W", "month", "4h", "1h", "30min"):
                with self.subTest(tz=tz, spec=spec):
                    check_round_trip(self, cal.table(spec))

    def test_random_calendars_round_trip(self):
        for seed in range(40):
            rng = random.Random(seed)
            d0 = pd.Timestamp("2010-01-01")
            cal = describe(random_desc(rng, d0, d0 + pd.Timedelta(days=5000)), start="2010-01-01", end="2023-12-31")
            for spec in ("1D", "1W", "month", "2h", "1h", "15min"):
                with self.subTest(seed=seed, spec=spec):
                    check_round_trip(self, cal.table(spec))

    def test_the_encoder_is_deterministic(self):
        cal = Calendar.session("America/Chicago", "08:30", "15:00", breaks=("11:00", "11:30"),
                               holidays=["2021-07-05"], early_closes={"2021-11-26": "12:00"},
                               start="2015-01-01", end="2025-12-31")
        tab = cal.table("1h")
        first = tab.encoding().lines(0)
        calendars.clear_cache()                     # rebuilt from scratch, pieces in another order
        tab.piece(2024)
        tab.piece(2016)
        self.assertEqual(tab.encoding().lines(0), first)
        same_rules = Calendar.session("America/Chicago", "08:30", "15:00", breaks=("11:00", "11:30"),
                                      holidays=["2021-07-05"], early_closes={"2021-11-26": "12:00"},
                                      start="2015-01-01", end="2025-12-31")
        self.assertIs(same_rules.table("1h"), tab)  # interned: equal calendars are one table

    def test_a_run_is_canonical(self):
        # every run of one bucket has steps of 0, and a group repeats a block at least twice and saves lines
        for code_or_cal in ("FX", Calendar("Europe/Berlin", start="2000-01-01", end="2010-12-31")):
            cal = calendars.resolve(code_or_cal) if isinstance(code_or_cal, str) else code_or_cal
            enc = cal.table("1h").encoding()
            runs = [r for kind, e in enc.entries for r in ([e] if kind == "run" else e[3])]
            self.assertTrue(all(r[0] > 1 or (r[2] == 0 and r[4] == 0) for r in runs))
            for kind, e in enc.entries:
                if kind == "group":
                    self.assertGreaterEqual(e[0], 2)
                    self.assertGreater(e[0] * len(e[3]), 1 + len(e[3]))

    def test_sizes(self):
        """The sizes reported in the PR (design 0018, §13): 20 years of XNYS "1D" and "1h", CMES "1D", and
        "FX" "1min" over its whole range."""
        sizes = {}
        tables = [("FX 1min", calendars.fx().table("1min"))]
        if xc is not None:
            for code, spec in (("XNYS", "1D"), ("XNYS", "1h"), ("CMES", "1D")):
                cal = Calendar.exchange(code, start="2005-01-01", end="2024-12-31")
                tables.append((f"{code} {spec}", cal.table(spec)))
        for name, tab in tables:
            text = "\n".join(tab.encoding().lines(0)) + "\n"
            sizes[name] = (tab.encoding().buckets, text.count("\n"), len(text))
            self.assertLess(len(text), 200_000, name)
        calendars.clear_cache()
        if os.environ.get("WEIR_SIZES"):
            print(json.dumps(sizes, indent=1), file=sys.stderr)


def saved(sig):
    return "".join(line for line in sig.saved_ir().splitlines(True) if not line.startswith("writer "))


class Fingerprints(unittest.TestCase):
    def test_the_text_names_the_table_not_the_process_id(self):
        # a fresh process that builds other tables first gives the same text and fingerprint
        code = ("import sys; sys.path.insert(0, %r); sys.path.insert(0, %r)\n"
                "from weir import calendars\n"
                "for tz in ('Asia/Tokyo', 'Europe/Paris', 'America/Chicago'):\n"
                "    calendars.continuous(tz).table('1D')\n"
                "import test_timeframes_rust as m\n"
                "print(m.per_session.saved_ir(), end='')\n") % (os.path.join(HERE, "..", "python"), HERE)
        other = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
        self.assertEqual(other, per_session.saved_ir())
        tf = [line for line in other.splitlines() if line.startswith("tf ")]
        self.assertTrue(tf and all(line.endswith(" 0.0") for line in tf), tf)  # the file's table 0

    def test_the_table_and_its_range_are_fingerprinted(self):
        fp = _snap.fingerprint(per_session.saved_ir())
        shorter = Calendar.session("America/New_York", "09:30", "16:00", start="2020-01-01", end="2024-12-30")
        later = Calendar.session("America/New_York", "09:30", "16:30", start="2020-01-01", end="2024-12-31")
        for cal in (shorter, later):
            @signal
            def other(t: Time, x: Ratio) -> Ratio:
                return rolling_mean(timeframe("1D", bar="30min", calendar=cal).last(x), 3)
            self.assertNotEqual(_snap.fingerprint(other.saved_ir()), fp)
            self.assertEqual(saved(other).replace("signal other", "signal per_session").split("calendar")[0],
                             saved(per_session).split("calendar")[0])  # only the table differs

    def test_programs_without_timeframes_keep_their_text(self):
        @signal
        def plain(t: Time, x: Ratio) -> Ratio:
            return rolling_mean(x, 5)
        self.assertTrue(plain.saved_ir().startswith("weir-ir 7\n"))
        self.assertNotIn("calendar", plain.ir.to_text())


# --- an exchange code's default range doesn't depend on today (review of LUC-72) -----------------------
SHIFTED = """
import sys
import pandas as pd
_now = pd.Timestamp.now
shift = pd.Timedelta(days=int(sys.argv[1]))
pd.Timestamp.now = classmethod(lambda cls, tz=None: _now(tz) + shift)
pd.Timestamp.today = classmethod(lambda cls, tz=None: _now(tz) + shift)
sys.path.insert(0, %r)
import numpy as np
import weir
from weir import Ratio, Time, rolling_mean, signal, snapshot, timeframe

@signal
def xnys_mean(t: Time, x: Ratio) -> Ratio:
    return rolling_mean(timeframe("1D", bar="30min", calendar="XNYS").last(x), 3)

text = xnys_mean.saved_ir()
print("%%016x" %% snapshot.fingerprint(text), len(text))
t = pd.date_range("2024-06-03 13:30", "2024-06-14 19:30", freq="30min", tz="UTC").as_unit("ns").asi8 / 1e3
if sys.argv[2] == "save":
    live = xnys_mean.live(engine=sys.argv[3])
    live.warmup(t=t[:200], x=np.arange(200.0))
    live.save_state(sys.argv[4])
elif sys.argv[2] == "load":
    again = weir.load_state(xnys_mean, sys.argv[4], engine=sys.argv[3])
    print(again.update(t=t[200], x=1.0))
""" % os.path.join(HERE, "..", "python")


@unittest.skipIf(xc is None, "exchange_calendars is not installed")
class ExchangeDefaultRange(unittest.TestCase):
    def run_shifted(self, days, *args):
        out = subprocess.run([sys.executable, "-c", SHIFTED, str(days), *(args or ("text",))], capture_output=True,
                             text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        return out.stdout

    def test_the_text_and_fingerprint_are_the_same_on_any_day(self):
        # exchange_calendars' own default range runs from 20 years before today to a year after it
        texts = {d: self.run_shifted(d) for d in (0, 1, 45, 400, -800)}
        self.assertEqual(len(set(texts.values())), 1, texts)
        cal = Calendar.exchange("XNYS")
        self.assertEqual((str(cal.start), str(cal.end)), ("2000-01-03", "2035-12-31"))

    def test_a_snapshot_saved_today_restores_tomorrow(self):
        import tempfile
        engines = ["python", "rust"] if HAS_RUST else ["python"]
        with tempfile.TemporaryDirectory() as tmp:
            for engine in engines:
                path = os.path.join(tmp, f"{engine}.weir-state")
                self.run_shifted(0, "save", engine, path)
                for other in engines:
                    out = self.run_shifted(1, "load", other, path).splitlines()
                    self.assertEqual(len(out), 2, out)

    def test_every_exchange_code_resolves_with_its_default_range_clipped_to_its_bounds(self):
        # XDFM's data starts in 2022 and XSAU's in 2021: the default range is clipped to them (review of LUC-72)
        import datetime as dt
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for code in xc.get_calendar_names(include_aliases=False):
                with self.subTest(code=code):
                    cls = type(xc.get_calendar(code))
                    lo, hi = cls.bound_min(), cls.bound_max()
                    d0 = max(dt.date(2000, 1, 1), lo.date() if lo is not None else dt.date(2000, 1, 1))
                    d1 = min(dt.date(2035, 12, 31), hi.date() if hi is not None else dt.date(2035, 12, 31))
                    try:
                        xc.get_calendar(code, start=str(d0), end=str(d1))
                    except Exception as e:  # pragma: no cover: a range the package itself can't build
                        self.skipTest(f"exchange_calendars can't build {code} over {d0}..{d1}: {e}")
                    cal = Calendar.exchange(code)
                    self.assertGreaterEqual(cal.start, d0)
                    self.assertLessEqual(cal.end, d1)
                    self.assertLessEqual((cal.start - d0).days, 10)   # the first session on or after the start
                    self.assertLessEqual((d1 - cal.end).days, 10)
        xdfm = Calendar.exchange("XDFM")
        self.assertEqual(str(xdfm.start), "2022-01-03")
        self.assertEqual(str(Calendar.exchange("XDFM", start="2023-01-02", end="2024-12-31").start), "2023-01-02")

    def test_start_and_end_still_override(self):
        cal = Calendar.exchange("XNYS", start="2024-01-01", end="2024-12-31")
        self.assertEqual((str(cal.start), str(cal.end)), ("2024-01-02", "2024-12-31"))


SESSION = Calendar.session("America/New_York", "09:30", "16:00", start="2020-01-01", end="2024-12-31")


@signal
def per_session(t: Time, x: Ratio) -> Ratio:
    return rolling_mean(timeframe("1D", bar="30min", calendar=SESSION).last(x), 3)


# --- Rust == Python on the random generators of phases 1 and 2 ---------------------------------------
def all_cases():
    yield from (("utc", s, sig, data) for s, sig, data in random_cases())
    yield from (("calendar", s, sig, data) for s, sig, data in calendar_cases())


def outputs(res):
    return res.to_numpy().T


@unittest.skipUnless(HAS_RUST, "the Rust engine is not built")
class RustEqualsPython(unittest.TestCase):
    def setUp(self):
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", WeirWarning)

    def tearDown(self):
        self._w.__exit__(None, None, None)

    def test_every_schedule_on_random_programs(self):
        for gen, seed, sig, (t, a, b) in all_cases():
            with self.subTest(gen=gen, seed=seed):
                ref = outputs(sig.backtest(t=t, a=a, b=b, engine="python"))
                self.assertTrue(same(outputs(sig.backtest(t=t, a=a, b=b, engine="rust")), ref), "Rust backtest")
                for engine in ("python", "rust"):
                    live = sig.live(engine=engine)
                    rows = [live.update(t=t[i], a=a[i], b=b[i]) for i in range(len(t))]
                    got = np.array([[r[k] for r in rows] for k in sig.output_names])
                    self.assertTrue(same(got, ref), f"{engine} live")
                    warm = outputs(sig.live(engine=engine).warmup(t=t, a=a, b=b))
                    self.assertTrue(same(warm, ref), f"{engine} warm-up")

    def test_snapshots_are_the_same_bytes_and_restore_across_engines(self):
        for gen, seed, sig, (t, a, b) in all_cases():
            if seed % 3:
                continue
            with self.subTest(gen=gen, seed=seed):
                ref = outputs(sig.backtest(t=t, a=a, b=b, engine="python"))
                rng = random.Random(seed)
                for k in sorted(rng.sample(range(1, len(t)), min(4, len(t) - 1))):
                    py, rs = sig.live(engine="python"), sig.live(engine="rust")
                    py.warmup(t=t[:k], a=a[:k], b=b[:k])
                    rs.warmup(t=t[:k], a=a[:k], b=b[:k])
                    state = py.state_bytes()
                    self.assertEqual(rs.state_bytes(), state, f"the snapshots after {k} rows differ")
                    for src, dst in (("python", "rust"), ("rust", "python")):
                        again = weir.load_state(sig, state, engine=dst)
                        rest = outputs(again.warmup(t=t[k:], a=a[k:], b=b[k:]))
                        self.assertTrue(same(rest, ref[:, k:]), f"{src} -> {dst} at row {k}")

    def test_panels(self):
        for gen, seed, sig, (t, a, b) in all_cases():
            if seed % 4:
                continue
            with self.subTest(gen=gen, seed=seed):
                rng = np.random.default_rng(seed)
                keep = rng.random(len(t)) < 0.6
                ts = pd.to_datetime(np.r_[t, t[keep]].astype(np.int64), unit="us")
                inst = ["A"] * len(t) + ["B"] * int(keep.sum())
                df = pd.DataFrame({"a": np.r_[a, a[keep]], "b": np.r_[b, b[keep]]},
                                  index=pd.MultiIndex.from_arrays([ts, inst])).sort_index(level=0, sort_remaining=True)
                py, rs = sig.backtest(df, engine="python"), sig.backtest(df, engine="rust")
                self.assertTrue(same(py.to_numpy(), rs.to_numpy()))
                alone = sig.backtest(t=t[keep], a=a[keep], b=b[keep], engine="rust")
                self.assertTrue(same(rs.xs("B", level=1).to_numpy(), alone.to_numpy()), "lane B gates on its rows")


def sparse_rows(sessions, bar, rng, every):
    """A few consecutive bars of one session in every ``every`` sessions: rows months or years apart, so the
    cursor jumps over long stretches of the table."""
    t = []
    for o, c, _, _, _ in sessions[::every]:
        n = int(rng.integers(1, 6))
        start = o + bar * int(rng.integers(0, max(1, (c - o) // bar - n)))
        t += [start + bar * k for k in range(n) if start + bar * k < c]
    return np.array(sorted(set(t)), dtype=np.float64)


@unittest.skipUnless(HAS_RUST, "the Rust engine is not built")
class LongJumps(unittest.TestCase):
    """Rust == Python where the cursor jumps a long way: a few bars every few months over a whole exchange range
    (2000 to 2035), and over decades of a local "24/7" calendar (review of LUC-72)."""

    def check(self, cal, spec, bar, sessions, every, seed):
        @signal
        def sparse(t: Time, x: Ratio) -> {"last": Ratio, "sf": Ratio, "date": Ratio, "start": Time, "mean": Ratio}:
            tf = timeframe(spec, bar=bar, calendar=cal)
            return {"last": tf.last(x), "sf": tf.so_far.max(x), "date": tf.date, "start": tf.start,
                    "mean": rolling_mean(tf.last(x), 2)}

        rng = np.random.default_rng(seed)
        bar_us = {"30min": 30 * MIN, "1h": H}[bar]
        t = sparse_rows(sessions, bar_us, rng, every)
        x = np.round(rng.normal(100, 5, len(t)), 2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", WeirWarning)
            py = outputs(sparse.backtest(t=t, x=x, engine="python"))
            rs = outputs(sparse.backtest(t=t, x=x, engine="rust"))
            live = outputs(sparse.live(engine="rust").warmup(t=t, x=x))
        self.assertGreater(len(t), 50)
        self.assertTrue(same(py, rs), f"{spec}: Rust != Python")
        self.assertTrue(same(live, rs), f"{spec}: live != backtest")
        self.assertGreater(np.isfinite(rs[0]).sum(), 10)

    @unittest.skipIf(xc is None, "exchange_calendars is not installed")
    def test_a_whole_exchange_range(self):
        import datetime as dt
        cal = Calendar.exchange("XNYS")
        sessions = cal.sessions(dt.date(2000, 2, 1), dt.date(2035, 11, 30))  # whole months and weeks
        for k, spec in enumerate(("1D", "1h", "1W", "month")):
            with self.subTest(spec=spec):
                self.check("XNYS", spec, "30min", sessions, 47 + 13 * k, k)

    def test_decades_of_a_local_calendar(self):
        import datetime as dt
        cal = Calendar("America/New_York", start="1971-01-01", end="2090-12-31")
        days = [(calendars.instant(d, dt.timedelta(hours=9), calendars.zone(cal.tz)),
                 calendars.instant(d, dt.timedelta(hours=17), calendars.zone(cal.tz)), None, None, 0)
                for d in (dt.date(1971, 1, 4) + dt.timedelta(days=i) for i in range(0, 43000, 97))]
        for k, spec in enumerate(("1D", "4h", "1W", "month")):
            with self.subTest(spec=spec):
                self.check(cal, spec, "1h", days, 1, 10 + k)


# --- errors -----------------------------------------------------------------------------------------------
@unittest.skipUnless(HAS_RUST, "the Rust engine is not built")
class Errors(unittest.TestCase):
    def message(self, fn):
        try:
            fn()
        except ValueError as e:
            return str(e)
        raise AssertionError("not rejected")

    def test_rust_rejects_with_the_python_engines_messages(self):
        days = pd.date_range("2024-12-30 14:30", "2024-12-31 20:30", freq="30min", tz="UTC")
        t = days.as_unit("ns").asi8 / 1000.0
        x = np.arange(len(t), dtype=float)
        past = pd.Timestamp("2025-01-02 14:30", tz="UTC").value / 1000.0
        for what, fn in [
            ("live, past the range", lambda e: per_session.live(engine=e).update(t=past, x=1.0)),
            ("live, too close", lambda e: (lambda live: (live.update(t=t[0], x=1.0), live.update(t=t[0] + MIN, x=1.0))
                                           )(per_session.live(engine=e))),
            ("warm-up", lambda e: per_session.live(engine=e).warmup(t=np.r_[t, past], x=np.r_[x, 1.0])),
            ("warm-up, too close", lambda e: per_session.live(engine=e).warmup(t=np.r_[t[:3], t[2] + 1.0],
                                                                                x=np.ones(4))),
            ("backtest", lambda e: per_session.backtest(t=np.r_[t, past], x=np.r_[x, 1.0], engine=e)),
            ("panel", lambda e: per_session.live(universe=["A"], engine=e).update(
                pd.Timestamp(int(past), unit="us"), {"A": {"x": 1.0}})),
        ]:
            with self.subTest(what):
                self.assertEqual(self.message(lambda: fn("rust")), self.message(lambda: fn("python")))

    def test_a_panels_first_row_outside_the_range_in_rust_is_pythons(self):
        """Rust's own check, through the C ABI (the Python checks skipped), names the row Python names: the
        earliest in time, the lowest lane on a tie."""
        from unittest import mock
        from weir import engine_py
        t = pd.date_range("2024-12-30 14:30", "2024-12-31 20:30", freq="30min", tz="UTC").as_unit("ns").asi8 / 1e3
        T = len(t)
        for bad0, bad1, want in [(10, 5, (5, 1)), (5, 10, (5, 0)), (7, 7, (7, 0))]:
            grid = np.stack([t, t], axis=1)
            grid[bad0:, 0] += 4e15
            grid[bad1:, 1] += 4e15
            x = np.ones((T, 2))
            with self.assertRaisesRegex(ValueError, f"row {want[0]} .*outside the calendar"):
                engine_py.tf_panel_checks(per_session.ir, [grid, x], np.ones((T, 2), bool))
            prog = weir.engine_rust.RustProgram(per_session.ir, per_session.program_text())
            with mock.patch.object(engine_py, "tf_panel_checks", lambda *a, **k: None):
                with self.assertRaisesRegex(RuntimeError, f"of lane {want[1]} at row {want[0]} "):
                    prog.batch_panel([grid, x], np.ones((T, 2), bool))

    def test_a_rejected_update_changes_nothing(self):
        t = pd.date_range("2024-12-30 14:30", "2024-12-31 20:30", freq="30min", tz="UTC").as_unit("ns").asi8 / 1e3
        for engine in ("python", "rust"):
            live = per_session.live(engine=engine)
            live.warmup(t=t[:5], x=np.ones(5))
            before = live.state_bytes()
            with self.assertRaises(ValueError):
                live.update(t=t[4] + MIN, x=2.0)
            with self.assertRaises(ValueError):
                live.update(t=t[-1] + 400 * H, x=2.0)
            self.assertEqual(live.state_bytes(), before)


# --- compatibility -------------------------------------------------------------------------------------
class Compatibility(unittest.TestCase):
    def test_programs_without_timeframes_are_unchanged(self):
        """Every digest of ``tests/fixtures/timeframes_compat.json``, recorded on main before LUC-72: saved
        text, IR text, fingerprint and outputs on both engines."""
        import timeframes_compat
        with open(os.path.join(HERE, "fixtures", "timeframes_compat.json")) as f:
            before = json.load(f)
        now = timeframes_compat.digests()
        self.assertEqual(sorted(now), sorted(before))
        for name, d in before.items():
            got = {k: v for k, v in now[name].items() if k in d}
            if not HAS_RUST:
                d = {k: v for k, v in d.items() if "rust" not in k}
            self.assertEqual(got, d, name)


if __name__ == "__main__":
    unittest.main()
