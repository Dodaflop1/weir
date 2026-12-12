"""Timestamps (#3, phase 1): the Time type, validation, and calendar fields.

Calendar fields are checked against an independent per-element computation
with `zoneinfo`, around DST transitions in many zones. Random programs over
irregular timestamps (gaps, duplicates, DST) must keep the three guarantees:
backtest == live, causality, and Rust == Python."""

import datetime as dt
import os
import random
import sys
import unittest
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

os.environ["NO_COLOR"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import (Bool, Duration, Orders, Price, Ratio, Time, WeirError, day_of_month, ema, hour, hours,  # noqa: E402
                  lag, local_date, minute, minute_of_day, minutes, month, rolling_mean, seconds, signal, strategy,
                  units, weekday, where, year)
from weir.clock import calendar_field  # noqa: E402
from weir.compiler import Signal  # noqa: E402

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
ZONES = ["UTC", "America/New_York", "America/Chicago", "America/Los_Angeles", "America/Sao_Paulo",
         "America/St_Johns", "Europe/London", "Europe/Berlin", "Europe/Moscow", "Asia/Kolkata", "Asia/Kathmandu",
         "Asia/Tokyo", "Asia/Shanghai", "Australia/Sydney", "Australia/Lord_Howe", "Australia/Adelaide",
         "Pacific/Auckland", "Pacific/Chatham", "Africa/Cairo", "Asia/Tehran"]
EPOCH = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)


def same(a, b) -> bool:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and bool(np.all((np.isnan(a) & np.isnan(b)) | (a.view(np.int64) == b.view(np.int64))))


def codes(fn) -> list:
    try:
        Signal(fn)
    except WeirError as e:
        return e.codes
    return []


def us_of(ts: dt.datetime) -> int:
    return (ts - EPOCH) // dt.timedelta(microseconds=1)


def transitions(tz, years=range(2000, 2031)):
    """UTC instants (us) where the zone's offset changes, found by bisection."""
    z, out = ZoneInfo(tz), []
    for y in years:
        a = dt.datetime(y, 1, 1, tzinfo=dt.timezone.utc)
        for _ in range(12):
            b = a + dt.timedelta(days=31)
            if a.astimezone(z).utcoffset() != b.astimezone(z).utcoffset():
                lo, hi = a, b
                while hi - lo > dt.timedelta(seconds=1):
                    mid = lo + (hi - lo) / 2
                    lo, hi = (mid, hi) if mid.astimezone(z).utcoffset() == lo.astimezone(z).utcoffset() else (lo, mid)
                out.append(us_of(hi))
            a = b
    return out


def irregular_times(T, seed, start="2024-03-01", tz_jump=True):
    """Irregular, non-decreasing timestamps: random gaps, duplicates, and jumps
    over nights and weekends, spanning DST changes."""
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(600e6, T)                       # ~10 minutes on average
    gaps[rng.random(T) < 0.08] = 0.0                       # duplicates (several ticks in one us)
    if tz_jump:
        gaps[rng.random(T) < 0.01] += 60 * 3600e6          # weekend-sized jumps
    t0 = us_of(pd.Timestamp(start, tz="UTC").to_pydatetime())
    return t0 + np.floor(np.cumsum(gaps))


class Calendar(unittest.TestCase):
    def reference(self, field, tz, us):
        z = ZoneInfo(tz)
        out = []
        for u in us:
            loc = (EPOCH + dt.timedelta(microseconds=int(u))).astimezone(z)
            out.append({"year": loc.year, "month": loc.month, "day_of_month": loc.day, "weekday": loc.weekday(),
                        "hour": loc.hour, "minute": loc.minute, "minute_of_day": loc.hour * 60 + loc.minute,
                        "local_date": (loc.date() - dt.date(1970, 1, 1)).days}[field])
        return np.array(out, dtype=np.float64)

    def test_fields_match_zoneinfo_around_dst_transitions(self):
        rng = np.random.default_rng(0)
        fields = ["year", "month", "day_of_month", "weekday", "hour", "minute", "minute_of_day", "local_date"]
        n_transitions = 0
        for tz in ZONES:
            edges = transitions(tz)
            n_transitions += len(edges)
            near = [e + d for e in edges for d in (-3600e6, -1, 0, 1, 1800e6, 3600e6 - 1, 3600e6)]
            spread = rng.integers(us_of(dt.datetime(1975, 1, 1, tzinfo=dt.timezone.utc)),
                                  us_of(dt.datetime(2045, 1, 1, tzinfo=dt.timezone.utc)), 300)
            us = np.array(sorted(near + list(spread) + [0, -1, 86_400_000_000 - 1]), dtype=np.float64)
            for f in fields:
                with self.subTest(tz=tz, field=f):
                    self.assertTrue(same(calendar_field(f, tz, us), self.reference(f, tz, us)))
                    # the live path computes one tick at a time with the same function
                    one = np.array([calendar_field(f, tz, us[i:i + 1])[0] for i in range(0, len(us), 37)])
                    self.assertTrue(same(one, calendar_field(f, tz, us)[::37]))
        self.assertGreater(n_transitions, 400)


@signal
def session(t: Time, close: Price) -> {"new_day": Bool, "weekday": Ratio, "minute": Ratio, "gap": Bool,
                                        "since": Duration, "open_ma": Price}:
    ny = "America/New_York"
    d = local_date(t, ny)
    new_day = d != lag(d, 1)
    m = minute_of_day(t, ny)
    return {"new_day": new_day, "weekday": weekday(t, ny), "minute": m, "gap": t - lag(t, 1) > minutes(30),
            "since": t - lag(t, 3), "open_ma": rolling_mean(where((m >= 570.0) & (m < 960.0), close), 5)}


class Signals(unittest.TestCase):
    def data(self, T=500, seed=0):
        t = irregular_times(T, seed)
        close = 100 + np.cumsum(np.random.default_rng(seed).normal(0, 1, T))
        return t, close

    def test_backtest_equals_live_and_engines_agree(self):
        t, close = self.data()
        ref = session.backtest(t=t, close=close, engine="python").to_numpy()
        for engine in ENGINES:
            out = session.backtest(t=t, close=close, engine=engine).to_numpy()
            live = session.live(engine=engine)
            rows = pd.DataFrame([live.update(t=a, close=b) for a, b in zip(t, close)]).to_numpy()
            with self.subTest(engine=engine):
                self.assertTrue(same(out, ref))
                self.assertTrue(same(rows, ref))
                self.assertTrue(same(session.live(engine=engine).warmup(t=t, close=close).to_numpy(), ref))
        self.assertTrue(np.nansum(ref[:, 0]) > 5)  # days changed
        self.assertTrue(same(ref[3:, 4], t[3:] - t[:-3]))

    def test_timestamp_sources_agree(self):
        t, close = self.data(T=200, seed=1)
        base = session.backtest(t=t, close=close)
        idx = pd.to_datetime(t.astype(np.int64), unit="us", utc=True)
        variants = {
            "tz-aware index": pd.DataFrame({"close": close}, index=idx),
            "index in another zone": pd.DataFrame({"close": close}, index=idx.tz_convert("Asia/Tokyo")),
            "naive UTC column": pd.DataFrame({"t": idx.tz_localize(None), "close": close}),
            "datetime64[ns] array": {"t": idx.tz_localize(None).values, "close": close},
            "integer us": {"t": t.astype(np.int64), "close": close},
        }
        for what, data in variants.items():
            with self.subTest(what):
                self.assertTrue(same(session.backtest(data).to_numpy(), base.to_numpy()))
        live = session.live()
        rows = [live.update(t=ts.to_pydatetime(), close=c) for ts, c in zip(idx, close)]
        self.assertTrue(same(pd.DataFrame(rows).to_numpy(), base.to_numpy()))

    def test_bad_timestamps_are_rejected(self):
        t, close = self.data(T=50, seed=2)
        back = t.copy()
        back[20] = back[19] - 1
        with self.assertRaisesRegex(ValueError, "row 20"):
            session.backtest(t=back, close=close)
        with self.assertRaisesRegex(ValueError, "whole microseconds"):
            session.backtest(t=t + 0.5, close=close)
        nat = pd.to_datetime(t.astype(np.int64), unit="us").values.copy()
        nat[3] = np.datetime64("NaT", "ns")
        with self.assertRaisesRegex(ValueError, "NaT"):
            session.backtest(t=nat, close=close)
        with self.assertRaisesRegex(KeyError, "timestamp input `t`"):
            session.backtest(close=close)

    def test_a_tick_back_in_time_is_rejected_without_touching_state(self):
        # The engine checks before any kernel runs (0006 D5). `gap` reads only
        # its single output, so both the one-output and all-outputs paths run.
        t, close = self.data(T=120, seed=3)

        @signal
        def gap(t: Time, close: Price) -> Price:
            return weir.rolling_mean(close, "2h") + ema(close, 5)

        for sig in (session, gap):
            ref = np.asarray(sig.backtest(t=t, close=close))
            for engine in ENGINES:
                live = sig.live(engine=engine)
                rows = []
                for i, (a, b) in enumerate(zip(t, close)):
                    if i == 60:
                        with self.assertRaisesRegex(ValueError, "timestamp `t` went backwards"):
                            live.update(t=t[40], close=999.0)
                    rows.append(live.update(t=a, close=b))
                with self.subTest(sig=sig.name, engine=engine):
                    self.assertTrue(same(pd.DataFrame(rows).to_numpy().ravel(), ref.ravel()))
                warm = sig.live(engine=engine)
                warm.warmup(t=t[:60], close=close[:60])
                with self.assertRaisesRegex(ValueError, "timestamp `t` went backwards"):
                    warm.warmup(t=t[30:40], close=close[30:40])
                with self.assertRaises(ValueError):
                    warm.update(t=t[10], close=1.0)
                tail = [warm.update(t=a, close=b) for a, b in zip(t[60:], close[60:])]
                with self.subTest(sig=sig.name, engine=engine, warm=True):
                    self.assertTrue(same(pd.DataFrame(tail).to_numpy().ravel(), ref[60:].ravel()))

    def test_strategies_take_timestamps(self):
        @strategy(size=units(1))
        def mondays(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            d = local_date(t, "America/New_York")
            first = d != lag(d, 1)
            return Orders(entry=where(first & (weekday(t, "America/New_York") == 0.0), 1.0, 0.0),
                          exit=first & (weekday(t, "America/New_York") == 4.0))

        idx = pd.date_range("2024-01-01 14:30", periods=24 * 90, freq="h", tz="UTC")
        c = 100 + np.cumsum(np.random.default_rng(4).normal(0, 0.3, len(idx)))
        df = pd.DataFrame({"open": c, "high": c + 0.2, "low": c - 0.2, "close": c}, index=idx)
        for engine in ENGINES:
            res = mondays.backtest(df, engine=engine)
            ny = idx.tz_convert("America/New_York")
            with self.subTest(engine=engine):
                self.assertGreater(len(res.trades), 8)
                self.assertTrue((ny[res.trades.entry_bar.to_numpy() - 1].dayofweek == 0).all())
                self.assertTrue((ny[res.trades.exit_bar.to_numpy() - 1].dayofweek == 4).all())


class TzAwareColumn(unittest.TestCase):
    """LUC-130: a tz-aware `t` column (a Series) went through `Series.tz_convert`, which converts the index,
    and raised "index is not a valid DatetimeIndex". It reads like the same timestamps as an index."""

    def frames(self):
        idx = pd.date_range("2024-03-01", periods=60, freq="1h", tz="UTC")
        px = 100 + np.cumsum(np.random.default_rng(3).normal(0, 1, len(idx)))
        df = pd.DataFrame({"open": px, "high": px + 1, "low": px - 1, "close": px}, index=idx)
        return df, df.reset_index(names="t"), df.tz_convert("America/New_York").reset_index(names="t")

    def test_a_signal(self):
        @signal
        def h(t: Time, close: Price) -> Ratio:
            return hour(t, "UTC") + close / close

        on_index, utc_col, ny_col = self.frames()
        for engine in ENGINES:
            want = h.backtest(on_index, engine=engine).to_numpy()
            for col in (utc_col, ny_col):
                with self.subTest(engine=engine, tz=str(col["t"].dt.tz)):
                    self.assertTrue(np.array_equal(h.backtest(col, engine=engine).to_numpy(), want))

    def test_a_strategy(self):
        @strategy
        def st(t: Time, open: Price, high: Price, low: Price, close: Price):
            return Orders(entry=where(hour(t, "UTC") == 10.0, 1.0, 0.0), exit=hour(t, "UTC") == 15.0)

        on_index, utc_col, ny_col = self.frames()
        for engine in ENGINES:
            want = st.backtest(on_index, engine=engine).bars.to_numpy()
            for col in (utc_col, ny_col):
                with self.subTest(engine=engine, tz=str(col["t"].dt.tz)):
                    got = st.backtest(col, engine=engine).bars.to_numpy()
                    self.assertTrue(np.array_equal(got, want, equal_nan=True))


class TypeRules(unittest.TestCase):
    def test_valid_time_arithmetic(self):
        @signal
        def ok(t: Time, x: Price) -> {"a": Duration, "b": Time, "c": Bool, "d": Ratio, "e": Time, "f": Time}:
            dt_ = t - lag(t, 1)
            return {"a": dt_, "b": t - minutes(5) + seconds(1), "c": (t > lag(t, 2)) & (dt_ >= hours(1)),
                    "d": dt_ / minutes(1), "e": where(x > 0.0, t), "f": lag(t, 1)}

        self.assertEqual(ok.output_type["a"], Duration)
        self.assertEqual(ok.output_type["d"], Ratio)

    def test_misuse_is_an_error(self):
        def add_times(t: Time):
            return (t + lag(t, 1)) > t

        def bare_number(t: Time):
            return t - 5

        def bare_duration(t: Time):
            return t - lag(t, 1) > 300

        def scale(t: Time):
            return (t * 2.0) > t

        def smooth(t: Time):
            return ema(t, 5) > t

        def mix(t: Time, x: Price):
            return t > x

        for fn in (add_times, bare_number, bare_duration, scale, smooth, mix):
            with self.subTest(fn.__name__):
                self.assertEqual(codes(fn), ["W0205"])

    def test_calendar_needs_the_timestamp_input(self):
        def lagged(t: Time):
            return hour(lag(t, 1)) > 3.0

        def price(t: Time, x: Price):
            return hour(x) > 3.0

        def zone(t: Time):
            return hour(t, "Mars/Olympus_Mons") > 3.0

        for fn in (lagged, price, zone):
            with self.subTest(fn.__name__):
                self.assertEqual(codes(fn), ["W0206"])

    def test_every_calendar_function_compiles(self):
        @signal
        def all_fields(t: Time) -> Ratio:
            tz = "Europe/London"
            return (year(t, tz) + month(t, tz) + day_of_month(t, tz) + weekday(t, tz) + hour(t, tz) + minute(t, tz)
                    + minute_of_day(t, tz) + local_date(t))

        self.assertEqual(len(all_fields.ir.derived), 8)
        self.assertIn("input local_date(t, UTC)", all_fields.explain())


def random_time_signal(seed):
    """Random programs whose leaves include calendar fields and elapsed time, and
    which draw time windows (phase 2) over random sub-expressions."""
    from test_guarantees import gen_num

    def prog(t: Time, x: Ratio):
        rng = random.Random(seed)
        tz = rng.choice(ZONES)
        leaves = [x, hour(t, tz) / 24.0, weekday(t, tz) - 3.0, (t - lag(t, 1)) / minutes(10),
                  where(local_date(t, tz) != lag(local_date(t, tz), 1), 1.0, 0.0), minute(t, tz) / 60.0]
        return gen_num(rng, leaves, rng.randint(3, 6), t)

    return Signal(prog, name=f"time_{seed}")


class RandomTimePrograms(unittest.TestCase):
    def test_guarantees(self):
        for seed in range(40):
            s = random_time_signal(seed)
            T = [0, 1, 7, 150, 400][seed % 5]
            t = irregular_times(T, seed)
            x = np.random.default_rng(seed).normal(0, 1, T)
            x[np.random.default_rng(seed + 1).random(T) < 0.05] = np.nan
            ref = s.backtest(t=t, x=x, engine="python")
            with self.subTest(seed=seed):
                for engine in ENGINES:
                    out = s.backtest(t=t, x=x, engine=engine)
                    live = s.live(engine=engine)
                    rows = np.array([live.update(a, b) for a, b in zip(t, x)])
                    self.assertTrue(same(rows, out) if T else len(rows) == 0)
                    if engine == "rust" and not any(n.op in ("log", "exp", "pow") for n in s.ir.walk()):
                        self.assertTrue(same(out, ref))
                if T > 10:  # causality: replace everything after k (time keeps increasing)
                    k = T // 2
                    t2 = np.r_[t[:k + 1], t[k] + np.floor(np.cumsum(np.random.default_rng(seed + 2).exponential(1e9, T - k - 1)))]
                    x2 = np.r_[x[:k + 1], np.random.default_rng(seed + 3).normal(0, 5, T - k - 1)]
                    self.assertTrue(same(s.backtest(t=t2, x=x2)[:k + 1], s.backtest(t=t, x=x)[:k + 1]))


if __name__ == "__main__":
    unittest.main()
