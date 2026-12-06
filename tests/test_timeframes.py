"""Higher timeframes inside a signal (design 0018, phase 1: "24/7" UTC, Python engine).

`day = timeframe("1D", bar="15min")`: `day.last(close)` is the last completed
day's close, held until the next day completes; `day.so_far.*` is the
developing day; a stateful op on daily values steps once per day.

Checked against two pandas oracles, built without the engine's bucket code:

* completed bars: `resample(label="left", closed="left")`, the first partial
  bucket dropped, then `merge_asof` on each row's end `t + bar` ("row t sees
  the latest counted bucket with end <= t + bar", §3.3);
* `so_far`: cumulative group ops within each bucket.

With the guarantees: backtest == live (row by row and warm-up) == a live
panel's `backtest(live.log)`, prefix equality, causality (changing, dropping or
moving later rows never changes an earlier output), on random programs and
data with gaps, NaNs, ties and mid-bucket starts. Planted bugs (§6) are each
caught by the test that should catch them (`PlantedBugs`)."""

import math
import os
import random
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

os.environ["NO_COLOR"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import (Bool, Orders, Price, Ratio, Time, WeirError, WeirWarning, bars_since, cummax, ema, engine_py,  # noqa: E402
                  lag, rolling_max, rolling_mean, rolling_std, scan, signal, strategy, timeframe, where, zscore)
from weir import compiler, engine_rust  # noqa: E402
from weir.compiler import Signal  # noqa: E402

HAS_RUST = weir.engine() == "rust"
ENGINES = ["python", "rust"] if HAS_RUST else ["python"]


def python_only(test) -> None:
    """Run ``test`` on the Python reference engine (for bugs planted there): `engine="auto"` picks Python while
    the Rust engine reads as unavailable."""
    p = mock.patch.object(engine_rust, "available", lambda: False)
    p.start()
    test.addCleanup(p.stop)

MIN = 60_000_000.0
H = 60 * MIN
D = 24 * H
W = 7 * D
T0 = 1_704_067_200_000_000.0  # 2024-01-01 00:00 UTC, a Monday
SPEC_US = {"1h": (H, 0.0), "4h": (4 * H, 0.0), "1D": (D, 0.0), "1W": (W, 4 * D)}
HOW = ["first", "last", "max", "min", "sum", "count"]
N_RANDOM = int(os.environ.get("WEIR_TF_N", "60"))


def same(a, b) -> bool:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and bool(np.all((np.isnan(a) & np.isnan(b)) | (a.view(np.int64) == b.view(np.int64))))


def close_enough(a, b, rtol=1e-12) -> bool:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return False
    m = ~np.isnan(a)
    return bool(np.all(np.abs(a[m] - b[m]) <= rtol * np.maximum(1.0, np.abs(b[m]))))


def codes(fn) -> list:
    try:
        Signal(fn)
    except WeirError as e:
        return e.codes
    return []


def bar_name(bar: float) -> str:
    return f"{int(bar // MIN)}min"


# --- data ------------------------------------------------------------------------
def bars(n, bar, *, start=T0, drop=0.0, nan=0.0, seed=0, period=None, drop_last=0.0, drop_buckets=0.0,
         origin=0.0):
    """``n`` slots of regular bars from ``start``, with random gaps (single bars,
    the last bar of a bucket, whole buckets) and NaN values; ``x`` is rounded so
    that ties happen."""
    rng = np.random.default_rng(seed)
    t = start + bar * np.arange(n)
    keep = rng.random(n) >= drop
    if period is not None:
        pos = np.fmod(t - origin, period)
        keep &= ~((pos == period - bar) & (rng.random(n) < drop_last))
        bucket = np.floor((t - origin) / period)
        gone = {b for b in np.unique(bucket) if rng.random() < drop_buckets}
        keep &= ~np.isin(bucket, list(gone))
    keep[0] = True
    t = t[keep]
    x = np.round(100 + np.cumsum(rng.normal(0, 1, len(t))), 1)
    x[rng.random(len(t)) < nan] = np.nan
    return t, x


# --- the oracles: pandas, not the engine's bucket code ----------------------------
def _index(us):
    return pd.to_datetime(us.astype(np.int64), unit="us")


def buckets(us, x, period, origin, how):
    """The counted buckets: (start, end, value) arrays, from pandas' resample."""
    s = pd.Series(x, index=_index(us))
    r = s.resample(pd.Timedelta(int(period), "us"), label="left", closed="left",
                   origin=pd.Timestamp(int(origin), unit="us"))
    agg = r.sum(min_count=1) if how == "sum" else getattr(r, how)()
    agg = agg[r.size().to_numpy() > 0]                       # a bucket with no rows makes no bar (D5)
    if agg.index[0] != s.index[0]:                           # a partial first bucket doesn't count (D5)
        agg = agg.iloc[1:]
    start = agg.index.as_unit("us").asi8.astype(np.float64)
    vals = agg.to_numpy(dtype=np.float64)
    if how == "count":
        vals = vals.astype(np.float64)
    return start, start + period, vals


def join(us, bar, end, vals):
    """Row t sees the latest counted bucket with end <= t + bar (§3.3)."""
    left = pd.DataFrame({"reach": us + bar})
    right = pd.DataFrame({"end": end.astype(np.float64), "v": vals, "k": np.arange(len(end), dtype=np.float64)})
    m = pd.merge_asof(left, right, left_on="reach", right_on="end", direction="backward")
    return m["v"].to_numpy(), m["k"].to_numpy()


def oracle_completed(us, x, period, origin, bar, how):
    start, end, vals = buckets(us, x, period, origin, how)
    return join(us, bar, end, vals)[0]


def oracle_series(us, x, period, origin, bar, how):
    """The completed series a stateful op on the timeframe steps through: the
    counted buckets that some row sees (a row that finishes two buckets, after a
    gap, ticks once, with the later one), and the rows each is seen from."""
    start, end, vals = buckets(us, x, period, origin, how)
    _, k = join(us, bar, end, vals)
    seen = np.unique(k[~np.isnan(k)]).astype(int)
    return start[seen], end[seen], vals[seen]


def oracle_so_far(us, x, period, origin, how):
    idx = _index(us)
    lab = (idx - pd.Timestamp(int(origin), unit="us")).floor(pd.Timedelta(int(period), "us")) \
        + pd.Timestamp(int(origin), unit="us")
    s = pd.Series(x, index=idx)
    g = pd.Series(lab, index=idx)
    if how == "max":
        out = s.groupby(g).cummax().groupby(g).ffill()
    elif how == "min":
        out = s.groupby(g).cummin().groupby(g).ffill()
    elif how == "sum":
        out = s.groupby(g).cumsum().groupby(g).ffill()
    elif how == "count":
        out = s.notna().astype(float).groupby(g).cumsum()
    elif how == "last":
        out = s.groupby(g).ffill()
    else:  # first non-NaN so far
        firsts = s.where(s.notna() & (s.notna().groupby(g).cumsum() == 1))
        out = firsts.groupby(g).ffill()
    out = out.to_numpy(dtype=np.float64).copy()
    if lab[0] != idx[0]:
        out[lab == lab[0]] = np.nan                         # the partial first bucket
    return out


# --- signals -------------------------------------------------------------------------
def accessor_signal(spec, bar, how, so_far=False):
    def fn(t: Time, x: Ratio):
        tf = timeframe(spec, bar=bar_name(bar))
        return getattr(tf.so_far if so_far else tf, how)(x)
    return Signal(fn, f"{'so_far_' if so_far else ''}{how}_{spec}")


def check_completed(spec, bar, us, x, hows=HOW):
    period, origin = SPEC_US[spec]
    for how in hows:
        got = accessor_signal(spec, bar, how).backtest(t=us, x=x)
        want = oracle_completed(us, x, period, origin, bar, how)
        ok = close_enough(got, want) if how == "sum" else same(got, want)
        assert ok, f"{how} on {spec}: completed bars differ from the pandas oracle"


def check_so_far(spec, bar, us, x, hows=HOW):
    period, origin = SPEC_US[spec]
    for how in hows:
        got = accessor_signal(spec, bar, how, so_far=True).backtest(t=us, x=x)
        want = oracle_so_far(us, x, period, origin, how)
        ok = close_enough(got, want) if how == "sum" else same(got, want)
        assert ok, f"so_far.{how} on {spec}: differs from the cumulative groupby oracle"


DATASETS = [  # (spec, bar, kwargs for `bars`)
    ("1D", 15 * MIN, dict(n=96 * 30)),
    ("1D", 15 * MIN, dict(n=96 * 30, start=T0 + 13 * H, drop=0.05, nan=0.05, seed=1, drop_last=0.3,
                          drop_buckets=0.1)),
    ("1D", H, dict(n=24 * 40, start=T0 + 5 * H, drop=0.1, nan=0.02, seed=2, drop_last=0.5)),
    ("1h", 15 * MIN, dict(n=4 * 300, start=T0 + 45 * MIN, drop=0.15, nan=0.05, seed=3, drop_last=0.4,
                          drop_buckets=0.05)),
    ("4h", H, dict(n=24 * 30, drop=0.1, nan=0.1, seed=4, drop_last=0.5)),
    ("1W", 4 * H, dict(n=6 * 7 * 12, start=T0 - 2 * D, drop=0.05, nan=0.03, seed=5, drop_last=0.5,
                       drop_buckets=0.1)),
    ("1D", H, dict(n=24 * 20, start=-3 * D - 7 * H, drop=0.1, nan=0.05, seed=6, drop_last=0.5)),  # before 1970
]


def dataset(spec, bar, kw):
    period, origin = SPEC_US[spec]
    return bars(bar=bar, period=period, origin=origin, **kw)


class Oracles(unittest.TestCase):
    def test_completed_bars_match_pandas_resample(self):
        for spec, bar, kw in DATASETS:
            with self.subTest(spec=spec, seed=kw.get("seed", 0)):
                check_completed(spec, bar, *dataset(spec, bar, kw))

    def test_so_far_matches_cumulative_groupby(self):
        for spec, bar, kw in DATASETS:
            with self.subTest(spec=spec, seed=kw.get("seed", 0)):
                check_so_far(spec, bar, *dataset(spec, bar, kw))

    def test_sum_is_a_neumaier_sum_in_row_order(self):
        us, x = dataset("1D", 15 * MIN, DATASETS[1][2])
        x = x * 1e8 + np.where(np.arange(len(x)) % 2, 1e-3, -1e-3)
        got = accessor_signal("1D", 15 * MIN, "sum").backtest(t=us, x=x)
        start, end, _ = buckets(us, x, D, 0.0, "sum")
        exact = []
        for s, e in zip(start, end):
            acc = engine_py._Neumaier()
            vals = x[(us >= s) & (us < e) & ~np.isnan(x)]
            for v in vals:
                acc.add(v)
            exact.append(acc.value() if len(vals) else np.nan)
        self.assertTrue(same(got, join(us, 15 * MIN, end, np.array(exact))[0]))

    def test_so_far_equals_completed_on_closing_rows(self):
        us, x = dataset("1D", 15 * MIN, DATASETS[1][2])

        @signal
        def both(t: Time, x: Ratio) -> {"done": Ratio, "dev": Ratio, "closed": Bool}:
            day = timeframe("1D", bar="15min")
            return {"done": day.max(x), "dev": day.so_far.max(x), "closed": day.closed}

        out = both.backtest(t=us, x=x)
        on_time = out.closed.to_numpy() == 1.0
        on_time &= np.fmod(us, D) == D - 15 * MIN  # closed by its own last bar, not after a gap
        self.assertTrue(on_time.any())
        self.assertTrue(same(out.done[on_time], out.dev[on_time]))

    def test_fields(self):
        us, x = dataset("1W", 4 * H, DATASETS[5][2])

        @signal
        def fields(t: Time, x: Ratio) -> {"start": Time, "end": Time, "date": Ratio, "closed": Bool}:
            wk = timeframe("1W", bar="4h")
            return {"start": wk.start, "end": wk.end, "date": wk.date, "closed": wk.closed}

        out = fields.backtest(t=us, x=x)
        start, end, _ = buckets(us, x, W, 4 * D, "count")
        _, k = join(us, 4 * H, end, np.zeros(len(end)))
        want_start = np.where(np.isnan(k), np.nan, start[np.nan_to_num(k).astype(int)])
        self.assertTrue(same(out.start, want_start))
        self.assertTrue(same(out.end - out.start, np.where(np.isnan(k), np.nan, W)))
        starts = _index(want_start[~np.isnan(want_start)])
        dates = (starts.normalize().as_unit("us").asi8 // 86_400_000_000).astype(float)
        self.assertTrue(same(out.date[~np.isnan(want_start)], dates))
        self.assertTrue((_index(want_start[~np.isnan(want_start)]).weekday == 0).all())  # Mondays
        closed = np.r_[True, np.diff(np.nan_to_num(k, nan=-1)) != 0] & ~np.isnan(k)
        self.assertTrue(same(out.closed, closed.astype(float)))


# --- hand cases (crypto, §6) ------------------------------------------------------------
@signal
def daily(t: Time, x: Ratio) -> {"close": Ratio, "closed": Bool, "high_so_far": Ratio}:
    day = timeframe("1D", bar="15min")
    return {"close": day.last(x), "closed": day.closed, "high_so_far": day.so_far.max(x)}


class HandCases(unittest.TestCase):
    def test_the_2345_bar_closes_the_day(self):
        us, x = bars(96 * 3, 15 * MIN)
        out = daily.backtest(t=us, x=x)
        rows = np.flatnonzero(out.closed.to_numpy() == 1.0)
        self.assertEqual(list(rows), [95, 191, 287])  # the 23:45 bars
        self.assertTrue(np.isnan(out.close[94]))
        self.assertEqual(out.close[95], x[95])          # in the 23:45 bar's outputs, computed at 00:00
        self.assertEqual(out.close[96], x[95])          # held through the next day
        self.assertEqual(out.close[190], x[95])

    def test_a_missing_2345_bar_closes_the_day_on_the_next_row_without_it(self):
        us, x = bars(96 * 2, 15 * MIN)
        keep = np.arange(len(us)) != 95
        out = daily.backtest(t=us[keep], x=x[keep])
        self.assertEqual(out.closed[95], 1.0)           # the 00:00 row
        self.assertEqual(out.close[95], x[94])          # day 1's last bar was 23:30; 00:00 doesn't count in it
        self.assertEqual(out.high_so_far[95], x[96])    # ... it opens day 2

    def test_a_stream_starting_at_midnight_counts_its_first_day(self):
        us, x = bars(96 * 2, 15 * MIN)
        self.assertEqual(daily.backtest(t=us, x=x).close[95], x[95])
        us2, x2 = us[1:], x[1:]                         # starts at 00:15: the first day is partial
        out = daily.backtest(t=us2, x=x2)
        self.assertTrue(np.isnan(out.close[:190]).all())
        self.assertTrue(np.isnan(out.high_so_far[:95]).all())
        self.assertEqual(out.closed[94], 0.0)           # a dropped bucket doesn't tick
        self.assertEqual(out.close[190], x2[190])

    def test_an_all_nan_day_closes_with_nan(self):
        us, x = bars(96 * 3, 15 * MIN)
        x[96:192] = np.nan

        @signal
        def f(t: Time, x: Ratio) -> {"last": Ratio, "sum": Ratio, "count": Ratio, "closed": Bool}:
            day = timeframe("1D", bar="15min")
            return {"last": day.last(x), "sum": day.sum(x), "count": day.count(x), "closed": day.closed}

        out = f.backtest(t=us, x=x)
        self.assertEqual(out.closed[191], 1.0)
        self.assertTrue(np.isnan(out["last"][191]) and np.isnan(out["sum"][191]))
        self.assertEqual(out["count"][191], 0.0)

    def test_a_day_with_no_rows_makes_no_bar(self):
        us, x = bars(96 * 4, 15 * MIN)
        keep = (us < T0 + D) | (us >= T0 + 2 * D)

        @signal
        def f(t: Time, x: Ratio) -> Ratio:
            day = timeframe("1D", bar="15min")
            return lag(day.last(x), 1)                  # the day before, among days that have bars

        out = f.backtest(t=us[keep], x=x[keep])
        self.assertEqual(out[-1], x[keep][-97])        # day 3's close, then day 4's: day 2 doesn't exist

    def test_hourly_and_weekly(self):
        us, x = bars(4 * 24 * 15, 15 * MIN, start=T0)

        @signal
        def f(t: Time, x: Ratio) -> {"h": Ratio, "w": Ratio}:
            return {"h": timeframe("1h", bar="15min").last(x), "w": timeframe("1W", bar="15min").last(x)}

        out = f.backtest(t=us, x=x)
        self.assertEqual(out.h[3], x[3])                 # 00:45 closes the 00:00 hour
        week_end = 4 * 24 * 7 - 1                        # Sunday 23:45
        self.assertTrue(np.isnan(out.w[week_end - 1]))
        self.assertEqual(out.w[week_end], x[week_end])

    def test_spacing_check(self):
        us, x = bars(96, 15 * MIN)
        with self.assertRaisesRegex(ValueError, "closer than the timeframe's bar"):
            daily.backtest(t=us / 3 + T0, x=x)           # 5-minute bars declared as 15 minutes
        with self.assertRaisesRegex(ValueError, "row 5"):
            daily.backtest(t=np.r_[us[:5], us[4] + MIN, us[5:] + MIN], x=np.r_[x[:5], 1.0, x[5:]])
        live = daily.live()
        live.update(t=us[0], x=1.0)
        with self.assertRaisesRegex(ValueError, "closer than"):
            live.update(t=us[0], x=2.0)                  # a duplicate timestamp
        with self.assertRaisesRegex(ValueError, "closer than"):
            live.update(t=us[0] + MIN, x=2.0)
        self.assertEqual(live.update(t=us[1], x=3.0)["high_so_far"], 3.0)  # the rejected updates changed nothing
        with self.assertRaisesRegex(ValueError, "closer than"):
            live.warmup(t=us[2:4] - 14 * MIN, x=x[2:4])

    def test_straddling_bars_warn_w0909(self):
        us, x = bars(96 * 2, 15 * MIN, start=T0 + 7 * MIN)  # 15-minute bars stamped at :07
        with self.assertWarns(WeirWarning) as w:
            out = daily.backtest(t=us, x=x)
        self.assertIn("W0909", str(w.warning))
        self.assertEqual(out.closed[191], 1.0)           # 23:52 starts in day 2, ends in day 3, closes day 2
        self.assertEqual(out.closed[190], 0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            daily.backtest(*[], **dict(zip(("t", "x"), bars(96, 15 * MIN))))  # aligned bars: no warning

    def test_straddling_bars_warn_w0909_in_a_panel(self):
        rows = []
        for name, offset in (("A", 0.0), ("B", 7 * MIN)):  # B's 15-minute bars are stamped at :07
            us, x = bars(96 * 2, 15 * MIN, start=T0 + offset, seed=len(rows))
            rows += [(pd.Timestamp(int(u), unit="us"), name, v) for u, v in zip(us, x)]
        df = pd.DataFrame(rows, columns=["t", "instrument", "x"]).set_index(["t", "instrument"]).sort_index()
        with self.assertWarns(WeirWarning) as w:
            daily.backtest(df)
        self.assertIn("W0909", str(w.warning))
        aligned = df.xs("A", level=1, drop_level=False)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            daily.backtest(aligned)

    def test_snapshots_work_since_phase_3(self):
        # phases 1 and 2 refused them (no IR text, so no fingerprint); design 0018's phase 3 saves them
        us, x = bars(96, 15 * MIN)
        for engine in ENGINES:
            live = daily.live(engine=engine)
            live.warmup(t=us[:50], x=x[:50])
            again = weir.load_state(daily, live.state_bytes(), engine=engine)
            self.assertEqual(again.warmup(t=us[50:], x=x[50:]).to_numpy().tobytes(),
                             live.warmup(t=us[50:], x=x[50:]).to_numpy().tobytes())
        self.assertTrue(daily.program_text().startswith("weir-ir 12\n"))

    def test_spacing_message_names_the_update(self):
        live = daily.live()
        live.update(t=T0, x=1.0)
        live.update(t=T0 + 15 * MIN, x=1.0)
        with self.assertRaisesRegex(ValueError, "this update comes 60000000 us after the previous one"):
            live.update(t=T0 + 16 * MIN, x=1.0)

    def test_live_closes_the_day_on_the_2345_update(self):
        us, x = bars(96 * 2, 15 * MIN)
        live = daily.live()
        outs = [live.update(t=pd.Timestamp(int(u), unit="us", tz="UTC"), x=v) for u, v in zip(us, x)]
        self.assertTrue(math.isnan(outs[94]["close"]))
        self.assertEqual(outs[95]["close"], x[95])
        self.assertEqual(outs[95]["closed"], 1.0)


# --- composition: indicators on the daily clock -----------------------------------------
def stateful_oracle(us, x, bar, fn, period=D, origin=0.0):
    """``fn`` (pandas) applied to the daily close series, joined back like a completed value."""
    start, end, vals = oracle_series(us, x, period, origin, bar, "last")
    series = pd.Series(vals, index=_index(start))
    return join(us, bar, end, fn(series).to_numpy(dtype=np.float64))[0]


class Composition(unittest.TestCase):
    us, x = dataset("1D", H, dict(n=24 * 90, start=T0 + 5 * H, drop=0.1, nan=0.02, seed=11, drop_last=0.5,
                                  drop_buckets=0.05))

    def run_both(self, fn, pandas_fn, rtol=None):
        got = Signal(fn).backtest(t=self.us, x=self.x)
        want = stateful_oracle(self.us, self.x, H, pandas_fn)
        self.assertTrue(close_enough(got, want, rtol) if rtol else same(got, want))

    def test_rolling_mean_of_the_daily_close_is_a_daily_sma(self):
        def sma(t: Time, x: Ratio):
            return rolling_mean(timeframe("1D", bar="1h").last(x), 5)
        self.run_both(sma, lambda s: s.rolling(5).mean(), rtol=1e-12)

    def test_lag_steps_on_days(self):
        def prev(t: Time, x: Ratio):
            return lag(timeframe("1D", bar="1h").last(x), 2)
        self.run_both(prev, lambda s: s.shift(2))

    def test_ema_cummax_rolling_max_std(self):
        def f1(t: Time, x: Ratio):
            return ema(timeframe("1D", bar="1h").last(x), 4)
        self.run_both(f1, lambda s: s.ewm(span=4, adjust=False, ignore_na=True).mean().where(s.notna()), rtol=1e-12)

        def f2(t: Time, x: Ratio):
            return rolling_max(timeframe("1D", bar="1h").last(x), 3)
        self.run_both(f2, lambda s: s.rolling(3).max())

        def f3(t: Time, x: Ratio):
            return rolling_std(timeframe("1D", bar="1h").last(x), 6)
        self.run_both(f3, lambda s: s.rolling(6).std(), rtol=1e-9)

    def test_a_scan_on_the_daily_clock(self):
        def streak(t: Time, x: Ratio):
            d = timeframe("1D", bar="1h").last(x)
            up = d > lag(d, 1)
            return scan(0.0, lambda n: where(up, n + 1.0, 0.0))

        def pandas_streak(s):
            up = s > s.shift(1)
            out, n = [], 0.0
            for v, u, prev in zip(s, up, s.shift(1)):
                if np.isnan(v) or np.isnan(prev):
                    out.append(np.nan)              # a NaN capture: NaN, state kept
                    continue
                n = n + 1.0 if u else 0.0
                out.append(n)
            return pd.Series(out, index=s.index)
        self.run_both(streak, pandas_streak)

    def test_a_time_window_on_the_daily_clock_spans_days_by_label(self):
        def f(t: Time, x: Ratio):
            return rolling_mean(timeframe("1D", bar="1h").last(x), "3d")
        self.run_both(f, lambda s: s.rolling("3D").mean(), rtol=1e-12)

    def test_on_day_and_on_bar(self):
        @signal
        def f(t: Time, x: Ratio) -> {"daily": Ratio, "per_bar": Ratio, "count": Ratio}:
            day = timeframe("1D", bar="1h")
            return {"daily": rolling_mean(x, 3, on=day),            # x read at each day's closing row
                    "per_bar": rolling_mean(day.last(x) - x, 3, on="bar"),
                    "count": bars_since(day.closed)}

        out = f.backtest(t=self.us, x=self.x)
        flags = daily_flags(self.us, self.x)
        steps = pd.Series(self.x[flags]).rolling(3).mean().to_numpy()   # x read at each closing row
        last = np.maximum.accumulate(np.where(flags, np.arange(len(flags)), -1))
        res = np.full(len(flags), np.nan)
        res[flags] = steps
        want = np.where(last >= 0, res[np.maximum(last, 0)], np.nan)  # held between closing rows
        self.assertTrue(close_enough(out.daily, want))
        self.assertTrue(same(out["count"], pd.Series(np.where(flags, 0.0, 1.0)).groupby(np.cumsum(flags)).cumsum()
                             .where(np.cumsum(flags) > 0).to_numpy()))
        held = oracle_completed(self.us, self.x, D, 0.0, H, "last")
        self.assertTrue(close_enough(out.per_bar, pd.Series(held - self.x).rolling(3).mean().to_numpy()))

    def test_explain_prints_clocks(self):
        @signal
        def f(t: Time, x: Ratio) -> Ratio:
            day = timeframe("1D", bar="1h")
            return rolling_mean(day.last(x), 20) - day.so_far.max(x)

        text = f.explain()
        self.assertIn("rmean[1D](", text)
        self.assertIn("so_far[1D].max(", text)
        self.assertIn("tf[1D].last(", text)


def daily_flags(us, x):
    @signal
    def closed(t: Time, x: Ratio) -> Bool:
        return timeframe("1D", bar="1h").closed
    return closed.backtest(t=us, x=x) == 1.0


# --- diagnostics ---------------------------------------------------------------------------
class Diagnostics(unittest.TestCase):
    def test_w0211_mixed_clocks(self):
        def mixed(t: Time, close: Price):
            return rolling_mean(timeframe("1D", bar="15min").last(close) - close, 20)
        self.assertEqual(codes(mixed), ["W0211"])

        def fixed(t: Time, close: Price):
            day = timeframe("1D", bar="15min")
            gap = day.last(close) - close
            return rolling_mean(gap, 20, on=day) + rolling_mean(gap, 5, on="bar")
        self.assertEqual(codes(fixed), [])

        def zs(t: Time, close: Price):  # one call, one error
            return zscore(timeframe("1D", bar="15min").last(close) - close, 20)
        self.assertEqual(codes(zs), ["W0211"])

        def nested(t: Time, close: Price):
            return timeframe("1W", bar="15min").last(timeframe("1D", bar="15min").last(close))
        self.assertEqual(codes(nested), ["W0211"])

        def bad_on(t: Time, close: Price):
            return rolling_mean(close, 20, on="day")
        self.assertEqual(codes(bad_on), ["W0211"])

        def so_far_on(t: Time, close: Price):
            return rolling_mean(close, 20, on=timeframe("1D", bar="15min").so_far)
        self.assertEqual(codes(so_far_on), ["W0211"])

        def scan_mixed(t: Time, close: Price):
            d = timeframe("1D", bar="15min").last(close)
            return scan(0.0, lambda p: where(d > close, p + 1.0, p))
        self.assertEqual(codes(scan_mixed), ["W0211"])

        def scan_on(t: Time, close: Price):
            day = timeframe("1D", bar="15min")
            d = day.last(close)
            return scan(0.0, lambda p: where(d > close, p + 1.0, p), on=day)
        self.assertEqual(codes(scan_on), [])

        def tf_in_step(t: Time, close: Price):
            day = timeframe("1D", bar="15min")
            return scan(0.0, lambda p: day.last(p + 1.0))
        self.assertEqual(codes(tf_in_step), ["W0211"])

    def test_w0211_on_inside_a_scan_step(self):
        # it used to compile with `on=` silently dropped (review of LUC-72): the op stepped with the scan
        def in_step(t: Time, close: Price):
            day = timeframe("1D", bar="15min")
            return scan(0.0, lambda p: lag(p, 1, on=day) + close / close)
        self.assertEqual(codes(in_step), ["W0211"])

        def bar_in_step(t: Time, close: Price):
            return scan(0.0, lambda p: rolling_mean(p, 2, on="bar") + close / close)
        self.assertEqual(codes(bar_in_step), ["W0211"])

        def on_the_scan(t: Time, close: Price):  # the way to write it: the scan steps on the daily clock
            day = timeframe("1D", bar="15min")
            return scan(0.0, lambda p: lag(p, 1) + day.last(close) / day.last(close), on=day)
        self.assertEqual(codes(on_the_scan), [])
        self.assertIsNotNone(Signal(on_the_scan).ir.nodes[-1].gate)

    def test_w0212_invalid_timeframes(self):
        # phase 2 builds calendars, time zones and months; these stay invalid
        for spec, kw in [("3D", dict(bar="1h")), ("1h", dict(bar="45min")), ("1D", dict()),
                         ("1D", dict(bar="1h", calendar="NO-SUCH-EXCHANGE")), ("1D", dict(bar="1h", tz="Mars/Olympus")),
                         ("1M", dict(bar="1h")), ("1h", dict(bar="1h")), ("7h", dict(bar="1h")),
                         ("2W", dict(bar="1h")), ("1D", dict(bar="1h", hours="extended")), (5, dict(bar="1h"))]:
            def make(spec, kw):
                def f(t: Time, close: Price):
                    return timeframe(spec, **kw).last(close)
                return f
            with self.subTest(spec=spec, kw=kw):
                self.assertEqual(codes(make(spec, kw)), ["W0212"])

    def test_w0213_so_far_where_a_completed_bar_is_meant(self):
        def f(t: Time, close: Price):
            day = timeframe("1D", bar="15min")
            return rolling_mean(day.so_far.last(close), 20, on=day)
        self.assertEqual(codes(f), ["W0213"])

        def g(t: Time, close: Price):  # a 20-bar mean of the developing close: legitimate
            return rolling_mean(timeframe("1D", bar="15min").so_far.last(close), 20)
        self.assertEqual(codes(g), [])

    def test_lookahead_and_time_input(self):
        def f(t: Time, close: Price):
            return lag(timeframe("1D", bar="15min").last(close), -1)
        self.assertEqual(codes(f), ["W0101"])

        def g(close: Price):
            return timeframe("1D", bar="15min").last(close)
        self.assertEqual(codes(g), ["W0207"])

    def test_explanations_exist(self):
        for code in ("W0211", "W0212", "W0213", "W0503", "W0909"):
            self.assertNotIn("no explanation", weir.explain_error(code))

    def test_rust_and_save_work_since_phase_3(self):
        # phases 1 and 2 refused them (W0503, a RuntimeError for engine="rust"); phase 3 saves IR 12
        self.assertTrue(daily.saved_ir().startswith("weir-ir 12\n"))
        self.assertTrue(daily.ir.to_text().startswith("weir-ir 12\n"))
        us, x = bars(96, 15 * MIN)
        outs = [daily.backtest(t=us, x=x, engine=e).to_numpy() for e in ENGINES]
        self.assertTrue(all(same(o, outs[0]) for o in outs))
        if HAS_RUST:
            self.assertIs(compiler._engine("auto", daily.ir), weir.engine_rust)  # routed to Rust

    def test_programs_without_timeframes_are_unchanged(self):
        @signal
        def plain(t: Time, close: Price) -> Ratio:
            return rolling_mean(close, 5) / close
        self.assertTrue(all(n.gate is None for n in plain.ir.nodes))
        self.assertFalse(plain.ir.timeframes)
        self.assertTrue(plain.ir.to_text().startswith("weir-ir 4\n"))


# --- strategies (D9) -------------------------------------------------------------------------
class Strategies(unittest.TestCase):
    def test_a_daily_filter_decided_at_2345_fills_at_the_0000_open(self):
        @strategy
        def filtered(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            day = timeframe("1D", bar="15min")
            d = day.last(close)
            up = d > lag(d, 1)
            return Orders(entry=where(day.closed & up, 1.0, 0.0), exit=day.closed & ~up)

        us, c = bars(96 * 30, 15 * MIN, seed=3)
        df = pd.DataFrame({"open": c, "high": c + 0.5, "low": c - 0.5, "close": c}, index=_index(us))
        res = filtered.backtest(df)
        self.assertGreater(len(res.trades), 3)
        times = pd.DatetimeIndex(res.trades.entry_time)
        self.assertTrue(((times.hour == 0) & (times.minute == 0)).all())
        live = filtered.live()
        steps = [live.update(t=i, open=o, high=h, low=lo, close=cl) for i, o, h, lo, cl in
                 zip(df.index, df.open, df.high, df.low, df.close)]
        self.assertEqual(len(steps), len(df))

    def test_w0106_exit_on_close_reading_the_daily_close(self):
        def f(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            day = timeframe("1D", bar="15min")
            return Orders(entry=1.0, exit_on_close=day.last(close) > open)
        with self.assertRaises(WeirError) as e:
            weir.Strategy(f)
        self.assertIn("W0106", e.exception.codes)


# --- the guarantees on random programs -------------------------------------------------------
SPECS = [("1h", 15 * MIN), ("4h", H), ("1D", H), ("1D", 4 * H), ("1W", 4 * H)]


def random_program(seed: int, draw=None) -> Signal:
    """A random program on a random timeframe. ``draw(rng)``, if given, returns
    ``(spec, bar, timeframe kwargs, time window)`` (the calendars' tests draw
    calendars with it); by default a "24/7" UTC timeframe from ``SPECS``."""
    rng = random.Random(seed)
    if draw is None:
        spec, bar = rng.choice(SPECS)
        tf_kw, window = {}, {"1h": "3h", "4h": "12h", "1D": "3d", "1W": "21d"}[spec]
    else:
        spec, bar, tf_kw, window = draw(rng)

    def prog(t: Time, a: Ratio, b: Ratio):
        tf = timeframe(spec, bar=bar_name(bar), **tf_kw)
        leaves = [a, b]

        def completed():
            return getattr(tf, rng.choice(HOW))(rng.choice(leaves))

        def developing():
            return getattr(tf.so_far, rng.choice(HOW))(rng.choice(leaves))

        def daily(depth=0):
            c = rng.randrange(9 if depth < 2 else 1)
            if c == 0:
                return completed()
            x = daily(depth + 1)
            return [None, lambda: rolling_mean(x, rng.randint(1, 4)), lambda: lag(x, rng.randint(1, 3)),
                    lambda: ema(x, rng.randint(1, 5)), lambda: cummax(x), lambda: rolling_mean(x, window),
                    lambda: x - completed(), lambda: bars_since(x > lag(x, 1)),
                    lambda: scan(0.0, lambda p: where(x > p, x, p - 1.0))][c]()

        def per_bar():
            c = rng.randrange(6)
            if c == 0:
                return rolling_mean(rng.choice(leaves), rng.randint(2, 6), on=tf)
            if c == 1:
                return daily() - developing()
            if c == 2:
                return rolling_mean(daily() + rng.choice(leaves), rng.randint(2, 5), on="bar")
            if c == 3:
                return where(tf.closed, developing(), daily())
            if c == 4:
                return lag(rng.choice(leaves), 1, on=tf) + tf.date
            return developing()

        return {"d": daily(), "b": per_bar(), "c": per_bar()}

    return Signal(prog, f"tf_random_{seed}")


def random_data(seed: int, spec, bar):
    rng = np.random.default_rng(seed)
    period, origin = SPEC_US[spec]
    n = int(min(1600, 30 * period / bar + rng.integers(0, 40)))
    start = T0 + bar * int(rng.integers(0, period / bar)) if rng.random() < 0.6 else T0
    t, a = bars(n, bar, start=start, drop=rng.choice([0.0, 0.05, 0.2]), nan=0.05, seed=seed, period=period,
                origin=origin, drop_last=0.4, drop_buckets=0.05)
    b = np.round(rng.normal(0, 1, len(t)), 0)
    b[rng.random(len(t)) < 0.05] = np.nan
    return t, a, b


def run(sig, t, a, b) -> np.ndarray:
    return sig.backtest(t=t, a=a, b=b).to_numpy().T


def run_live(sig, t, a, b) -> np.ndarray:
    live = sig.live()
    rows = [live.update(t=t[i], a=a[i], b=b[i]) for i in range(len(t))]
    return np.array([[r[k] for r in rows] for k in sig.output_names])


def random_cases():
    for seed in range(N_RANDOM):
        sig = random_program(seed)
        tf = next(n for n in sig.ir.nodes if n.op == "tf")
        spec = next(k for k, v in SPEC_US.items() if v == (tf.params[2], tf.params[3]))
        yield seed, sig, random_data(seed, spec, tf.params[4])


def check_batch_equals_live(sig, t, a, b) -> None:
    full = run(sig, t, a, b)
    assert same(full, run_live(sig, t, a, b)), "backtest != live (row by row)"
    warm = sig.live().warmup(t=t, a=a, b=b).to_numpy().T
    assert same(full, warm), "backtest != live warm-up"


def check_prefixes(sig, t, a, b, k_count=4, seed=0) -> None:
    full = run(sig, t, a, b)
    rng = random.Random(seed)
    for k in rng.sample(range(1, len(t)), k_count):
        assert same(run(sig, t[:k], a[:k], b[:k]), full[:, :k]), f"prefix of {k} rows differs"


def check_causality(sig, t, a, b, seed=0) -> None:
    full = run(sig, t, a, b)
    rng = np.random.default_rng(seed)
    bar = next(n.params[4] for n in sig.ir.nodes if n.op == "tf")
    for trial in range(3):
        k = int(rng.integers(1, len(t) - 1))
        t2, a2, b2 = t.copy(), a.copy(), b.copy()
        if trial == 0:      # change every later value
            a2[k + 1:] = rng.normal(100, 5, len(t) - k - 1)
            b2[k + 1:] = np.nan
        elif trial == 1:    # drop later rows
            keep = np.r_[np.ones(k + 1, bool), rng.random(len(t) - k - 1) < 0.5]
            t2, a2, b2 = t2[keep], a2[keep], b2[keep]
        else:               # move later timestamps
            t2[k + 1:] += bar * int(rng.integers(1, 30))
        out = run(sig, t2, a2, b2)
        assert same(out[:, :k + 1], full[:, :k + 1]), f"an output at or before row {k} changed (trial {trial})"


class Guarantees(unittest.TestCase):
    def test_backtest_equals_live(self):
        for seed, sig, data in random_cases():
            with self.subTest(seed=seed):
                check_batch_equals_live(sig, *data)

    def test_prefixes_equal_the_full_backtest(self):
        for seed, sig, data in random_cases():
            with self.subTest(seed=seed):
                check_prefixes(sig, *data, seed=seed)

    def test_no_lookahead(self):
        for seed, sig, data in random_cases():
            with self.subTest(seed=seed):
                check_causality(sig, *data, seed=seed)

    def test_generator_covers_gates_and_so_far(self):
        ops = set()
        for _, sig, _ in random_cases():
            for n in sig.ir.nodes:
                ops.add(("gated" if n.gate is not None else "free", n.op))
                if n.op == "tf":
                    ops.add(("mode", n.params[1]))
        for want in [("gated", "rmean"), ("gated", "lag"), ("gated", "scan"), ("gated", "trmean"),
                     ("free", "rmean"), ("mode", 0.0), ("mode", 1.0)]:
            self.assertIn(want, ops)

    def test_panel_live_equals_backtest_of_its_log(self):
        sig = random_program(3)
        tf = next(n for n in sig.ir.nodes if n.op == "tf")
        spec = next(k for k, v in SPEC_US.items() if v == (tf.params[2], tf.params[3]))
        lanes = {name: random_data(seed, spec, tf.params[4]) for seed, name in ((21, "A"), (22, "B"))}
        rows: dict = {}
        for name, (t, a, b) in lanes.items():
            for i in range(len(t)):
                rows.setdefault(t[i], {})[name] = {"a": a[i], "b": b[i]}
        live = sig.live(universe=["A", "B"])
        got = {"A": [], "B": []}
        for ts in sorted(rows):
            out = live.update(pd.Timestamp(int(ts), unit="us"), rows[ts])
            for name in rows[ts]:
                got[name].append([out[name][k] for k in sig.output_names])
        replay = sig.backtest(live.log)
        for name, (t, a, b) in lanes.items():
            self.assertTrue(same(np.array(got[name]), replay.xs(name, level=1).to_numpy()))
            self.assertTrue(same(np.array(got[name]).T, run(sig, t, a, b)))  # each lane on its own rows (D8)


# --- planted bugs (§6), each caught by the test meant to catch it ----------------------------
def tf_kernel_completed_as_so_far():
    real = engine_py.Tf.__init__

    def init(self, params):
        real(self, params)
        if self.kind <= engine_py.TF_COUNT:
            self.so_far = True
    return mock.patch.object(engine_py.Tf, "__init__", init)


class PlantedBugs(unittest.TestCase):
    """Planted in the Python reference engine, so they run there (Rust's own planted bugs are in
    `engine/src/tests.rs`)."""
    us, x = dataset(*DATASETS[1][:2], DATASETS[1][2])

    def setUp(self):
        python_only(self)

    def assert_caught(self, check, *args):
        with self.assertRaises(AssertionError):
            check(*args)

    def test_the_developing_bar_used_as_the_completed_one(self):
        check_completed("1D", 15 * MIN, self.us, self.x)
        with tf_kernel_completed_as_so_far():
            self.assert_caught(check_completed, "1D", 15 * MIN, self.us, self.x)

    def test_an_off_by_one_close(self):
        with mock.patch.object(engine_py.Tf, "_reaches", lambda self, t, end: t + self.bar > end):
            self.assert_caught(check_completed, "1D", 15 * MIN, self.us, self.x)

    def test_no_gap_rule(self):
        real = engine_py.Tf.step

        def step(self, x, t):  # step 2 skipped: a bucket whose last bar is missing never closes on time
            if self.open and t >= self.end:
                self.end = math.inf
            return real(self, x, t)
        with mock.patch.object(engine_py.Tf, "step", step):
            self.assert_caught(check_completed, "1D", 15 * MIN, self.us, self.x)

    def test_the_first_partial_bucket_counted(self):
        real = engine_py.Tf.step

        def step(self, x, t):
            first = not self.started
            out = real(self, x, t)
            if first:
                self.counting = True
            return out
        with mock.patch.object(engine_py.Tf, "step", step):
            self.assert_caught(check_completed, "1D", 15 * MIN, self.us, self.x)

    def test_a_repainting_schedule(self):
        # the row schedule (live) emits the developing bar where the column schedule emits the completed one
        sig = data = None
        for seed, s, d in random_cases():
            if any(n.op == "tf" and n.params[1] == 0.0 and n.params[0] <= engine_py.TF_COUNT for n in s.ir.nodes):
                sig, data = s, d
                break
        check_batch_equals_live(sig, *data)
        real = engine_py.PyStream.__init__

        def init(self, ir, *args, **kwargs):
            with tf_kernel_completed_as_so_far():
                real(self, ir, *args, **kwargs)
        with mock.patch.object(engine_py.PyStream, "__init__", init):
            self.assert_caught(check_batch_equals_live, sig, *data)

    def test_a_batch_path_that_resamples_and_forward_fills(self):
        # the 00:00 bug in the column schedule only: each row reads its own bucket's full aggregate
        real = engine_py.PyProgram._column

        def column(i, node, cols, columns, T, overflow, rows):
            real(i, node, cols, columns, T, overflow, rows)
            if node.op == "tf" and node.params[1] == 0.0 and node.params[0] <= engine_py.TF_COUNT:
                x, t = np.array(cols[node.args[0]]), np.array(cols[node.args[1]])
                how = HOW[int(node.params[0])]
                lab = t - np.mod(t - node.params[3], node.params[2])
                s = pd.Series(x).groupby(lab)
                agg = s.sum(min_count=1) if how == "sum" else getattr(s, how)()
                cols[i] = list(pd.Series(lab).map(agg).to_numpy(dtype=float))
        prog = data = None
        for seed, s, d in random_cases():
            if any(n.op == "tf" and n.params[1] == 0.0 and n.params[0] <= engine_py.TF_COUNT for n in s.ir.nodes):
                prog, data = s, d
                break
        with mock.patch.object(engine_py.PyProgram, "_column", staticmethod(column)):
            self.assert_caught(check_prefixes, prog, *data)
            self.assert_caught(check_batch_equals_live, prog, *data)

    def test_a_gated_node_stepping_on_every_row(self):
        case = Composition("test_rolling_mean_of_the_daily_close_is_a_daily_sma")
        case.test_rolling_mean_of_the_daily_close_is_a_daily_sma()
        with mock.patch.object(engine_py, "gate_open", lambda g: True):
            self.assert_caught(case.test_rolling_mean_of_the_daily_close_is_a_daily_sma)

    def test_so_far_passed_to_a_daily_op_is_w0213(self):
        def f(t: Time, x: Ratio):
            day = timeframe("1D", bar="15min")
            return rolling_mean(day.so_far.last(x), 20, on=day)
        self.assertEqual(codes(f), ["W0213"])


if __name__ == "__main__":
    unittest.main()
