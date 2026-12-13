"""Design 0023, phase 4: `res.events`, and funding charged from an event input.

`res.events[name]` (a strategy's or portfolio's result; `signal.event_rows(...)`
for a signal) says, per event, the row on which it became visible. It is
checked three ways on random tables (ties, events exactly on bar ends and
starts, bursts, events before the first row and after the last; single
instruments, panels with per-instrument and global inputs, session bars):

- against a brute-force loop over the rows (the first whose end reaches
  `known_at + delay`; for `at_open_on`, the first that starts at or after it);
- against the engine: on every row, `new_count` (and `at_open.new_count`)
  equals the number of events `res.events` puts on that row;
- strategies, portfolios and `event_rows` give the same frame.

Funding (design 0022 D10, 0023 §8.1): a strategy charging
`Orders(funding=fillna(funding.new_sum(funding.rate * funding.mark), 0.0))`
equals, bit for bit, the same strategy charged with the column
`weir.margin.funding_per_bar` builds, on one instrument and on sleeves.
"""

import os
import sys
import datetime as _dt
import unittest
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import (Calendar, Orders, Price, Ratio, Time, Weights, fillna, percent_of_equity, portfolio,  # noqa: E402
                  signal, strategy, where)
from weir.events import Events  # noqa: E402

from test_events import D, H, MIN, T0, random_events, random_panel, random_rows  # noqa: E402

N_RANDOM = int(os.environ.get("WEIR_EVENTS_N", "60"))
NY = "America/New_York"
WEEKDAYS = Calendar(NY, {d: ("09:30", "16:00") for d in range(5)}, name="weekdays")


def quiet(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kw)


def us(index) -> np.ndarray:
    """Times as float µs, NaT as NaN."""
    idx = pd.DatetimeIndex(index)
    return np.where(idx.isna(), np.nan, idx.as_unit("us").asi8.astype(np.float64))


def counts_signal(bar, delay_us=0, scope="instrument"):
    @signal
    def counts(t: Time, x: Ratio, ev: Events(a=Ratio, bar=bar, delay=f"{int(delay_us)}us", scope=scope)) -> {
            "new": Ratio, "new_open": Ratio}:
        return {"new": ev.new_count, "new_open": ev.at_open.new_count}
    return counts


def brute(t, bar, e):
    """(visible row, at_open row) for each effective time ``e``: -1 for none."""
    vis = [next((i for i, ti in enumerate(t) if ti + bar >= x), -1) for x in e]
    opn = [next((i for i, ti in enumerate(t) if ti >= x), -1) for x in e]
    return np.array(vis, dtype=np.int64), np.array(opn, dtype=np.int64)


def per_row(index_times, rows_times):
    """How many of ``rows_times`` (NaT for none) fall on each of ``index_times`` (both read as UTC)."""
    idx = us(pd.DatetimeIndex(index_times).tz_localize(None) if pd.DatetimeIndex(index_times).tz else index_times)
    r = pd.DatetimeIndex(rows_times)
    r = us(r[~pd.isna(r)].tz_localize(None))
    return np.array([np.sum(r == v) for v in idx], dtype=float)


class ResEvents(unittest.TestCase):
    def test_single_instruments_against_a_loop_and_the_engine(self):
        for seed in range(N_RANDOM):
            rng = np.random.default_rng(seed)
            bar = float(rng.choice([15 * MIN, H, D]))
            delay = float(rng.choice([0.0, 0.0, 90_000_000.0]))
            t, x = random_rows(rng, bar, int(rng.integers(5, 60)))
            ev = random_events(rng, t, bar)[["known_at", "a"]]
            bars = pd.DataFrame({"x": x}, index=pd.to_datetime(t.astype(np.int64), unit="us", utc=True).rename("t"))
            name = {15 * MIN: "15min", H: "1h", D: "1D"}[bar]
            sig = counts_signal(name, delay)
            vis = sig.event_rows(bars, ev=ev)["ev"]
            with self.subTest(seed=seed):
                self.assertEqual(sorted(vis["row"]), list(range(len(ev))))
                e = ev["known_at"].to_numpy()[vis["row"].to_numpy()].astype(np.float64) + delay
                self.assertTrue(np.array_equal(us(vis["effective_at"]), e))
                want_v, want_o = brute(t, bar, e)
                self.assertTrue(np.array_equal(vis["bar"].to_numpy(), want_v))
                on = np.where(want_v >= 0, t[np.maximum(want_v, 0)], np.nan)
                self.assertTrue(np.array_equal(us(vis["visible_on"]), on, equal_nan=True))
                self.assertTrue(np.array_equal(us(vis["row_end"]), on + bar, equal_nan=True))
                op = np.where(want_o >= 0, t[np.maximum(want_o, 0)], np.nan)
                self.assertTrue(np.array_equal(us(vis["at_open_on"]), op, equal_nan=True))
                out = sig.backtest(bars, ev=ev)
                self.assertTrue(np.array_equal(out["new"].to_numpy(), per_row(bars.index, vis["visible_on"])))
                self.assertTrue(np.array_equal(out["new_open"].to_numpy(), per_row(bars.index, vis["at_open_on"])))

    def test_panels_against_the_engine(self):
        for seed in range(N_RANDOM // 2):
            for scope in ("instrument", "global"):
                rng = np.random.default_rng(1000 + seed)
                df, names = random_panel(1000 + seed)
                t = np.unique(df.index.get_level_values(0).as_unit("us").asi8.astype(np.float64))
                ev = random_events(rng, t, H)[["known_at", "a"]]
                if scope == "instrument":
                    ev = ev.assign(instrument=rng.choice(names + ["ZZ"], len(ev)))
                sig = counts_signal("1h", scope=scope)
                vis = quiet(sig.event_rows, df, ev=ev)["ev"]
                out = quiet(sig.backtest, df, ev=ev)
                with self.subTest(seed=seed, scope=scope):
                    if scope == "global":
                        # one row per event and instrument with rows: each sees it on its own rows (D7)
                        present = [n for n in names if (df.index.get_level_values(1) == n).any()]
                        self.assertEqual(len(vis), len(ev) * len(present))
                        self.assertEqual(sorted(vis["row"]), sorted(list(range(len(ev))) * len(present)))
                    else:
                        self.assertEqual(sorted(vis["row"]), sorted(np.flatnonzero(ev["instrument"] != "ZZ")))
                    for inst in names:
                        if not (df.index.get_level_values(1) == inst).any():
                            continue
                        mine = vis[vis["instrument"] == inst]
                        got = out.xs(inst, level=1)
                        self.assertTrue(np.array_equal(got["new"].to_numpy(), per_row(got.index, mine["visible_on"])))
                        self.assertTrue(np.array_equal(got["new_open"].to_numpy(),
                                                       per_row(got.index, mine["at_open_on"])))

    def test_strategies_and_portfolios_give_the_same_frame(self):
        rng = np.random.default_rng(5)
        t, _ = random_rows(rng, H, 80)
        ev = random_events(rng, t, H, n=40)[["known_at", "a"]]
        close = 100.0 + np.cumsum(rng.standard_normal(len(t)))
        bars = pd.DataFrame({"open": close, "high": close + 1, "low": close - 1, "close": close},
                            index=pd.to_datetime(t.astype(np.int64), unit="us", utc=True).rename("t"))

        @strategy(size=percent_of_equity(50))
        def s(t: Time, open: Price, high: Price, low: Price, close: Price, ev: Events(a=Ratio, bar="1h")) -> Orders:
            return Orders(entry=where(ev.a > 0.0, 1.0, 0.0), exit=ev.a < 0.0)

        @portfolio
        def p(t: Time, open: Price, close: Price, ev: Events(a=Ratio, bar="1h")) -> Weights:
            return Weights(where(ev.a > 0.0, 0.5, 0.0))

        want = s.event_rows(bars, ev=ev)["ev"]
        pd.testing.assert_frame_equal(quiet(s.backtest, bars, ev=ev).events["ev"], want)
        pd.testing.assert_frame_equal(quiet(p.backtest, bars[["open", "close"]], ev=ev).events["ev"], want)
        long = pd.concat({"A": bars, "B": bars.iloc[10:]}, names=["inst"]).swaplevel().sort_index()
        both = pd.concat([ev.assign(instrument="A"), ev.assign(instrument="B")], ignore_index=True)
        s2 = strategy(size=percent_of_equity(50), sleeves=2)(s.fn)
        panel = quiet(s2.backtest, long, ev=both).events["ev"]
        pd.testing.assert_frame_equal(panel, quiet(s2.event_rows, long, ev=both)["ev"])
        self.assertEqual(set(panel["instrument"]), {"A", "B"})

        @strategy()
        def plain(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=where(close > 0.0, 1.0, 0.0))
        self.assertEqual(quiet(plain.backtest, bars).events, {})
        self.assertEqual(plain.event_rows(bars), {})

    def test_a_global_input_on_instruments_whose_bars_start_at_different_times(self):
        """A on the hour, B on the half hour, `bar="1h"`: a backtest allows it, and `res.events` must not break it.
        Each instrument sees a global event on its own rows."""
        t0 = pd.Timestamp("2024-01-01", tz="UTC")
        a = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0},
                         index=pd.date_range(t0, periods=24, freq="1h", name="t"))
        b = a.copy()
        b.index = a.index + pd.Timedelta(minutes=30)
        long = pd.concat({"A": a, "B": b}, names=["inst"]).swaplevel().sort_index()
        ev = pd.DataFrame({"known_at": [t0 + pd.Timedelta(hours=2, minutes=10)], "a": [1.0]})

        @strategy(size=percent_of_equity(40), sleeves=2)
        def s(t: Time, open: Price, high: Price, low: Price, close: Price,
              ev: Events(a=Ratio, bar="1h", scope="global")) -> Orders:
            return Orders(entry=where(ev.a > 0.0, 1.0, 0.0), exit=ev.a < 0.0)

        @portfolio
        def p(t: Time, open: Price, close: Price, ev: Events(a=Ratio, bar="1h", scope="global")) -> Weights:
            return Weights(where(ev.a > 0.0, 0.4, 0.0))

        sig = counts_signal("1h", scope="global")
        # A's 01:00 bar ends at 02:00, before 02:10, so A sees it on its 02:00 bar; B's 01:30 bar ends at 02:30
        want = pd.DataFrame({"instrument": ["A", "B"],
                             "visible_on": [t0 + pd.Timedelta(hours=2), t0 + pd.Timedelta(hours=1, minutes=30)]})
        for res in (quiet(s.backtest, long, ev=ev), quiet(p.backtest, long[["open", "close"]], ev=ev)):
            got = res.events["ev"]
            self.assertEqual(list(got["instrument"]), ["A", "B"])
            self.assertEqual(list(got["visible_on"]), list(want["visible_on"]))
        out = quiet(sig.backtest, long.assign(x=1.0), ev=ev)
        for inst, at in zip(want["instrument"], want["visible_on"]):
            new = out.xs(inst, level=1)["new"]
            self.assertEqual(list(new[new > 0].index), [at])

    def test_a_vix_close_acts_two_sessions_later(self):
        """0041's lag: day D's close, read with dates="end" (or stamped 16:15), is visible on the next session's
        row, which ends at 16:00; a trade on it fills at the open of the session after."""
        days = pd.bdate_range("2024-01-01", "2024-01-31")
        bars = pd.DataFrame({"close": np.arange(len(days), dtype=float) + 10.0}, index=days)
        bars = weir.calendars.restamp_daily(bars, WEEKDAYS)
        vix = pd.DataFrame({"known_at": days.date, "vix": 14.0})
        stamped = pd.DataFrame({"known_at": (days + pd.Timedelta(hours=16, minutes=15)).tz_localize(NY),
                                "vix": 14.0})

        @signal
        def by_date(t: Time, close: Price, vol: Events(vix=Price, bar="session", calendar=WEEKDAYS, dates="end",
                                                       tz=NY)) -> Price:
            return vol.vix

        @signal
        def by_time(t: Time, close: Price, vol: Events(vix=Price, bar="session", calendar=WEEKDAYS)) -> Price:
            return vol.vix

        a, b = by_date.event_rows(bars, vol=vix)["vol"], by_time.event_rows(bars, vol=stamped)["vol"]
        pd.testing.assert_series_equal(a["visible_on"], b["visible_on"])
        local = a["visible_on"].dt.tz_convert(NY)
        self.assertEqual((local.iloc[2].date(), local.iloc[4].date()),        # Wed 3rd -> Thu 4th, Fri 5th -> Mon 8th
                         (pd.Timestamp("2024-01-04").date(), pd.Timestamp("2024-01-08").date()))
        self.assertTrue((a["row_end"].dt.tz_convert(NY).dt.strftime("%H:%M").dropna() == "16:00").all())
        self.assertTrue(pd.isna(a["visible_on"].iloc[-1]))                   # the last close: after the last row


class Midnights(unittest.TestCase):
    """LUC-134 (the owner's decision): a `known_at` whose times are all at midnight is refused, unless the
    declaration says they really are midnights, `real_midnights=True`."""

    def setUp(self):
        self.bars = pd.DataFrame({"x": np.zeros(72)},
                                 index=pd.date_range("2024-01-01", periods=72, freq="1h", tz="UTC", name="t"))
        self.ev = pd.DataFrame({"known_at": pd.to_datetime(["2024-01-02", "2024-01-03"]), "a": [1.0, 2.0]})

    def sig(self, **kw):
        @signal
        def s(t: Time, x: Ratio, ev: Events(a=Ratio, bar="1h", **kw)) -> Ratio:
            return ev.a
        return s

    def test_refused_with_a_message_naming_both_ways_out(self):
        with self.assertRaises(ValueError) as cm:
            self.sig().backtest(self.bars, ev=self.ev)
        msg = str(cm.exception)
        self.assertIn("`known_at` of `ev`: every one of its 2 times is at midnight", msg)
        self.assertIn('`Events(..., dates="end", tz="America/New_York")`', msg)
        self.assertIn("`Events(..., real_midnights=True)`", msg)
        with self.assertRaises(ValueError):                                 # warmup validates the same way
            self.sig().live().warmup(self.bars.iloc[:5], ev=self.ev)
        aware = self.ev.assign(known_at=self.ev["known_at"].dt.tz_localize("America/New_York"))
        with self.assertRaisesRegex(ValueError, "at midnight"):             # local midnights, any zone
            self.sig().backtest(self.bars, ev=aware)

    def test_real_midnights_keeps_the_old_behaviour_without_a_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            got = self.sig(real_midnights=True).backtest(self.bars, ev=self.ev)
        self.assertEqual([c for c in caught if "W0918" in str(c.message)], [])
        # the plain rule on the same times 1 µs earlier (no longer all midnights): visible on the same bars
        want = self.sig().backtest(self.bars, ev=self.ev.assign(known_at=self.ev["known_at"] - pd.Timedelta(1, "us")))
        self.assertEqual(int(got.notna().sum()), 72 - 23)                    # visible on the 23:00 bar of Jan 1
        self.assertEqual(got.iloc[23], 1.0)
        self.assertEqual(got.iloc[47], 2.0)
        self.assertTrue(np.array_equal(got.to_numpy(), want.to_numpy(), equal_nan=True))
        self.sig(real_midnights=np.True_).backtest(self.bars, ev=self.ev)   # a numpy bool is a bool

    def test_what_is_not_refused(self):
        s = self.sig()
        one = self.ev.iloc[:1]                                              # one midnight is as likely a real time
        self.assertEqual(int(s.backtest(self.bars, ev=one).notna().sum()), 72 - 23)
        mixed = pd.DataFrame({"known_at": pd.to_datetime(["2024-01-02 00:00", "2024-01-03 08:00"]), "a": [1.0, 2.0]})
        s.backtest(self.bars, ev=mixed)
        dates = self.sig(dates="end", tz="UTC")                             # dates declared: read as the day's end
        self.assertEqual(int(dates.backtest(self.bars, ev=self.ev).notna().sum()), 72 - 47)
        live = s.live()                                                     # an event log is never refused
        live.warmup(self.bars.iloc[:30], ev=self.ev.iloc[:1])
        live.event("ev", known_at=pd.Timestamp("2024-01-03", tz="UTC"), a=2.0)
        for t in self.bars.index[30:50]:
            live.update(t=t, x=0.0)
        self.assertEqual(len(live.event_log["ev"]), 2)
        s.backtest(live.log, ev=live.event_log["ev"])

    def test_each_time_is_checked_at_its_own_local_midnight(self):
        """Aware times in any form: the check reads each time's wall clock in its own zone (the source column's
        zone for Polars and Arrow, each value's for object columns), both ways."""
        ny = [pd.Timestamp("2024-01-02", tz="America/New_York"), pd.Timestamp("2024-01-03", tz="America/New_York")]
        tokyo_9am = [pd.Timestamp("2024-01-02", tz="UTC"), pd.Timestamp("2024-01-03", tz="UTC")]   # 09:00 in Tokyo
        refused = {"pandas NY": pd.DataFrame({"known_at": ny, "a": [1.0, 2.0]}),
                   "object NY": pd.DataFrame({"known_at": pd.Series(ny, dtype=object), "a": [1.0, 2.0]}),
                   "list NY": {"known_at": ny, "a": [1.0, 2.0]},
                   "NY and London": {"known_at": [ny[0], pd.Timestamp("2024-01-03", tz="Europe/London")],
                                     "a": [1.0, 2.0]}}
        accepted = {"object 09:00": pd.DataFrame({"known_at": np.array([pd.Timestamp("2024-01-02 09:00"),
                                                                       pd.Timestamp("2024-01-03 09:00")], dtype=object),
                                                  "a": [1.0, 2.0]}),
                    "datetimes 12:00": {"known_at": [_dt.datetime(2024, 1, 2, 12), _dt.datetime(2024, 1, 3, 12)],
                                        "a": [1.0, 2.0]},
                    "list 18:00": {"known_at": [pd.Timestamp("2024-01-02 18:00"), pd.Timestamp("2024-01-03 18:00")],
                                   "a": [1.0, 2.0]},
                    "aware NY 12:00": {"known_at": [pd.Timestamp("2024-01-02 12:00", tz="America/New_York"),
                                                    pd.Timestamp("2024-01-03 12:00", tz="America/New_York")],
                                       "a": [1.0, 2.0]},
                    "naive midnight and aware NY 09:00": {
                        "known_at": [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03 09:00", tz="America/New_York")],
                        "a": [1.0, 2.0]},
                    "pandas Tokyo": pd.DataFrame({"known_at": pd.DatetimeIndex(tokyo_9am).tz_convert("Asia/Tokyo"),
                                                  "a": [1.0, 2.0]}),
                    "object, one not midnight": {"known_at": [ny[0], pd.Timestamp("2024-01-03 08:00",
                                                                                   tz="Europe/London")],
                                                 "a": [1.0, 2.0]}}
        try:
            import polars as pl
            import pyarrow as pa
        except ImportError:
            pl = pa = None
        if pl is not None:
            naive = pl.DataFrame({"known_at": [pd.Timestamp("2024-01-02").to_pydatetime(),
                                               pd.Timestamp("2024-01-03").to_pydatetime()], "a": [1.0, 2.0]})
            refused["Polars NY"] = naive.with_columns(pl.col("known_at").dt.replace_time_zone("America/New_York"))
            utc = naive.with_columns(pl.col("known_at").dt.replace_time_zone("UTC"))
            refused["Polars UTC"] = utc
            accepted["Polars Tokyo"] = utc.with_columns(pl.col("known_at").dt.convert_time_zone("Asia/Tokyo"))
            refused["Arrow NY"] = pa.table({"known_at": pa.array(ny, pa.timestamp("us", "America/New_York")),
                                            "a": [1.0, 2.0]})
            accepted["Arrow Tokyo"] = pa.table({"known_at": pa.array(tokyo_9am, pa.timestamp("us", "Asia/Tokyo")),
                                                "a": [1.0, 2.0]})
        for label, table in refused.items():
            with self.subTest(label):
                with self.assertRaisesRegex(ValueError, "every one of its 2 times is at midnight"):
                    self.sig().backtest(self.bars, ev=table)
                self.sig(real_midnights=True).backtest(self.bars, ev=table)
        for label, table in accepted.items():
            with self.subTest(label):
                self.sig().backtest(self.bars, ev=table)
        if pl is None:
            self.skipTest("Polars and pyarrow aren't installed: their cases weren't run")

    def test_the_refusal_does_not_depend_on_the_engine(self):
        """The check is table validation in Python, before any engine runs: refused on `engine="rust"` too, and
        the opt-out gives the same values on both engines. (A saved IR 17 file run from Rust or C takes `known_at`
        as microseconds, which are never checked, as integer microseconds aren't from Python.)"""
        for engine in ("python", "rust"):
            with self.subTest(engine=engine):
                with self.assertRaisesRegex(ValueError, "every one of its 2 times is at midnight"):
                    self.sig().backtest(self.bars, ev=self.ev, engine=engine)
        a = self.sig(real_midnights=True).backtest(self.bars, ev=self.ev, engine="python")
        b = self.sig(real_midnights=True).backtest(self.bars, ev=self.ev, engine="rust")
        self.assertTrue(np.array_equal(a.to_numpy(), b.to_numpy(), equal_nan=True))
        self.assertTrue(self.sig(real_midnights=True).saved_ir().startswith("weir-ir 17\n"))
        self.assertEqual(self.sig(real_midnights=True).saved_ir(), self.sig().saved_ir())  # not in the IR

    def test_the_declaration_is_checked(self):
        from weir import WeirError
        for bad in ({"real_midnights": "yes"}, {"real_midnights": True, "dates": "end", "tz": "UTC"}):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(WeirError, "W0222"):
                    self.sig(**bad)


class FundingFromEvents(unittest.TestCase):
    """0023 §9 phase 4: the financing input of 0022, charged from `new_sum`."""

    def case(self, seed, sleeves=None):
        rng = np.random.default_rng(seed)
        n = 300
        t = T0 + H * np.arange(n)
        t = t[rng.random(n) > 0.05]
        close = 100.0 * np.exp(np.cumsum(0.01 * rng.standard_normal(len(t))))
        bars = pd.DataFrame({"open": np.r_[100.0, close[:-1]], "close": close},
                            index=pd.to_datetime(t.astype(np.int64), unit="us", utc=True).rename("t"))
        bars["high"], bars["low"] = bars[["open", "close"]].max(axis=1) * 1.01, bars[["open", "close"]].min(axis=1) * 0.99
        k = int(rng.integers(20, 60))
        known = T0 + rng.integers(-3, n + 3, k) * H + np.where(rng.random(k) < 0.3, rng.integers(0, 30_000, k), 0)
        ev = pd.DataFrame({"known_at": pd.to_datetime(known.astype(np.int64), unit="us", utc=True),
                           "rate": rng.integers(-40, 60, k) / 1e4, "mark": 100.0 + rng.integers(-500, 500, k) / 16.0})
        ev.loc[rng.random(k) < 0.1, "rate"] = np.nan
        return bars, ev

    def strategies(self, sleeves=None):
        @strategy(size=percent_of_equity(80), bar="1h", sleeves=sleeves)
        def by_events(t: Time, open: Price, high: Price, low: Price, close: Price,
                      funding: Events(rate=Ratio, mark=Price, bar="1h")) -> Orders:
            return Orders(entry=where(close > open, 1.0, -1.0), exit=close < 0.0,
                          funding=fillna(funding.new_sum(funding.rate * funding.mark), 0.0))

        @strategy(size=percent_of_equity(80), bar="1h", sleeves=sleeves)
        def by_column(t: Time, open: Price, high: Price, low: Price, close: Price, funding: Price) -> Orders:
            return Orders(entry=where(close > open, 1.0, -1.0), exit=close < 0.0, funding=funding)
        return by_events, by_column

    def test_one_instrument(self):
        by_events, by_column = self.strategies()
        for seed in range(10):
            bars, ev = self.case(seed)
            got = quiet(by_events.backtest, bars, funding=ev)
            want = quiet(by_column.backtest, bars.assign(funding=weir.margin.funding_per_bar(ev, bars, bar="1h")))
            with self.subTest(seed=seed):
                self.assertGreater(np.abs(got.bars["funding"].to_numpy()).sum(), 0.0)
                pd.testing.assert_frame_equal(got.bars, want.bars, check_exact=True)

    def test_sleeves(self):
        by_events, by_column = self.strategies(sleeves=2)
        a, ea = self.case(1)
        b, eb = self.case(2)
        long = pd.concat({"A": a, "B": b}, names=["inst"]).swaplevel().sort_index()
        ev = pd.concat([ea.assign(instrument="A"), eb.assign(instrument="B")], ignore_index=True)
        got = quiet(by_events.backtest, long, funding=ev)
        col = weir.margin.funding_per_bar(ev, long, bar="1h", instrument="instrument")
        want = quiet(by_column.backtest, long.assign(funding=col))
        pd.testing.assert_frame_equal(got.bars, want.bars, check_exact=True)


if __name__ == "__main__":
    unittest.main()
