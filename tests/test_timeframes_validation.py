"""The TradingView study's daily trend filter (design 0018, §7; phase 5), on synthetic data in each market.

The filter is long while the last completed day's close is above its 20-day SMA. In each market (BTC on
"24/7", SPY-style hourly bars on "XNYS", NQ-style hourly bars on "CMES"):

* the filter from `timeframe` equals the study's pandas oracle bit for bit, on both engines. The oracle
  groups bars into UTC days or into the sessions of `exchange_calendars`' own schedule (not Weir's
  `calendars.py`), drops a partial first day, takes the SMA over the days and joins each bar to the latest
  day whose end is at or before the bar's end (`merge_asof` on t + bar);
* the filter passes the prefix test: the backtest of the first k bars is the first k outputs of the whole;
* the naive pandas join (`resample("1D").last()`, reindexed with ffill) differs from it and fails the
  prefix test, because each day's close shows from the day's first bar.

The synthetic bars follow the calendars: every session of the schedule from its open, one bar an hour
(NYSE's last bar of the day is 15:30, half days included; CME's sessions open at 17:00 Chicago time the
evening before their trading date), with bars removed at random and a start partway through a day.
"""

import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, os.path.join(HERE, "..", "case-studies", "tradingview-strategies"))

import strategies as st  # noqa: E402
from weir import WeirWarning  # noqa: E402
from weir import engine_rust  # noqa: E402

try:
    import exchange_calendars as xc
except ImportError:  # the optional extra: weir-signals[calendars]
    xc = None
needs_xc = unittest.skipIf(xc is None, "exchange_calendars isn't installed (pip install weir-signals[calendars])")

ENGINES = ("python", "rust") if engine_rust.available() else ("python",)
MIN = pd.Timedelta(minutes=1)


def frame(index, seed):
    """OHLC on ``index`` (UTC): a random walk whose drift changes sign every few weeks, so the filter flips."""
    rng = np.random.default_rng(seed)
    n = len(index)
    drift = np.repeat(rng.choice([-1.0, 1.0], n // 200 + 1), 200)[:n] * 0.002
    close = 100 * np.exp(np.cumsum(drift + 0.004 * rng.standard_normal(n)))
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * 1.001,
                         "low": np.minimum(open_, close) * 0.999, "close": close}, index=index)


def thin(index, seed, drop=0.03, skip=5):
    """Drop ``drop`` of the bars at random, and the first ``skip`` (a start partway through a day)."""
    keep = np.random.default_rng(seed + 1).random(len(index)) >= drop
    return index[skip:][keep[skip:]]


def session_bars(code, start, end, step):
    """Bars every ``step`` from each session's open of ``exchange_calendars``' schedule, up to its close."""
    sch = xc.get_calendar(code, start=start, end=end).schedule
    stamps = [o + k * step for o, c in zip(sch["open"], sch["close"]) for k in range(int(-(-(c - o) // step)))]
    return pd.DatetimeIndex(stamps).tz_convert("UTC")


class DailyFilterInEachMarket(unittest.TestCase):
    def check_market(self, market, df, sessions):
        bar_us = pd.Timedelta(st.FILTER_MARKETS[market]["bar"]).value / 1_000
        oracle = st.daily_filter_oracle(df, bar_us, sessions)
        sig = st.daily_up_signal(market)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", WeirWarning)     # W0909: NYSE's 15:30 bar runs past 16:00
            for engine in ENGINES:
                got = sig.backtest(df, engine=engine)
                self.assertTrue(np.array_equal(got, oracle, equal_nan=True), (market, engine))
            known = ~np.isnan(oracle)
            self.assertGreater(known.mean(), 0.5)
            self.assertTrue(0.1 < np.nanmean(oracle) < 0.9, "the filter should flip in the synthetic data")
            rng = np.random.default_rng(0)
            for k in sorted(rng.choice(np.arange(200, len(df)), size=6, replace=False)):
                self.assertTrue(np.array_equal(sig.backtest(df.iloc[:k]), got[:k], equal_nan=True), (market, k))

        naive = st.naive_daily_up(df)
        self.assertGreater(int((naive[known] != oracle[known]).sum()), 0, f"{market}: the naive join should differ")
        # A prefix that ends partway through a day gives that day another close; the naive join shows it on
        # the day's earlier bars, so the filter changes wherever that moves it across the SMA.
        failed = [k for k in range(24, len(df), 5) if not np.array_equal(st.naive_daily_up(df.iloc[:k]), naive[:k])]
        self.assertTrue(failed, f"{market}: the naive join should fail the prefix test")

    def test_btc_on_24_7(self):
        idx = pd.date_range("2024-01-01", "2024-07-01", freq="15min", inclusive="left", tz="UTC")
        self.check_market("BTC", frame(thin(idx, 1), 1), None)

    @needs_xc
    def test_spy_on_xnys(self):
        # 2023 to 2024: holidays, 13:00 half days (bars 09:30 to 12:30), both DST changes
        idx = session_bars("XNYS", "2023-01-03", "2024-12-31", 60 * MIN)
        df = frame(thin(idx, 2), 2)
        self.check_market("SPY", df, st.exchange_sessions("XNYS", df))

    @needs_xc
    def test_nq_on_cmes(self):
        # CME Globex: 17:00 to 16:00 Chicago time, the evening session belonging to the next trading date
        idx = session_bars("CMES", "2023-01-03", "2024-12-31", 60 * MIN)
        df = frame(thin(idx, 3), 3)
        local = df.index.tz_convert("America/Chicago")
        self.assertTrue(((local.dayofweek == 6) & (local.hour == 17)).any(), "Sunday 17:00 bars")
        self.check_market("NQ", df, st.exchange_sessions("CMES", df))

    @needs_xc
    def test_sunday_evening_belongs_to_monday_on_cmes(self):
        # Sunday 17:00 to Monday 16:00 Chicago time is Monday's session: Friday's close shows through
        # Sunday evening and Monday's day; Monday's close shows from the bar ending at 16:00 on Monday.
        idx = session_bars("CMES", "2024-01-02", "2024-03-29", 60 * MIN)
        df = frame(idx, 4)
        from weir import Price, Time, signal, timeframe

        @signal
        def d_close(t: Time, close: Price) -> Price:
            return timeframe("1D", calendar="CMES", bar="1h").last(close)

        got = pd.Series(d_close.backtest(df), index=df.index.tz_convert("America/Chicago"))
        fri = df["close"].iloc[np.flatnonzero(df.index == pd.Timestamp("2024-02-02 21:00", tz="UTC"))[0]]
        mon = df["close"].iloc[np.flatnonzero(df.index == pd.Timestamp("2024-02-05 21:00", tz="UTC"))[0]]
        self.assertEqual(got["2024-02-04 17:00":"2024-02-05 14:00"].unique().tolist(), [fri])   # Sunday evening
        self.assertEqual(got[pd.Timestamp("2024-02-05 15:00", tz="America/Chicago")], mon)       # closes Monday


if __name__ == "__main__":
    unittest.main()
