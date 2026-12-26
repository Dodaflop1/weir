"""Time zones that crossed the date line and skipped a day (Samoa had no 30 December 2011): the day is no bucket of a
``"1D"`` timeframe nor a day of the account rules, on both engines, in a backtest and live. The day's numbers here come
from each bar's local date alone."""

import os
import sys
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import Calendar, Orders, Price, Time, load_state, signal, strategy, timeframe  # noqa: E402
from weir.account_rules import AccountRules, DailyLoss  # noqa: E402
from test_futures import quiet  # noqa: E402

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
SKIPPED = {"Pacific/Apia": "2011-12-30", "Pacific/Fakaofo": "2011-12-30", "Pacific/Kwajalein": "1993-08-21",
           "Kwajalein": "1993-08-21", "Pacific/Kiritimati": "1994-12-31", "Pacific/Enderbury": "1994-12-31",
           "Pacific/Kanton": "1994-12-31"}


def daily(zone):
    @signal
    def s(t: Time, close: Price) -> {"last": Price, "high": Price, "week": Price}:
        day, week = timeframe("1D", tz=zone, bar="1h"), timeframe("1W", tz=zone, bar="1h")
        return {"last": day.last(close), "high": day.so_far.max(close), "week": week.so_far.max(close)}
    return s


def bars(start, days=9):
    t = pd.date_range(start, periods=24 * days, freq="1h", tz="UTC")
    return t, 100.0 + np.random.default_rng(4).integers(0, 400, len(t)) * 0.25


class SkippedDays(unittest.TestCase):
    def test_the_days_around_the_skipped_one(self):
        for zone, skipped in SKIPPED.items():
            t, close = bars(pd.Timestamp(skipped) - pd.Timedelta(days=4))
            date = pd.Series(t.tz_convert(zone).date)
            self.assertNotIn(pd.Timestamp(skipped).date(), set(date))
            self.assertIn(pd.Timestamp(skipped).date() + pd.Timedelta(days=1).to_pytimedelta(), set(date))
            c = pd.Series(close)
            last = date.map(c.groupby(date).last().shift(1)).to_numpy().copy()   # of the day before, once it is complete
            closes = (date != date.shift(-1)).to_numpy().copy()                  # a day's own last bar completes it
            closes[-1] = t[-1].tz_convert(zone).hour == 23
            last[closes] = close[closes]
            high = c.groupby(date).cummax().to_numpy()
            s = daily(zone)
            for engine in ENGINES:
                with self.subTest(zone=zone, engine=engine):
                    out = s.backtest(t=t, close=close, engine=engine)
                    first = int(np.flatnonzero(closes)[1])   # the day the data joins partway through is left out
                    np.testing.assert_array_equal(out["last"].to_numpy()[first:], last[first:])
                    whole = (date != date[0]).to_numpy()
                    np.testing.assert_array_equal(out["high"].to_numpy(), np.where(whole, high, np.nan))
                    live, got = s.live(engine=engine), []
                    for i in range(len(t)):
                        if i % 5 == 4:
                            live = load_state(s, live.state_bytes(), engine=ENGINES[i % len(ENGINES)])
                        got.append(list(live.update(t=t[i], close=close[i]).values()))
                    np.testing.assert_array_equal(np.array(got, dtype=float), out.to_numpy(dtype=float))

    def test_dates_far_from_it(self):
        """The Rust engine carries every day from 1970 to 2099, whatever the data's."""
        t, close = bars("2024-03-01", days=3)
        for zone in SKIPPED:
            outs = [daily(zone).backtest(t=t, close=close, engine=e) for e in ENGINES]
            for other in outs[1:]:
                pd.testing.assert_frame_equal(other, outs[0])

    def test_the_account_rules_days(self):
        for zone, skipped in SKIPPED.items():
            t, close = bars(pd.Timestamp(skipped) - pd.Timedelta(days=4))
            df = pd.DataFrame({"open": close, "high": close + 1, "low": close - 1, "close": close}, index=t)

            @strategy(bar="1h", capital=100_000, account_rules=AccountRules(calendar=Calendar(zone), daily_loss=DailyLoss(30.0)))
            def s(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
                return Orders(entry=1.0)
            days = pd.factorize(t.tz_convert(zone).date)[0] + 1.0
            with self.subTest(zone=zone):
                res = [quiet(s.backtest, df.rename_axis("t").reset_index(), engine=e) for e in ENGINES]
                for r in res:
                    np.testing.assert_array_equal(r.bars["eval_day"], days)
                    pd.testing.assert_frame_equal(r.bars, res[0].bars)


if __name__ == "__main__":
    unittest.main()
