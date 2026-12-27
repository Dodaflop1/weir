"""The account stop after a trading day's last bar (design 0037): the next bar starts a new day with a new daily limit,
so ``rule_level`` and the live stop order are the new day's. Both used to show the ended day's level, and a real stop
could sell a position the backtest keeps. Every number is written out, on both engines."""

import io
import math
import os
import sys
import unittest

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import contracts, engine_py, load_state  # noqa: E402
from weir.account_rules import AccountRules, DailyLoss, MaxDrawdown  # noqa: E402

from test_account_rules import CME, bar, chicago, hand, live_rows, nan, quiet, utc  # noqa: E402

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
NQ = contracts(1, point_value=20.0)
ACCOUNT = engine_py.ACCOUNT_EXIT


def cme(**kw):
    return AccountRules(calendar=CME, **kw)


def account_stop(step):
    found = [i["price"] for i in step.intents if i["reason"] == "account"]
    return found[0] if found else None


class NextDay(unittest.TestCase):
    """One long contract from 20,000 at 20 dollars a point, ``DailyLoss(1_000)``, capital 50,000: 50 points a day."""

    def levels(self, rows, rules, times, **kw):
        """``rule_level`` per bar, the same on both engines, as a backtest and as the live stop order."""
        s, df, _ = hand(rows, rules, times=times, size=NQ, **kw)
        for engine in ENGINES:
            res = quiet(s.backtest, df, engine=engine)
            live = s.live(engine=engine)
            steps = quiet(lambda: [live.update(**r) for r in live_rows(s, df)])
            got = [None if math.isnan(x) else x for x in res.bars["rule_level"]]
            self.assertEqual(got, [account_stop(st) for st in steps], engine)
            self.assertEqual(got, [None if math.isnan(st.evaluation["level"]) else st.evaluation["level"]
                                   for st in steps], engine)
        return got, res

    def test_overnight(self):
        """At 15:00 in Chicago, the day's last bar, the close is 19,955: the new day's stop is 19,905, not 19,950.
        The next bar, at 17:00, trades down to 19,940 and the position is kept; one that reaches 19,905 sells."""
        times = chicago("2024-01-03", 13, 3).append(chicago("2024-01-03", 17, 2))
        rows = [bar(20000, sig=1), bar(20000), bar(20000, 20000, 19955, 19955), bar(19955, 19960, 19940, 19950),
                bar(19950, 19950, 19900, 19910)]
        got, res = self.levels(rows, cme(daily_loss=DailyLoss(1000)), times)
        self.assertEqual(got, [None, 19950.0, 19905.0, 19905.0, None])
        self.assertEqual(list(res.bars["position"]), [0.0, 1.0, 1.0, 1.0, 0.0])
        self.assertEqual((res.bars["exit_price"].iat[4], res.bars["exit_reason"].iat[4]), (19905.0, ACCOUNT))

    def test_weekend_and_holiday(self):
        """Friday's last bar and the one before Christmas list the next session's stop."""
        for last, after in (("2024-01-05", "2024-01-07"), ("2024-12-24", "2024-12-25")):
            times = chicago(last, 13, 3).append(chicago(after, 17))
            rows = [bar(20000, sig=1), bar(20000), bar(20000, 20000, 19955, 19955), bar(19955)]
            got, _ = self.levels(rows, cme(daily_loss=DailyLoss(1000)), times)
            self.assertEqual(got, [None, 19950.0, 19905.0, 19905.0], last)

    def test_drawdown(self):
        """The nearer limit still counts: a static drawdown of 1,500 stands at 19,925, above the new day's 19,905.
        An end-of-day trail has moved with the day's close, also when the day's last row has no prices."""
        times = chicago("2024-01-03", 13, 3).append(chicago("2024-01-03", 17))
        rows = [bar(20000, sig=1), bar(20000), bar(20000, 20000, 19955, 19955), bar(19955)]
        both = cme(daily_loss=DailyLoss(1000), max_drawdown=MaxDrawdown(1500, trail="none"))
        self.assertEqual(self.levels(rows, both, times)[0], [None, 19950.0, 19925.0, 19925.0])
        trail = cme(max_drawdown=MaxDrawdown(2000))
        rows = [bar(20000, sig=1), bar(20000, 20040, 20000, 20040), [nan] * 4 + [0, 0, nan], bar(20040)]
        self.assertEqual(self.levels(rows, trail, times)[0], [None, 19900.0, 19940.0, 19940.0])

    def test_no_prices_at_the_end_of_the_day(self):
        """The new day starts from the last close with prices, here 19,970."""
        times = chicago("2024-01-03", 13, 3).append(chicago("2024-01-03", 17))
        rows = [bar(20000, sig=1), bar(20000, 20000, 19970, 19970), [nan] * 4 + [0, 0, nan], bar(19970)]
        self.assertEqual(self.levels(rows, cme(daily_loss=DailyLoss(1000)), times)[0], [None, 19950.0, 19920.0, 19920.0])

    def test_a_realized_limit_has_no_level(self):
        times = chicago("2024-01-03", 13, 3).append(chicago("2024-01-03", 17))
        rows = [bar(20000, sig=1), bar(20000), bar(20000, 20000, 19955, 19955), bar(19955)]
        self.assertEqual(self.levels(rows, cme(daily_loss=DailyLoss(1000, basis="realized")), times)[0], [None] * 4)

    def test_a_day_whose_last_bar_is_missing(self):
        """Nothing says at 14:00 that the 15:00 bar won't come, so the stop is still today's; the first bar of the
        next day moves it."""
        times = chicago("2024-01-03", 13, 2).append(chicago("2024-01-03", 17, 2))
        rows = [bar(20000, sig=1), bar(20000, 20000, 19955, 19955), bar(19955), bar(19955)]
        self.assertEqual(self.levels(rows, cme(daily_loss=DailyLoss(1000)), times)[0], [None, 19950.0, 19905.0, 19905.0])

    def test_short_on_a_tick_grid(self):
        """A short's stop is above, rounded down to a quarter: 20,045 + 1,003 / 20 = 20,095.15."""
        rows = [bar(20000, sig=-1), bar(20000, 20045, 20000, 20045), bar(20045)]
        got, _ = self.levels(rows, utc(daily_loss=DailyLoss(1003)), None, t0="2024-01-02 22:00", tick=0.25)
        self.assertEqual(got, [None, 20095.0, 20095.0])

    def test_after_warmup_and_restore(self):
        """The next bar sells at the listed stop after a warmup that ends on the day's last bar, and after its state
        is saved and restored there."""
        times = chicago("2024-01-03", 13, 3).append(chicago("2024-01-03", 17))
        rows = [bar(20000, sig=1), bar(20000), bar(20000, 20000, 19955, 19955), bar(19955, 19955, 19900, 19910)]
        s, df, _ = hand(rows, cme(daily_loss=DailyLoss(1000)), times=times, size=NQ)
        for engine in ENGINES:
            live = s.live(engine=engine)
            part = quiet(live.warmup, df.iloc[:3])
            self.assertEqual(part.bars["rule_level"].iat[2], 19905.0)
            saved = io.BytesIO()
            live.save_state(saved)
            saved.seek(0)
            for obj in (load_state(s, saved, engine=engine), live):
                st = quiet(obj.update, **live_rows(s, df)[3])
                self.assertEqual((st.values["exit_price"], st.values["exit_reason"]), (19905.0, ACCOUNT), engine)


if __name__ == "__main__":
    unittest.main()
