"""Design 0037, phase 1: account rules for prop-firm evaluations in the Python reference engine.

Since phase 2 (``tests/test_account_rules_rust.py``) ``engine="auto"`` runs these strategies in Rust, so the hand
cases, the corpus and the guarantees below run on the Rust engine where it is built; the planted bugs patch the
Python broker, so they run with the Rust engine turned off (``python_only``), and phase 2's tests run the hand cases
and the corpus on the Python engine too.

- Compatibility: programs without ``account_rules=`` keep their IR version,
  text, fingerprint, outputs, trades and snapshots on both engines
  (``account_rules_compat.py``, a fixture written on main before LUC-140).
- §8.1's hand cases, every number written out: the daily loss intrabar and
  through a gap, the trailing drawdown at end of day and intraday on one
  bar, an ambiguous bar, the lock, the CME day roll and holidays, the
  flat-by rule (a half day, a gap), the contract and trade limits, the pass,
  margin and a stop at the account level, the realized basis, ``start=``, a
  level above the open with costs, a day closed late, a breach on a
  reversal's closing leg and a financing breach flattened at the next
  session's open.
- An independent reference of §3 (``reference``), written from the design
  alone in exact decimals, with none of the broker's code: the day of each
  row from the calendar's sessions, the thresholds, the account level
  rounded on the grid, the bar's path walked segment by segment with the
  peak at each favourable end, the flat-by instants, the pass. Compared with
  the broker on a random corpus biased so that every rule fires (asserted).
- §3.6's invariants on every corpus run, written apart from the kernels.
- Batch == live (the stream, ``backtest(live.log)``), causality, snapshots
  split at random bars and mid-day (with a trailing peak, right after a
  breach), and the planted bugs of §8.3 that phase 1 can hold, each caught,
  then reverted.
"""

import functools
import json
import math
import os
import sys
import unittest
import warnings
from decimal import Decimal
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

from test_guarantees import same  # noqa: E402
import weir  # noqa: E402
from weir import (Bool, Calendar, Costs, Margin, Orders, Price, Ratio, WeirError, WeirWarning, contracts,  # noqa: E402
                  engine_py, load_state)
from weir.account_rules import AccountRules, DailyLoss, MaxDrawdown, before_close  # noqa: E402
from weir.orders import Strategy  # noqa: E402

nan = math.nan
E = engine_py
STOP, REVERSE, CLOSE, LIQ, ACCOUNT, FLAT = E.STOP, E.REVERSE, E.CLOSE, E.LIQUIDATION, E.ACCOUNT_EXIT, E.FLAT_TIME
ACTIVE, PAUSED, FAILED, PASSED = E.S_ACTIVE, E.S_PAUSED, E.S_FAILED, E.S_PASSED
N_SINGLE = int(os.environ.get("WEIR_ACCOUNT_RULES_SINGLE", "120"))
N_AMBIGUOUS = int(os.environ.get("WEIR_ACCOUNT_RULES_AMBIGUOUS", "40"))
AMBIGUOUS_SEEDS = 10_000
CHI = "America/Chicago"
CME = Calendar.session(CHI, "17:00", "16:00", holidays=["2024-12-25"], early_closes={"2024-07-03": "12:15"},
                       start="2024-01-01", end="2024-12-31", name="CME")
MNQ = contracts(10, point_value=2.0)
ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return fn(*args, **kwargs)


# --- hand cases (§8.1) --------------------------------------------------------------------------
COLUMNS = ["open", "high", "low", "close", "sig", "ex", "lvl"]


def bar(o, h=None, l=None, c=None, sig=0.0, ex=0.0, lvl=nan):
    """One hand row: a flat bar at ``o`` unless the high, low and close are given."""
    return [o, o if h is None else h, o if l is None else l, o if c is None else c, sig, ex, lvl]


def hand(rows, rules, *, t0="2024-01-02 20:00", times=None, tick=None, size=MNQ, costs=None, policy="ignore",
         margin=None, stop=False, capital=50_000.0, **kw):
    """A strategy over hand rows (``bar``) on hourly UTC bars from ``t0`` (or ``times``), and its result: ``sig``
    is the entry (+1, -1), ``ex`` a market exit, ``lvl`` a stop level when ``stop``."""
    P = Price if tick is None else Price(tick=tick)

    def fn(open: P, high: P, low: P, close: P, sig: Ratio, ex: Bool, lvl: Price) -> Orders:
        return Orders(entry=sig, exit=ex, stop=lvl if stop else None, when_in_position=policy)

    s = Strategy(fn, "hand", size=size, costs=costs or Costs(), capital=capital, margin=margin, bar="1h",
                 account_rules=rules, **kw)
    index = times if times is not None else pd.date_range(t0, periods=len(rows), freq="1h", tz="UTC")
    df = pd.DataFrame(rows, columns=COLUMNS, index=index, dtype=float)
    df["ex"] = df["ex"] != 0.0
    return s, df, quiet(s.backtest, df)


def utc(**kw):
    return AccountRules(calendar="24/7", **kw)


def chicago(day, hour, n=1):
    """``n`` hourly UTC stamps from ``day hour:00`` Chicago time."""
    return pd.date_range(pd.Timestamp(f"{day} {hour:02d}:00", tz=CHI), periods=n, freq="1h").tz_convert("UTC")


class Hand(unittest.TestCase):
    """§8.1, MNQ unless stated: ``pv = 2``, ten contracts (``u * pv = 20``), no costs, capital 50,000."""

    def col(self, res, name):
        return res.bars[name].to_numpy()

    def test_1_daily_loss_intrabar(self):
        """A long of 10 at 18,000 with day_start 50,000 and DailyLoss(1,000): ``A = 17,950``; a low of 17,940
        flattens there (P&L -1,000) and pauses the day; the next entry is refused; one decided at the close of the
        day's last bar (23:00 UTC) fills at the next day's first open."""
        rows = [bar(18000, sig=1), bar(18000, 18010, 17990, 18000), bar(18000, 18000, 17940, 17960, sig=1),
                bar(17960, sig=1), bar(17960, sig=1), bar(17960)]
        _, _, r = hand(rows, utc(daily_loss=DailyLoss(1000)))   # 20:00 .. 01:00 UTC: day 2 from 00:00
        b = r.bars
        self.assertEqual(b["rule_level"].iat[1], 17950.0)
        self.assertEqual((b["exit_price"].iat[2], b["exit_reason"].iat[2], b["trade_pnl"].iat[2]),
                         (17950.0, ACCOUNT, -1000.0))
        self.assertEqual(list(b["eval_state"])[:6], [ACTIVE, ACTIVE, PAUSED, PAUSED, ACTIVE, ACTIVE])
        self.assertEqual(list(b["eval_day"]), [1, 1, 1, 1, 2, 2])
        self.assertEqual((b["rule_refused"].iat[2], b["rule_refused"].iat[3]), (1.0, 0.0))
        self.assertEqual(b["eval_event"].iat[2], E.EV_DAILY)
        self.assertEqual(b["entry_price"].iat[4], 17960.0)  # decided at day 1's last close, filled at 00:00 (day 2)
        self.assertEqual(b["daily_floor"].iat[4], 49000.0 - 1000.0)
        self.assertEqual(r.evaluation.verdict, "open")
        # with -400 already realized that day: A = 18,000 + (49,000 - 49,600) / 20 = 17,970
        rows = [bar(18000, sig=1), bar(18000, ex=1), bar(17980, sig=1), bar(18000, 18010, 17990, 18000)]
        _, _, r = hand(rows, utc(daily_loss=DailyLoss(1000)))
        self.assertEqual(r.bars["trade_pnl"].iat[2], -400.0)
        self.assertEqual(r.bars["rule_level"].iat[3], 17970.0)

    def test_2_gap(self):
        """The same position, the next bar opening at 17,925: flattened at the open, P&L -1,500."""
        rows = [bar(18000, sig=1), bar(18000, 18010, 17990, 18000), bar(17925, 17930, 17900, 17920)]
        _, _, r = hand(rows, utc(daily_loss=DailyLoss(1000)))
        b = r.bars
        self.assertEqual((b["exit_price"].iat[2], b["exit_reason"].iat[2], b["trade_pnl"].iat[2]),
                         (17925.0, ACCOUNT, -1500.0))
        self.assertEqual(b["rule_fill"].iat[2], 17925.0)
        self.assertEqual(b["eval_low"].iat[2], 48500.0)

    def test_3_trailing_eod_and_intraday_on_one_bar(self):
        """A long of 10 at 18,000 on a bar 18,000 / 18,100 / 17,960 / 17,980 (the low first): no breach with an
        end-of-day trail (A = 17,900); intraday, the peak at the high (52,000) puts T at the lock, 50,000, and A at
        18,000, which the close reaches: flattened at 18,000, P&L 0, failed. Not ambiguous (the other order
        reaches it too). On 18,000 / 18,050 / 17,930 / 17,980 (the high first): A = 17,950 after the peak at
        51,000, reached on the way down: P&L -1,000; low first would not reach it: ambiguous, kind 1."""
        first = [bar(18000, sig=1)]
        _, _, r = hand(first + [bar(18000, 18100, 17960, 17980)], utc(max_drawdown=MaxDrawdown(2000)))
        self.assertTrue(math.isnan(r.bars["exit_price"].iat[1]))
        self.assertEqual(r.bars["rule_level"].iat[1], 17900.0)
        _, _, r = hand(first + [bar(18000, 18100, 17960, 17980)], utc(max_drawdown=MaxDrawdown(2000, trail="intraday")))
        b = r.bars
        self.assertEqual((b["exit_price"].iat[1], b["exit_reason"].iat[1], b["trade_pnl"].iat[1]),
                         (18000.0, ACCOUNT, 0.0))
        self.assertEqual((b["eval_state"].iat[1], b["eval_event"].iat[1], b["rule_ambiguous"].iat[1]),
                         (FAILED, E.EV_DRAWDOWN, 0.0))
        self.assertEqual(b["dd_threshold"].iat[1], 50000.0)
        self.assertEqual(r.evaluation.verdict, "failed")
        self.assertEqual(r.evaluation.rule, "intraday trailing drawdown")
        _, _, r = hand(first + [bar(18000, 18050, 17930, 17980)], utc(max_drawdown=MaxDrawdown(2000, trail="intraday")))
        b = r.bars
        self.assertEqual((b["exit_price"].iat[1], b["trade_pnl"].iat[1], b["rule_ambiguous"].iat[1]),
                         (17950.0, -1000.0, 1.0))

    def test_3b_worst_path_and_a_missed_breach(self):
        """Kind 2: a short of 10 at 18,000 on 18,000 / 18,060 / 17,950 / 17,990 with an intraday trail of 2,000:
        the low comes first (50 < 60), the peak there (51,000) puts A at 18,050, which the high reaches: a breach
        on the bar's path. Mirror the bar (18,000 / 18,050 / 17,940): the high first, A at 18,100 is not reached,
        then the low's peak (51,200) sets A = 18,040 for the close, 17,990: missed; low first reaches it. With
        path="worst" the broker takes that order and flattens."""
        rows = [bar(18000, sig=-1), bar(18000, 18050, 17940, 17990)]
        md = MaxDrawdown(2000, trail="intraday")
        _, _, r = hand(rows, utc(max_drawdown=md))
        self.assertTrue(math.isnan(r.bars["exit_price"].iat[1]))
        self.assertEqual(r.bars["rule_ambiguous"].iat[1], 2.0)
        _, _, r = hand(rows, utc(max_drawdown=md, path="worst"))
        self.assertEqual((r.bars["exit_price"].iat[1], r.bars["exit_reason"].iat[1]), (18040.0, ACCOUNT))
        self.assertEqual(r.bars["rule_ambiguous"].iat[1], 2.0)

    def test_4_the_lock(self):
        """End-of-day trail of 2,000 locked at the start: days closing at 51,500, 52,500 and 55,000 give T =
        49,500, 50,000, 50,000; with lock_at=None, 53,000 at the last."""
        def days(lock):
            rows = [bar(18000, sig=1), bar(18000), bar(18000), bar(18075, ex=1)]  # 21:00..23:00: +1,500 by 23:00
            rows += [bar(18075)] * 20 + [bar(18075, sig=1), bar(18075), bar(18125, ex=1)]  # day 2: +1,000
            rows += [bar(18125)] * 21 + [bar(18125, sig=1), bar(18125), bar(18250, ex=1)]  # day 3: +2,500
            rows += [bar(18250)] * 3
            _, _, r = hand(rows, utc(max_drawdown=MaxDrawdown(2000, lock_at=lock)), t0="2024-01-02 20:00")
            b = r.bars
            ends = b.groupby("eval_day")["equity"].last().tolist()
            return ends, b.groupby("eval_day")["dd_threshold"].first().tolist()
        ends, thresholds = days("start")
        self.assertEqual(ends[:3], [51500.0, 52500.0, 55000.0])
        self.assertEqual(thresholds, [48000.0, 49500.0, 50000.0, 50000.0])
        _, thresholds = days(None)
        self.assertEqual(thresholds, [48000.0, 49500.0, 50500.0, 53000.0])

    def test_5_cme_day_roll(self):
        """A Sunday 17:00 Chicago row is day 1 with Monday's date; the floor resets at 17:00, not at midnight;
        Christmas has no day and doesn't advance the day number."""
        times = chicago("2024-03-03", 17, 30)   # Sunday 17:00 to Monday 22:00 Chicago (no rows in the break)
        keep = [t for t in times if not (16 <= t.tz_convert(CHI).hour < 17)]
        rows = [bar(18000)] * len(keep)
        _, _, r = hand(rows, utc(daily_loss=DailyLoss(1000)).__class__(calendar=CME, daily_loss=DailyLoss(1000)),
                       times=pd.DatetimeIndex(keep))
        day = r.bars["eval_day"].to_numpy()
        local = pd.DatetimeIndex(keep).tz_convert(CHI)
        self.assertTrue((day[local < pd.Timestamp("2024-03-04 17:00", tz=CHI)] == 1).all())
        self.assertTrue((day[local >= pd.Timestamp("2024-03-04 17:00", tz=CHI)] == 2).all())
        self.assertEqual(str(r.evaluation.days.loc[1, "date"]), "2024-03-04")
        # Christmas 2024 (a Wednesday): the Tuesday session ends at 16:00 on the 24th, the next opens on the 25th
        # at 17:00 (trading date the 26th)
        times = pd.DatetimeIndex(list(chicago("2024-12-24", 13, 3)) + list(chicago("2024-12-25", 17, 3)))
        _, _, r = hand([bar(18000)] * 6, AccountRules(calendar=CME, daily_loss=DailyLoss(1000)), times=times)
        self.assertEqual(list(r.bars["eval_day"]), [1, 1, 1, 2, 2, 2])
        self.assertEqual([str(d) for d in r.evaluation.days["date"]], ["2024-12-24", "2024-12-26"])

    def test_6_flat_by(self):
        """1h bars, before_close("50min"): 15:10 Chicago. The 14:00 bar ends at 15:00 and the next would end at
        16:00, so the position is flattened at its close (flat_time); an entry decided at that close is refused
        there (the next bar would end after 15:10), and the live intents leave it out.
        On the 12:15 half day: flat by 11:25, so at the close of the 10:00 bar. A gap that skips the 14:00 bar:
        flattened at the next row's open (W0962)."""
        rules = AccountRules(calendar=CME, flat_by=before_close("50min"))
        times = chicago("2024-03-05", 12, 4)    # 12:00, 13:00, 14:00, 15:00 Chicago
        rows = [bar(18000, sig=1), bar(18000), bar(18000, 18010, 17990, 18005, sig=1), bar(18005)]
        _, _, r = hand(rows, rules, times=times)
        b = r.bars
        self.assertEqual((b["exit_reason"].iat[2], b["exit_price"].iat[2], b["position"].iat[2]), (FLAT, 18005.0, 0.0))
        self.assertEqual((b["rule_refused"].iat[2], b["rule_refused"].iat[3], b["position"].iat[3]), (1.0, 0.0, 0.0))
        self.assertEqual(r.trades["reason"].tolist(), ["flat_time"])
        # the half day: 2024-07-03 closes at 12:15
        times = chicago("2024-07-03", 9, 3)
        _, _, r = hand([bar(18000, sig=1), bar(18000), bar(18000)], rules, times=times)
        self.assertEqual((r.bars["exit_reason"].iat[1], r.bars["position"].iat[1]), (FLAT, 0.0))
        # a gap: 12:00, 13:00, then 15:00 (no 14:00 bar)
        times = pd.DatetimeIndex(list(chicago("2024-03-05", 12, 2)) + list(chicago("2024-03-05", 15)))
        s, df, r = hand([bar(18000, sig=1), bar(18000), bar(17990, 18000, 17980, 17995)], rules, times=times)
        b = r.bars
        self.assertEqual((b["exit_reason"].iat[2], b["exit_price"].iat[2], b["flat_gap"].iat[2]), (FLAT, 17990.0, 1.0))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            s.backtest(df)
        self.assertTrue(any("W0962" in str(x.message) for x in w))

    def test_7_contracts_and_trades(self):
        """max_contracts=5 and a request for 7: cut to 5 (W0960). max_trades_per_day=3: the 4th entry is refused
        at the close that decides it; a reversal at the limit becomes a market exit and doesn't reopen."""
        _, _, r = hand([bar(18000, sig=1), bar(18000)], utc(max_contracts=5), size=contracts(7, point_value=2.0))
        self.assertEqual((r.bars["entry_qty"].iat[1], r.bars["rule_cut"].iat[1]), (5.0, 1.0))
        rows = [bar(18000, sig=1), bar(18000, ex=1), bar(18000, sig=1), bar(18000, ex=1), bar(18000, sig=1),
                bar(18000, ex=1), bar(18000, sig=1), bar(18000)]
        _, _, r = hand(rows, utc(max_trades_per_day=3), t0="2024-01-02 00:00")
        self.assertEqual(int(r.bars["entry_price"].notna().sum()), 3)
        self.assertEqual((r.bars["rule_refused"].iat[6], r.bars["rule_refused"].iat[7]), (1.0, 0.0))
        rows = [bar(18000, sig=1), bar(18000, sig=-1), bar(18000, sig=1), bar(18000, sig=-1), bar(18000)]
        _, _, r = hand(rows, utc(max_trades_per_day=3), policy="reverse", t0="2024-01-02 00:00")
        b = r.bars
        self.assertEqual(int(b["entry_price"].notna().sum()), 3)  # each reversal's new leg is one trade
        self.assertEqual((b["rule_refused"].iat[3], b["exit_reason"].iat[4], b["position"].iat[4]), (1.0, E.EXIT, 0.0))

    def test_8_pass(self):
        """Target 3,000 with min_days=2: day 1 closes flat at 53,100, not passed (one trading day); day 2 closes
        flat at 53,050: passed on day 2. With a position open at day 2's close: not passed that day."""
        def run(open_at_close):
            rows = [bar(18000, sig=1), bar(18000), bar(18155, ex=1), bar(18155)]           # 20:00..23:00: +3,100
            rows += [bar(18155, sig=1), bar(18155), bar(18152.5, ex=0 if open_at_close else 1)]  # day 2: -50
            rows += [bar(18152.5)] * 21 + [bar(18152.5, sig=1), bar(18152.5)]
            return hand(rows, utc(target=3000, min_days=2))[2]
        r = run(False)
        b = r.bars
        self.assertEqual(b.groupby("eval_day")["equity"].last().tolist()[:2], [53100.0, 53050.0])
        self.assertEqual(r.evaluation.verdict, "passed")
        self.assertEqual((r.evaluation.day, r.evaluation.rule), (2, "profit target"))
        self.assertEqual(b["eval_state"].iat[-1], PASSED)
        self.assertTrue(math.isnan(b["entry_price"].iat[-1]))  # on_pass="stop": no entry after
        self.assertNotEqual(run(True).evaluation.day, 2)

    def test_9_with_margin(self):
        """L nearer than A: the liquidation fills first, and the check after it records a breach when the fee
        takes equity to T. A bracket stop exactly at A: reason stop, the breach recorded, failed."""
        # one MNQ at 18,000 on 4,000 of capital, initial 0.11, maintenance 0.1: L = (36,000 - 4,000) / (2 * 0.9)
        size = contracts(1, point_value=2.0)
        m = Margin(0.11, 0.1, liquidation_fee_pct=2.0)
        rules = utc(max_drawdown=MaxDrawdown(800, trail="none", lock_at=None))   # A = 18,000 - 800/2 = 17,600
        _, _, r = hand([bar(18000, sig=1), bar(18000, 18000, 17500, 17550)], rules, size=size, margin=m,
                       capital=4000.0)
        b = r.bars
        self.assertEqual(b["exit_reason"].iat[1], LIQ)
        self.assertAlmostEqual(b["exit_price"].iat[1], 17777.777777777777, places=6)
        # the fee: 2% of 35,555.56 is 711.11, so equity 4,000 - 444.44 - 711.11 = 2,844.44 is below T = 3,200
        self.assertEqual((b["eval_event"].iat[1], b["eval_state"].iat[1]), (E.EV_DRAWDOWN, FAILED))
        # a stop exactly at A: A = 18,000 - 1,000 / 20 = 17,950
        rows = [bar(18000, sig=1, lvl=17950), bar(18000, lvl=17950), bar(18000, 18000, 17940, 17945, lvl=17950)]
        _, _, r = hand(rows, utc(max_drawdown=MaxDrawdown(1000, trail="none")), stop=True)
        b = r.bars
        self.assertEqual((b["exit_reason"].iat[2], b["exit_price"].iat[2]), (STOP, 17950.0))
        self.assertEqual((b["eval_event"].iat[2], b["eval_state"].iat[2]), (E.EV_DRAWDOWN, FAILED))

    def test_10_realized_basis(self):
        """A 1,200 open loss that recovers: no breach with basis="realized", a breach with "equity"."""
        rows = [bar(18000, sig=1), bar(18000, 18000, 17940, 17990, ex=1), bar(18050), bar(18050)]
        _, _, r = hand(rows, utc(daily_loss=DailyLoss(1000, basis="realized")))
        self.assertEqual(r.bars["exit_reason"].iat[2], E.EXIT)
        self.assertTrue((r.bars["eval_state"] == ACTIVE).all())
        _, _, r = hand(rows, utc(daily_loss=DailyLoss(1000)))
        self.assertEqual(r.bars["exit_reason"].iat[1], ACCOUNT)

    def test_11_start(self):
        """start= on day 5: no orders before it; S is the equity there; day 1 is the start's day."""
        rows = [bar(18000, sig=1)] * 100 + [bar(18000)]
        _, _, r = hand(rows, utc(daily_loss=DailyLoss(1000), start="2024-01-06 00:00"), t0="2024-01-02 00:00")
        b = r.bars
        first = int(np.flatnonzero(b["eval_state"].to_numpy() == ACTIVE)[0])
        self.assertEqual(b.index[first], pd.Timestamp("2024-01-06 00:00", tz="UTC"))
        self.assertTrue(b["entry_price"].iloc[:first + 1].isna().all())
        self.assertEqual(b["entry_price"].iat[first + 1], 18000.0)
        self.assertEqual((b["eval_day"].iat[first], b["daily_floor"].iat[first]), (1.0, 49000.0))

    def test_12_a_level_above_the_open(self):
        """Case 3 with 1 tick of slippage and $0.62 a contract, h = 18,110, l = 17,960, c = 17,980, intraday trail:
        the entry fills at 18,000.25 (cash 49,993.80); the peak at the high (52,188.80) puts T at 50,000 and A at
        18,000.56, rounded up to 18,000.75, above the open; the close reaches it: sold at 18,000.50 after
        slippage, P&L -7.40, equity 49,992.60, failed."""
        costs = Costs(commission_per_unit=0.62, slippage_ticks=1)
        rows = [bar(18000, sig=1), bar(18000, 18110, 17960, 17980)]
        _, _, r = hand(rows, utc(max_drawdown=MaxDrawdown(2000, trail="intraday")), tick=0.25, costs=costs)
        b = r.bars
        self.assertEqual(b["entry_price"].iat[1], 18000.25)
        self.assertEqual((b["rule_fill"].iat[1], b["exit_price"].iat[1]), (18000.75, 18000.5))
        self.assertAlmostEqual(b["trade_pnl"].iat[1], -7.40, places=9)
        self.assertAlmostEqual(b["equity"].iat[1], 49992.60, places=9)
        self.assertEqual(b["eval_state"].iat[1], FAILED)

    def test_13_a_day_closed_late(self):
        """Hourly CME bars on the 12:15 half day: the 11:00 bar ends at 12:00, before the close, and the next row
        is the next session's 17:00 bar; the day is closed at that row's step 0 on the equity at 12:00 (its EOD
        peak and pass check), and the new day starts from the same equity."""
        times = pd.DatetimeIndex(list(chicago("2024-07-03", 9, 3)) + list(chicago("2024-07-03", 17, 2)))
        rows = [bar(18000, sig=1), bar(18000), bar(18100, 18110, 18090, 18100, ex=1), bar(18100), bar(18100)]
        _, _, r = hand(rows, AccountRules(calendar=CME, max_drawdown=MaxDrawdown(2000, lock_at=None)), times=times)
        b = r.bars
        self.assertEqual(b["equity"].iat[2], 52000.0)           # the last bar of the half day ends at 12:00
        self.assertEqual(list(b["eval_day"]), [1, 1, 1, 2, 2])  # 17:00 is a new day: the old one closed late
        self.assertEqual(b["dd_threshold"].iat[2], 48000.0)
        self.assertEqual(b["dd_threshold"].iat[3], 50000.0)     # the EOD peak from 12:00's 52,000
        self.assertEqual((b["exit_price"].iat[3], b["day_pnl"].iat[3]), (18100.0, 0.0))  # from the same equity

    def test_14_a_breach_on_a_reversals_closing_leg(self):
        """A short of 10, a reversal to long due at an open that gaps through the daily floor: the closing leg
        fills, the breach is recorded (paused), and no long is opened. A financing breach at the day's last
        close is flattened at the next session's open, after step 0 clears the pause."""
        rows = [bar(18000, sig=-1), bar(18000, sig=1), bar(18060, 18070, 18050, 18060), bar(18060)]
        _, _, r = hand(rows, utc(daily_loss=DailyLoss(1000)), policy="reverse")
        b = r.bars
        self.assertEqual((b["exit_reason"].iat[2], b["exit_price"].iat[2], b["position"].iat[2]),
                         (REVERSE, 18060.0, 0.0))
        self.assertEqual((b["eval_state"].iat[2], b["eval_event"].iat[2]), (PAUSED, E.EV_DAILY))
        self.assertTrue(math.isnan(b["entry_price"].iat[2]))
        # financing: a short filled at 18,000 at 23:00, the day's last bar, closing at 18,048.25 (-965) pays borrow
        # of 100% a year on 360,965 for an hour (41.18): equity 48,993.82 <= 49,000 at the close, where A = 18,050
        # was never reached: flattened at the next day's first open, with the pause cleared
        rows = [bar(18000, sig=-1), bar(18000, 18048.25, 18000, 18048.25), bar(18048.25), bar(18048.25)]
        _, _, r = hand(rows, utc(daily_loss=DailyLoss(1000)), t0="2024-01-02 22:00", borrow_pct=100.0)
        b = r.bars
        self.assertEqual((b["eval_event"].iat[1], b["eval_state"].iat[1], b["position"].iat[1]),
                         (E.EV_DAILY, PAUSED, -10.0))
        self.assertEqual((b["eval_day"].iat[2], b["exit_reason"].iat[2], b["exit_price"].iat[2]),
                         (2.0, ACCOUNT, 18048.25))
        self.assertEqual(b["eval_state"].iat[2], ACTIVE)


class MoreHand(unittest.TestCase):
    """The edges §8.3's planted bugs need that the corpus family (market entries) doesn't hold."""

    def test_15_a_pause_cancels_a_resting_entry(self):
        """A buy stop resting at 18,100 when the daily loss pauses the day: it is cancelled, and doesn't fill when
        the price reaches it later that day."""
        from weir import stop as stop_entry

        def fn(open: Price, high: Price, low: Price, close: Price, sig: Ratio, ex: Bool, lvl: Price) -> Orders:
            return Orders(entry=sig, exit=ex, entry_type=stop_entry(lvl))

        s = Strategy(fn, "rest", size=MNQ, capital=50_000.0, bar="1h", account_rules=utc(daily_loss=DailyLoss(1000)))
        rows = [bar(18000, sig=1, lvl=18000), bar(18000, 18010, 17990, 18000, sig=1, lvl=18100),
                bar(18000, 18000, 17940, 17960), bar(18050, 18120, 18040, 18110), bar(18110)]
        df = pd.DataFrame(rows, columns=COLUMNS, index=pd.date_range("2024-01-02 18:00", periods=5, freq="1h",
                                                                     tz="UTC"), dtype=float)
        df["ex"] = df["ex"] != 0.0
        b = quiet(s.backtest, df).bars
        self.assertEqual(b["exit_reason"].iat[2], ACCOUNT)
        self.assertTrue(math.isnan(b["entry_limit"].iat[2]) and math.isnan(b["entry_stop"].iat[2]))
        self.assertTrue(math.isnan(b["entry_price"].iat[3]))

    def test_16_the_contract_limit_before_margin(self):
        """D7's order: a request of 7 with max_contracts=5 and margin room for 6: the contract limit cuts it to 5
        (counted) and margin doesn't bite."""
        m = Margin(0.5, 0.25, liquidation_fee_pct=0.0)    # room: 6 * 18,000 * 2 * 0.5 = 108,000 of capital
        _, _, r = hand([bar(18000, sig=1), bar(18000)], utc(max_contracts=5), size=contracts(7, point_value=2.0),
                       margin=m, capital=108_000.0)
        b = r.bars
        self.assertEqual((b["entry_qty"].iat[1], b["rule_cut"].iat[1], b["margin_capped"].iat[1]), (5.0, 1.0, 0.0))

    def test_17_the_report_and_its_warnings(self):
        """``res.evaluation``'s verdict, its one-line text and day table; W0958 (failed), W0959, W0960, W0961 and
        W0963 (open) once per backtest."""
        rows = [bar(18000, sig=1), bar(18000, 18050, 17930, 17980, sig=1), bar(17980, sig=1), bar(17980)]
        s, df, r = hand(rows, utc(max_drawdown=MaxDrawdown(1000, trail="intraday"), max_contracts=5))
        ev = r.evaluation
        self.assertEqual((ev.verdict, ev.day, str(ev.date), ev.rule), ("failed", 1, "2024-01-02",
                                                                         "intraday trailing drawdown"))
        self.assertEqual(str(ev), "failed on day 1 (2024-01-02, intraday trailing drawdown): equity 49,500.00 "
                                  "reached the threshold 49,500.00 on the 2024-01-02 21:00:00+00:00 bar")
        days = ev.days
        self.assertEqual(list(days.index), [1])
        self.assertEqual((days.loc[1, "trades"], days.loc[1, "cut"], days.loc[1, "state"]), (1, 1, "failed"))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            s.backtest(df)
        codes = sorted({str(x.message)[:5] for x in w if str(x.message).startswith("W09")})
        self.assertEqual(codes, ["W0958", "W0960", "W0961"])
        s, df, r = hand([bar(18000, sig=1), bar(18000)], utc(daily_loss=DailyLoss(1000)))
        self.assertEqual(str(r.evaluation), "open after day 1: no rule decided the evaluation before the data ended")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            s.backtest(df)
        self.assertTrue(any(str(x.message).startswith("W0963") for x in w))

    def test_18_live_intents_and_steps(self):
        """Live (D12): the account level is an always-active stop intent with reason "account", ``Step.evaluation``
        has the state and thresholds, a flatten is an expected fill of kind "account", and the flat-by flatten at
        a close is a market-on-close with reason "flat_time"."""
        rows = [bar(18000, sig=1), bar(18000, 18010, 17990, 18000), bar(18000, 18000, 17940, 17960), bar(17960)]
        s, df, _ = hand(rows, utc(daily_loss=DailyLoss(1000)))
        _, steps = quiet(live_steps, s, df)
        self.assertIn({"type": "stop", "side": -1, "price": 17950.0, "qty": 10.0, "reason": "account"},
                      steps[1].intents)
        view = dict(steps[1].evaluation)
        self.assertTrue(math.isnan(view.pop("dd_threshold")))  # no drawdown rule
        self.assertEqual(view, {"state": "active", "day": 1, "day_pnl": 0.0, "daily_floor": 49000.0, "level": 17950.0,
                                "entries": True, "flat_at": None, "trades_left": None})
        self.assertEqual([f["kind"] for f in steps[2].expected_fills], ["account"])
        self.assertEqual(steps[2].evaluation["state"], "paused")
        rules = AccountRules(calendar=CME, flat_by=before_close("50min"))
        s, df, _ = hand([bar(18000, sig=1), bar(18000), bar(18000)], rules, times=chicago("2024-03-05", 12, 3))
        _, steps = quiet(live_steps, s, df)
        self.assertEqual(steps[2].on_close, [{"type": "market_on_close", "reason": "flat_time"}])
        self.assertEqual([f["kind"] for f in steps[2].expected_fills], ["flat_time"])

    def test_19_costs_and_excursions(self):
        """``res.costs()`` and ``res.excursions()`` read an account flatten's price before costs (``rule_fill``):
        case 12 pays 12.40 of commission and 10.00 of slippage; its path runs to the level on the way down from
        the high; case 2's flatten at the open ends the exit bar's path there."""
        costs = Costs(commission_per_unit=0.62, slippage_ticks=1)
        s, df, r = hand([bar(18000, sig=1), bar(18000, 18110, 17960, 17980)],
                        utc(max_drawdown=MaxDrawdown(2000, trail="intraday")), tick=0.25, costs=costs)
        c = r.costs()
        self.assertAlmostEqual(float(c["commission"].sum()), 12.40, places=9)
        self.assertAlmostEqual(float(c["slippage"].sum()), 10.00, places=9)
        x = r.excursions(df)
        self.assertEqual((x["mae"].iat[0], x["mfe"].iat[0]), (17960.0, 18110.0))
        s, df, r = hand([bar(18000, sig=1), bar(18000, 18010, 17990, 18000), bar(17925, 17930, 17900, 17920)],
                        utc(daily_loss=DailyLoss(1000)))
        x = r.excursions(df)
        self.assertEqual((x["mae"].iat[0], x["mfe"].iat[0], x["mae_bar"].iat[0]), (17925.0, 18010.0, 2))


    def test_20_live_entries_follow_the_close_decision(self):
        """The review's case (CME, flat_by="15:10", max_trades_per_day=1, a signal at every hourly close, one exit at
        the 11:00 open): from the 11:00 close no entry intent is listed and the backtest refuses there, at the close
        that decides it; the 15:00 bar closes the day, so its entry is listed and fills at the next session's
        first open. ``Step.evaluation`` gives the flat-by instant and the entries left."""
        rules = AccountRules(calendar=CME, flat_by="15:10", max_trades_per_day=1)
        times = pd.DatetimeIndex(list(chicago("2024-03-05", 8, 8)) + list(chicago("2024-03-05", 17, 1)))
        rows = [bar(18000, sig=1) for _ in range(9)]
        rows[2][5] = 1.0                      # an exit decided at the 10:00 close, filled at the 11:00 open
        s, df, r = hand(rows, rules, times=times)
        b = r.bars
        _, steps = quiet(live_steps, s, df)
        entries = [any(it["reason"] == "entry" for it in st.intents) for st in steps]
        self.assertEqual(entries, [True, False, False, False, False, False, False, True, False])
        self.assertEqual(list(b["rule_refused"]), [0, 0, 0, 1, 1, 1, 1, 0, 0])
        self.assertEqual(b["entry_price"].notna().tolist(), [False, True] + [False] * 6 + [True])
        flat_at = pd.Timestamp("2024-03-05 15:10", tz=CHI).tz_convert("UTC")
        self.assertEqual((steps[3].evaluation["entries"], steps[3].evaluation["flat_at"],
                          steps[3].evaluation["trades_left"]), (False, flat_at, 0))
        self.assertEqual((steps[0].evaluation["entries"], steps[0].evaluation["trades_left"]), (True, 1))

    def test_22_an_intrabar_limit_fill_on_an_ambiguous_bar(self):
        """MaxDrawdown(1,000, intraday, no lock), a buy limit at 18,000 filled on a bar O 18,150 H 18,200 L 18,000
        C 18,100. The bar's path (high first) fills at the low and only reaches the close: no breach. The other
        order fills at the same price, then the high raises the peak to 54,000 (threshold 53,000, level 18,150),
        and the close at 18,100 passes it: ``rule_ambiguous`` 2, and ``path="worst"`` fails there, at 18,150."""
        from weir import limit

        def fn(open: Price, high: Price, low: Price, close: Price, sig: Ratio, ex: Bool, lvl: Price) -> Orders:
            return Orders(entry=sig, exit=ex, entry_type=limit(lvl))

        rows = [bar(18100, sig=1, lvl=18000), bar(18150, 18200, 18000, 18100), bar(18100)]
        df = pd.DataFrame(rows, columns=COLUMNS, index=pd.date_range("2024-01-02 18:00", periods=3, freq="1h",
                                                                     tz="UTC"), dtype=float)
        df["ex"] = df["ex"] != 0.0
        got = {}
        for path in ("tradingview", "worst"):
            rules = utc(max_drawdown=MaxDrawdown(1000, trail="intraday", lock_at=None), path=path)
            s = Strategy(fn, f"lim_{path}", size=MNQ, capital=50_000.0, bar="1h", account_rules=rules)
            got[path] = res = quiet(s.backtest, df)
            self.assertEqual((res.bars["entry_price"].iat[1], res.bars["rule_ambiguous"].iat[1]), (18000.0, 2.0))
        tv, worst = got["tradingview"].bars, got["worst"].bars
        self.assertEqual((tv["position"].iat[1], tv["eval_state"].iat[1]), (10.0, ACTIVE))
        self.assertEqual((worst["exit_reason"].iat[1], worst["exit_price"].iat[1], worst["eval_state"].iat[1]),
                         (ACCOUNT, 18150.0, FAILED))
        x = got["worst"].excursions(df)       # the trade's path is the order the broker took: low, high, level
        self.assertEqual((x["mae"].iat[0], x["mfe"].iat[0]), (18000.0, 18200.0))

    def test_23_an_account_flatten_that_cannot_fill(self):
        """A short at 2^53 - 1,001 on a 1.0 grid (one unit, pv 1, a tick of slippage) and DailyLoss(1,001): the
        level is 2^53, where the flatten's price after slippage overflows the grid. The breach is recorded all the
        same (paused), and the flatten fills at the next open."""
        M = float(2 ** 53)
        rows = [bar(M - 1000, sig=-1), bar(M - 1000, M, M - 1100, M - 1050), bar(M - 1050), bar(M - 1060)]
        _, _, r = hand(rows, utc(daily_loss=DailyLoss(1001)), tick=1.0, size=contracts(1, point_value=1.0),
                       costs=Costs(slippage_ticks=1))
        b = r.bars
        self.assertEqual((b["position"].iat[1], b["eval_state"].iat[1], b["eval_event"].iat[1]), (-1.0, PAUSED,
                                                                                                   E.EV_DAILY))
        self.assertEqual((b["exit_reason"].iat[2], b["exit_price"].iat[2], b["position"].iat[2]),
                         (ACCOUNT, M - 1049, 0.0))

    def test_24_a_row_without_prices_decides_from_its_own_time(self):
        """CME, flat_by="15:10", hourly bars from 12:00 CT, a signal at the 13:00 close (the 14:00 bar ends by
        15:10: listed), no prices on the 14:00 row: the next bar (15:00) would end after 15:10, so that row lists
        no entry and says ``entries`` False, and the 15:00 bar refuses the waiting entry (W0959)."""
        rules = AccountRules(calendar=CME, flat_by="15:10")
        rows = [bar(18000), bar(18000, sig=1), [nan, nan, nan, nan, 0.0, 0.0, nan], bar(18000)]
        s, df, r = hand(rows, rules, times=chicago("2024-03-05", 12, 4))
        _, steps = quiet(live_steps, s, df)
        self.assertEqual([any(it["reason"] == "entry" for it in st.intents) for st in steps],
                         [False, True, False, False])
        self.assertEqual([st.evaluation["entries"] for st in steps], [True, True, False, True])
        self.assertEqual((r.bars["rule_refused"].iat[3], r.bars["entry_price"].isna().all()), (1.0, True))


class Checks(unittest.TestCase):
    """§4's compile-time checks (W0236-W0239), the combinations phase 1 refuses, and the routing."""

    def compile_codes(self, rules, **kw):
        def fn(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0)
        opts = {"bar": "1h", **kw}
        try:
            Strategy(fn, "c", account_rules=rules, **opts)
        except WeirError as e:
            return e.codes
        return []

    def test_codes(self):
        cases = [
            (AccountRules(daily_loss=DailyLoss(1000)), {}, "W0236"),
            (AccountRules(calendar="Mars/Olympus", daily_loss=DailyLoss(1000)), {}, "W0236"),
            (utc(), {}, "W0237"),
            (utc(daily_loss=DailyLoss(-5)), {}, "W0237"),
            (utc(daily_loss=DailyLoss(3000), max_drawdown=MaxDrawdown(2000)), {}, "W0237"),
            (utc(max_drawdown=MaxDrawdown(2000, lock_at=1000.0)), {}, "W0237"),
            (utc(max_drawdown=MaxDrawdown(2000, trail="weekly")), {}, "W0237"),
            (utc(target=0), {}, "W0237"),
            (utc(target=100, max_day_share=1.5), {}, "W0237"),
            (utc(max_trades_per_day=1.5), {}, "W0237"),
            (AccountRules(calendar=SESSION_CALENDARS["ny"], flat_by="20:00"), {}, "W0237"),
            (utc(flat_by="noon"), {}, "W0237"),
            (utc(target=100, on_pass="later"), {}, "W0237"),
            (utc(target=100), {"sleeves": 2}, "W0238"),
            (utc(target=100), {"bar": None}, "W0239"),
            (AccountRules(calendar=SESSION_CALENDARS["ny"], flat_by=before_close("10min")), {"bar": "1D"}, "W0239"),
        ]
        for rules, kw, code in cases:
            with self.subTest(rules=rules, kw=kw):
                self.assertEqual(self.compile_codes(rules, **kw)[:1], [code])
        self.assertEqual(self.compile_codes(utc(target=100)), [])

    def test_capacity_is_refused(self):
        from weir import Capacity, Volume

        def fn(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
            return Orders(entry=1.0)
        with self.assertRaises(WeirError) as cm:
            Strategy(fn, "c", bar="1h", capacity=Capacity(0.1), account_rules=utc(target=100))
        self.assertIn("W0405", cm.exception.codes)

    def test_saved_as_ir_25_since_phase_2(self):
        """Phase 1 ran these strategies on Python only (no IR text, W0501 on ``save()``). Since phase 2 they are
        IR 25 (``tests/test_account_rules_rust.py`` checks the Rust engine): ``save()`` and ``to_text()`` write
        them, the calendar table renumbered (two processes give the same)."""
        s, df, r = hand([bar(18000, sig=1), bar(18000)], utc(target=100))
        self.assertTrue(same(matrix(quiet(s.backtest, df, engine="python")), matrix(r)))
        self.assertTrue(s.ir.to_text().startswith("weir-ir 25\n"))
        text = s.program_text()
        self.assertEqual(text, s.saved_ir())
        self.assertTrue(text.startswith("weir-ir 25\n"))
        self.assertIn("calendar 0 ", text)
        broker = next(ln for ln in text.splitlines() if ln.startswith("broker "))
        self.assertEqual(float(broker.split()[-17]), 0.0)   # the account block's table: the file's number 0
        snap = s.live().state_bytes()
        self.assertTrue(same(matrix(load_state(s, snap).warmup(df)), matrix(r)))

    def test_only_brokers_with_the_bit_have_its_columns(self):
        def fn(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0)
        plain = Strategy(fn, "p")
        self.assertFalse(set(E.ACCOUNT_OUTPUT_NAMES) & set(plain.bar_columns))
        s, _, _ = hand([bar(18000)], utc(target=100))
        self.assertTrue(set(E.ACCOUNT_OUTPUT_NAMES) <= set(s.bar_columns))


class Compatibility(unittest.TestCase):
    def test_programs_without_account_rules_are_unchanged(self):
        """Every digest recorded on main before LUC-140 (``account_rules_compat.py``): IR versions, texts,
        fingerprints, outputs, trades and snapshots, on both engines."""
        import account_rules_compat
        with open(os.path.join(HERE, "fixtures", "account_rules_compat.json")) as f:
            before = json.load(f)
        now = account_rules_compat.digests()
        # fresh_compat's calendar draws depend on whether exchange_calendars is installed: the fixture holds both
        # sets (signal_cal_xc*, signal_cal_noxc*), and the environment's is compared
        import test_calendars
        other = "signal_cal_noxc" if test_calendars.xc is not None else "signal_cal_xc"
        before = {k: v for k, v in before.items() if not k.startswith(other)}
        self.assertEqual(sorted(now), sorted(before))
        for name in before:
            with self.subTest(name=name):
                self.assertEqual(now[name], before[name])


# --- the reference corpus ----------------------------------------------------------------------
SESSION_CALENDARS = {
    "cme": CME,
    "ny": Calendar.session("America/New_York", "09:30", "16:00", holidays=["2024-07-04"],
                           early_closes={"2024-07-03": "13:00"}, start="2024-01-01", end="2024-12-31", name="NY"),
}


def draw(seed):
    """A random strategy and rule set, as plain data (the reference reads these, never the Strategy)."""
    rng = np.random.default_rng(seed)
    pick = lambda xs, p=None: xs[int(rng.choice(len(xs), p=p))]  # noqa: E731
    sp = {"seed": seed}
    sp["calendar"] = pick(["24/7", "cme", "ny"], [0.4, 0.4, 0.2])
    sp["tick"] = pick([None, 0.25, 1.0], [0.4, 0.4, 0.2])
    sp["policy"] = pick(["ignore", "reverse"])
    sp["n"] = float(pick([1, 3, 10]))
    sp["pv"] = 2.0
    sp["stop"] = rng.random() < 0.5
    sp["slip"] = int(rng.integers(0, 2))
    sp["comm"] = float(pick([0.0, 0.62]))
    sp["margin"] = (0.05, 0.045, 0.5) if rng.random() < 0.25 else None
    sp["capital"] = 50_000.0 if sp["margin"] is None else float(pick([8_000.0, 20_000.0]))
    risk = sp["n"] * sp["pv"]                        # money per point
    unit = risk * 15.0                               # money per typical bar
    sp["daily"] = round(unit * float(rng.uniform(1.0, 4.0))) if rng.random() < 0.7 else None
    sp["basis"] = pick(["equity", "realized"], [0.8, 0.2])
    sp["fails"] = rng.random() < 0.2
    sp["dd"] = round(unit * float(rng.uniform(2.0, 8.0))) if rng.random() < 0.8 else None
    if sp["daily"] is not None and sp["dd"] is not None and sp["daily"] >= sp["dd"]:
        sp["daily"] = sp["dd"] // 2
    sp["trail"] = pick(["none", "eod", "intraday"], [0.2, 0.3, 0.5])
    sp["lock"] = pick(["start", None, "plus"])
    sp["contracts"] = float(pick([None, 2.0, 5.0], [0.6, 0.2, 0.2]) or 0.0) or None
    sp["trades"] = pick([None, 2, 4], [0.6, 0.2, 0.2])
    sp["flat_by"] = pick([None, "before", "hhmm"], [0.4, 0.3, 0.3])
    sp["target"] = round(unit * float(rng.uniform(2.0, 6.0))) if rng.random() < 0.6 else None
    sp["min_days"] = int(rng.integers(0, 3))
    sp["share"] = pick([None, 0.6], [0.7, 0.3])
    sp["on_pass"] = pick(["stop", "continue"], [0.6, 0.4])
    sp["path"] = pick(["tradingview", "worst"], [0.6, 0.4])
    sp["start"] = rng.random() < 0.3
    if all(sp[k] is None for k in ("daily", "dd", "contracts", "trades", "flat_by", "target")):
        sp["dd"] = round(unit * 4.0)
    if seed >= AMBIGUOUS_SEEDS:  # biased to wide bars under a tight intraday trail: ambiguous bars, path="worst"
        sp.update(trail="intraday", dd=round(unit * float(rng.uniform(1.5, 3.0))), daily=None, margin=None,
                  capital=50_000.0, lock=None, target=None)
    return sp


def rules_of(sp, times):
    cal = "24/7" if sp["calendar"] == "24/7" else SESSION_CALENDARS[sp["calendar"]]
    kw = {}
    if sp["daily"] is not None:
        kw["daily_loss"] = DailyLoss(sp["daily"], basis=sp["basis"], fails=sp["fails"])
    if sp["dd"] is not None:
        lock = {"start": "start", None: None, "plus": sp["capital"] + sp["dd"] / 4}[sp["lock"]]
        kw["max_drawdown"] = MaxDrawdown(sp["dd"], trail=sp["trail"], lock_at=lock)
    if sp["flat_by"] == "before":
        kw["flat_by"] = before_close("90min")
    elif sp["flat_by"] == "hhmm":
        kw["flat_by"] = {"24/7": "21:30", "cme": "14:45", "ny": "15:00"}[sp["calendar"]]
    if sp["start"]:
        kw["start"] = times[len(times) // 5]
    return AccountRules(calendar=cal, max_contracts=sp["contracts"], max_trades_per_day=sp["trades"],
                        target=sp["target"], min_days=sp["min_days"], max_day_share=sp["share"],
                        on_pass=sp["on_pass"], path=sp["path"], **kw)


def build(sp, times):
    tick = sp["tick"]
    P = Price if tick is None else Price(tick=tick)

    def fn(open: P, high: P, low: P, close: P, sig: Ratio, ex: Bool, lvl: Price) -> Orders:
        return Orders(entry=sig, exit=ex, stop=lvl if sp["stop"] else None, when_in_position=sp["policy"])

    costs = Costs(commission_per_unit=sp["comm"], **({"slippage_ticks": sp["slip"]} if tick
                                                     else {"slippage": 0.37 * sp["slip"]}))
    margin = Margin(*sp["margin"]) if sp["margin"] else None
    return Strategy(fn, f"a{sp['seed']}", size=contracts(sp["n"], point_value=sp["pv"]), costs=costs,
                    capital=sp["capital"], margin=margin, bar="1h", account_rules=rules_of(sp, times))


def session_times(sp, rng, T):
    """Hourly bars: every hour on "24/7", else each session's hours from its open; some rows dropped (gaps)."""
    if sp["calendar"] == "24/7":
        t = pd.date_range(pd.Timestamp("2024-03-01 00:00", tz="UTC") + pd.Timedelta(hours=int(rng.integers(24))),
                          periods=int(T * 1.1), freq="1h")
    else:
        from weir import calendars
        starts, ends, _ = calendars.table("1D", SESSION_CALENDARS[sp["calendar"]]).arrays()
        k0 = int(rng.integers(100, 180))
        rows = []
        for s0, e0 in zip(starts[k0:k0 + 40], ends[k0:k0 + 40]):
            rows += list(np.arange(int(s0), int(e0), 3_600_000_000))
        t = pd.to_datetime(np.array(rows[:int(T * 1.1)]), unit="us", utc=True)
    keep = rng.random(len(t)) > 0.06
    keep[:3] = True
    return pd.DatetimeIndex(t[keep][:T])


@functools.lru_cache(maxsize=None)
def corpus_data(seed, T=260):
    sp = draw(seed)
    rng = np.random.default_rng(70_000 + seed)
    times = session_times(sp, rng, T)
    T = len(times)
    step = rng.normal(0.0, 1.0, T) * rng.choice([8.0, 15.0, 30.0], T)
    step[rng.random(T) < 0.05] *= 6.0                              # jumps: gaps through levels
    c = 18_000.0 + np.cumsum(step) + rng.random(T)
    o = np.r_[c[0], c[:-1]] + rng.normal(0.0, 4.0, T) * (rng.random(T) < 0.3)
    o += rng.normal(0.0, 60.0, T) * (rng.random(T) < 0.04)        # gaps at the open
    wide = np.where(rng.random(T) < (0.6 if seed >= AMBIGUOUS_SEEDS else 0.25), 30.0, 6.0)  # wide bars
    h = np.maximum(o, c) + rng.exponential(wide)
    lo = np.minimum(o, c) - rng.exponential(wide)
    if sp["tick"]:
        o, h, lo, c = (np.round(x / sp["tick"]) * sp["tick"] for x in (o, h, lo, c))
        h, lo = np.maximum.reduce([h, o, c]), np.minimum.reduce([lo, o, c])
    nan_rows = rng.random(T) < 0.02
    for x in (o, h, lo, c):
        x[nan_rows] = np.nan
    side = np.where(rng.random(T) < 0.5, 1.0, -1.0)
    sig = np.where(rng.random(T) < 0.35, side, 0.0)
    ex = rng.random(T) < 0.08
    lvl = np.where(np.isnan(c), np.nan, c - side * rng.choice([10.0, 25.0, 60.0], T) - rng.random(T))
    df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "sig": sig, "ex": ex, "lvl": lvl}, index=times)
    return sp, df


@functools.lru_cache(maxsize=None)
def corpus():
    out = []
    for seed in list(range(N_SINGLE)) + list(range(AMBIGUOUS_SEEDS, AMBIGUOUS_SEEDS + N_AMBIGUOUS)):
        sp, df = corpus_data(seed)
        s = build(sp, df.index)
        out.append((sp, s, df, quiet(s.backtest, df)))
    return out


# --- the reference: §3 from the design alone, in exact decimals -----------------------------------------
def D(x) -> Decimal:
    return Decimal(float(x)) if not isinstance(x, Decimal) else x


def on_grid(level, tick, up):
    """0002's placement of a level on a grid: the nearest point within the snap window, else up or down."""
    from test_margin import on_grid as og
    return og(level, D(tick), up)


def _flat_instants(sp, starts, ends):
    """Each session's flat-by instant (D6), from the calendar's zone with zoneinfo."""
    import datetime as dt
    from zoneinfo import ZoneInfo
    if sp["flat_by"] is None:
        return [math.inf] * len(starts)
    if sp["flat_by"] == "before":
        return [e - 90 * 60_000_000 for e in ends]
    tz = ZoneInfo({"24/7": "UTC", "cme": CHI, "ny": "America/New_York"}[sp["calendar"]])
    hh, mm = map(int, {"24/7": "21:30", "cme": "14:45", "ny": "15:00"}[sp["calendar"]].split(":"))
    out = []
    for s0, e0 in zip(starts, ends):
        local = dt.datetime.fromtimestamp(s0 / 1e6, tz)
        x = None
        for add in (0, 1):
            d = local.date() + dt.timedelta(days=add)
            cand = dt.datetime(d.year, d.month, d.day, hh, mm, tzinfo=tz)
            us = int(cand.timestamp()) * 1_000_000
            if us >= s0:
                x = us
                break
        out.append(min(x, e0))
    return out


def _sessions(sp, lo, hi):
    """``[(start, end)]`` sessions covering ``[lo, hi]``: whole UTC days on "24/7", else the calendar's table."""
    if sp["calendar"] == "24/7":
        day = 86_400_000_000
        first = (int(lo) // day) * day
        return [(a, a + day) for a in range(first, int(hi) + day, day)]
    from weir import calendars
    starts, ends, _ = calendars.table("1D", SESSION_CALENDARS[sp["calendar"]]).arrays()
    return list(zip(starts.astype(np.int64).tolist(), ends.astype(np.int64).tolist()))


def reference(sp, df):
    """The account bar by bar from §3 (and §13's as-built rules), with none of the broker's code. Returns
    column -> list: position, cash, equity, exit_price, exit_reason, entry_price, eval_state, eval_day,
    daily_floor, dd_threshold, rule_level, eval_event, rule_refused, rule_cut, rule_ambiguous, flat_gap,
    eval_low, rule_fill."""
    tick = None if sp["tick"] is None else D(sp["tick"])
    pv, n = D(sp["pv"]), D(sp["n"])
    adv = D(sp["slip"]) * tick if tick is not None else D(0.37) * sp["slip"]
    comm = D(sp["comm"])
    times = (df.index.as_unit("us").asi8).tolist()
    bar_us = 3_600_000_000
    sess = _sessions(sp, times[0], times[-1])
    sess_end = [e for _, e in sess]
    flats = _flat_instants(sp, [a for a, _ in sess], sess_end)
    start_us = times[len(times) // 5] if sp["start"] else -math.inf
    cap = D(sp["capital"])
    daily = None if sp["daily"] is None else D(sp["daily"])
    realized = sp["basis"] == "realized"
    dd = None if sp["dd"] is None else D(sp["dd"])
    lock = None
    if dd is not None:
        lock = {"start": cap, None: None, "plus": D(sp["capital"] + sp["dd"] / 4)}[sp["lock"]]
    trail = sp["trail"]
    target = None if sp["target"] is None else D(sp["target"])
    max_c = None if sp["contracts"] is None else D(sp["contracts"])
    max_t = sp["trades"]
    worst = sp["path"] == "worst"
    cont = sp["on_pass"] == "continue"

    def grid(x, up):
        return x if tick is None else on_grid(x, tick, up)

    st = {"cash": cap, "q": D(0), "avg": None, "stop": None, "pend": 0, "pend_exit": False, "state": 0, "day": 0,
          "day_i": None, "day_start": None, "day_cash": None, "S": None, "peak": None, "trades": 0, "tdays": 0,
          "filled": False, "closed": False, "best": None, "last_eq": None, "flat_at": math.inf, "force": False,
          "passed": False, "last_t": None, "blocked": False}
    out = {k: [] for k in ("position", "cash", "equity", "exit_price", "exit_reason", "entry_price", "eval_state",
                           "eval_day", "daily_floor", "dd_threshold", "rule_level", "eval_event", "rule_refused",
                           "rule_cut", "rule_ambiguous", "flat_gap", "eval_low", "rule_fill")}

    def eq_at(p):
        return st["cash"] + (st["q"] * pv * (p - st["avg"]) if st["q"] != 0 else 0)

    def armed():
        return st["state"] in (ACTIVE, PAUSED)

    def T_of(peak):
        if dd is None:
            return None
        if trail == "none":
            return st["S"] - dd
        t = peak - dd
        return t if lock is None else min(t, lock)

    def F_eq():
        return None if daily is None or realized else st["day_start"] - daily

    def level(H):
        """A(H) on the grid, against the trader; None for no level."""
        if st["q"] == 0 or H is None:
            return None
        a = st["avg"] + (H - st["cash"]) / (st["q"] * pv)
        return grid(a, st["q"] > 0)

    def nearer(T):
        aF, aT = level(F_eq()), level(T)
        if aF is None:
            return aT, E.EV_DRAWDOWN
        if aT is None:
            return aF, E.EV_DAILY
        long = st["q"] > 0
        return (aF, E.EV_DAILY) if ((aF > aT) if long else (aF < aT)) else (aT, E.EV_DRAWDOWN)

    def rank(c):
        if c == E.EV_DRAWDOWN or (c == E.EV_DAILY and sp["fails"]):
            return 3
        return {E.EV_PASS: 2, E.EV_DAILY: 1}.get(c, 0)

    bar = {}

    def event(c):
        if rank(c) > rank(bar["event"]):
            bar["event"] = c

    def breach(rule):
        event(rule)
        if rule == E.EV_DRAWDOWN or sp["fails"]:
            st["state"] = FAILED
        elif st["state"] != FAILED:
            st["state"] = PAUSED
        st["pend"], st["pend_exit"] = 0, False

    def reached(eq, exit_fill=True):
        if dd is not None and eq <= T_of(st["peak"]):
            return E.EV_DRAWDOWN
        if daily is not None and st["state"] != PAUSED:
            if realized:
                if exit_fill and st["cash"] - st["day_cash"] <= -daily:
                    return E.EV_DAILY
            elif eq <= st["day_start"] - daily:
                return E.EV_DAILY
        return 0

    def mark(eq):
        bar["low"] = min(bar["low"], eq)

    def post_fill(raw):
        if not armed():
            return
        eq = eq_at(raw)
        mark(eq)
        if trail == "intraday":
            st["peak"] = max(st["peak"], eq)
        r = reached(eq)
        if r:
            breach(r)

    def filled():
        if st["state"] != 0 and not st["filled"]:
            st["filled"] = True
            st["tdays"] += 1

    def fill_price(raw, side):
        return raw + side * adv

    def close(raw, why):
        side = 1 if st["q"] > 0 else -1
        px = fill_price(raw, -side)
        fee = D(sp["margin"][2]) / 100 * (abs(st["q"]) * pv * px) if why == LIQ else 0
        pnl = st["q"] * pv * (px - st["avg"]) - abs(st["q"]) * comm - fee
        st["cash"] += pnl
        st["q"], st["avg"], st["stop"] = D(0), None, None
        bar["exits"].append((px, why))
        filled()

    def L_level():
        if sp["margin"] is None or st["q"] == 0:
            return None
        m = D(sp["margin"][1])
        w = abs(st["q"]) * pv
        if st["q"] > 0:
            lv = (w * st["avg"] - st["cash"]) / (w * (1 - m))
            if not lv > D(1e-9) * st["avg"]:
                return None
        else:
            lv = (st["cash"] + w * st["avg"]) / (w * (1 + m))
        return grid(lv, st["q"] > 0)

    def open_(side, raw):
        px = fill_price(raw, side)
        q = n
        if max_c is not None and q > max_c:
            q = max_c
            bar["cut"] = 1
        if sp["margin"] is not None:
            eq = st["cash"]
            if not eq > 0:
                q = D(0)
            else:
                qmax = eq / (px * pv * D(sp["margin"][0]) + comm)
                if q > qmax:
                    q = qmax if qmax > 0 else D(0)
        if q == 0:
            return
        st["cash"] -= q * comm
        st["q"], st["avg"] = side * q, px
        st["trades"] += 1
        bar["entry"] = px
        filled()

    def blocked_after(t):
        """Whether no entry can fill on the bar after the row at ``t`` (a close, or a row without prices)."""
        if not armed():
            return True
        if st["closed"] or t + bar_us >= sess_end[st["day_i"]]:
            return False
        return st["state"] == PAUSED or bool(max_t and st["trades"] >= max_t) or t + 2 * bar_us > st["flat_at"]

    def refuse(t):
        ok = (not st["blocked"] and st["state"] == ACTIVE and not (t + bar_us > st["flat_at"])
              and not (max_t and st["trades"] >= max_t))
        if not ok and armed():
            bar["refused"] = 1
        return not ok

    def close_day(eq):
        pnl = eq - st["day_start"]
        st["best"] = pnl if st["best"] is None else max(st["best"], pnl)
        if trail == "eod":
            st["peak"] = max(st["peak"], eq)
        st["closed"] = True
        if target is None or not armed() or st["q"] != 0:
            return
        profit = st["cash"] - st["S"]
        if not (profit >= target and st["tdays"] >= sp["min_days"]):
            return
        if sp["share"] is not None and not st["best"] <= D(sp["share"]) * profit:
            return
        if not st["passed"]:
            st["passed"] = True
            event(E.EV_PASS)
        if not cont:
            st["state"] = PASSED
            st["pend"], st["pend_exit"] = 0, False

    def new_day(i, eq):
        st["day_i"], st["day_start"], st["day_cash"] = i, eq, st["cash"]
        st["trades"] = 0
        if st["state"] == PAUSED:
            st["state"] = ACTIVE
        st["day"] += 1
        st["filled"] = st["closed"] = False
        st["flat_at"] = flats[i]

    def walk(path, start, brackets):
        """The bar's exit for the position on ``path`` from ``start``: (fill, reason, rule, k, reached,
        favourable equities passed before the exit)."""
        side = 1 if st["q"] > 0 else -1
        hi = 1 if path[1] == path_hi[0] else 2
        stop = st["stop"] if brackets else None
        liq = L_level()
        peak = st["peak"]
        lvl_a, rule = nearer(T_of(peak)) if armed() else (None, 0)
        ups = []

        def beyond(x, lv):
            return lv is not None and ((x <= lv) if side > 0 else (x >= lv))

        def nearest(cands):
            # cands: [(level, reason)] in tie priority order (stop, account, liquidation): the nearest wins
            best = None
            for lv, why in cands:
                if best is None or ((lv > best[0]) if side > 0 else (lv < best[0])):
                    best = (lv, why)
            return best

        def pick(cands, fill_at):
            lv, why = nearest(cands)
            acc = any(w == ACCOUNT for _, w in cands)
            a_lv = next((x for x, w in cands if w == ACCOUNT), None)
            reached_ = acc and (k == 0 or a_lv == lv)
            return (fill_at if fill_at is not None else lv), why, rule, k, reached_, ups

        k = 0
        cands = [(x, why) for x, why in ((stop, STOP), (lvl_a, ACCOUNT), (liq, LIQ)) if beyond(start, x)]
        if cands:
            return pick(cands, start)
        for k in range(1, 4):
            x = path[k]
            fav = ((k == hi) if k < 3 else (hi != 2)) == (side > 0)
            if fav:
                if trail == "intraday" and armed():
                    e = eq_at(x)
                    ups.append((k, e))
                    if e > peak:
                        peak = e
                        lvl_a, rule = nearer(T_of(peak))
                continue
            a = start if k == 1 else path[k - 1]
            if beyond(a, lvl_a):
                return a, ACCOUNT, rule, k, True, ups
            cands = [(lv, why) for lv, why in ((stop, STOP), (lvl_a, ACCOUNT), (liq, LIQ)) if beyond(x, lv)]
            if cands:
                return pick(cands, None)
        return None, 0, 0, None, False, ups

    path_hi = [None]
    for i, t in enumerate(times):
        o, h, l, c = (df[k].iat[i] for k in ("open", "high", "low", "close"))
        bar.clear()
        bar.update(event=0, refused=0, cut=0, amb=0, gap=0, low=Decimal("Infinity"), fill=None, exits=[],
                   entry=None)
        stepped = not any(math.isnan(x) for x in (o, h, l, c))
        if not stepped and st["state"] != 0:
            st["last_t"] = t  # the next bar's entries are decided from this row's own time
        if stepped:
            o, h, l, c = D(o), D(h), D(l), D(c)
            path_hi[0] = h
            st["blocked"] = st["state"] != 0 and blocked_after(st["last_t"])
            # 0. the start or a new day, then a forced flatten at the open
            j = next(k for k, e in enumerate(sess_end) if e > t)
            if st["state"] == 0:
                if t >= start_us:
                    st["S"] = st["peak"] = st["cash"]
                    st["state"] = ACTIVE
                    new_day(j, st["S"])
            elif j != st["day_i"]:
                if not st["closed"]:
                    close_day(st["last_eq"])
                new_day(j, st["last_eq"])
            if st["q"] != 0:
                if st["force"] or t + bar_us > st["flat_at"]:
                    why = ACCOUNT if st["force"] else FLAT
                    bar["gap"] = int(not st["force"])
                    close(o, why)
                    bar["fill"] = o
                    st["pend_exit"] = False
                    post_fill(o)
            st["force"] = False
            # 1. the open
            held_before = st["q"] != 0
            if st["pend"]:
                side = st["pend"]
                if st["q"] != 0:
                    close(o, REVERSE)
                    post_fill(o)
                if st["pend"] and not refuse(t):
                    open_(side, o)
                st["pend"] = 0
                held_before = False
            elif st["pend_exit"] and st["q"] != 0:
                close(o, E.EXIT)
                post_fill(o)
            st["pend_exit"] = False
            # 2. intrabar
            if st["q"] != 0:
                brackets = held_before and not bar["exits"]
                first = (o, h, l, c) if (h - o) < (o - l) else (o, l, h, c)
                res = walk(first, o, brackets)
                path = first
                if armed() and first[1] != first[2]:
                    alt = (o, first[2], first[1], c)
                    other = walk(alt, o, brackets)
                    if res[4] and not other[4]:
                        bar["amb"] = 1
                    elif other[4] and not res[4]:
                        bar["amb"] = 2
                        if worst:
                            res, path = other, alt
                fill, why, rule, k, _, ups = res
                if armed():
                    mark(eq_at(o))
                    for jj in range(1, 4 if k is None else k):
                        mark(eq_at(path[jj]))
                    if trail == "intraday":
                        for jj, e in ups:
                            if k is None or jj < k:
                                st["peak"] = max(st["peak"], e)
                if fill is not None:
                    close(fill, why)
                    if why in (LIQ, ACCOUNT):
                        st["pend_exit"] = False
                    if why == ACCOUNT:
                        bar["fill"] = fill
                        post_fill(fill)
                        breach(rule)
                        st["pend_exit"] = False
                    else:
                        post_fill(fill)
            # 3. the close: the flat-by flatten, the check, the day's close
            if st["q"] != 0 and t + 2 * bar_us > st["flat_at"]:
                close(c, FLAT)
                bar["fill"] = c
                st["pend_exit"] = False
                post_fill(c)
            eq = eq_at(c)
            if armed():
                if trail == "intraday":
                    st["peak"] = max(st["peak"], eq)
                r = reached(eq, False)
                if r:
                    breach(r)
                    st["force"] = st["q"] != 0
            if st["state"] != 0 and not st["closed"] and t + bar_us >= sess_end[st["day_i"]]:
                close_day(eq)
            st["last_eq"] = eq
            st["last_t"] = t
            # 4. orders for the next bar
            if st["q"] != 0 and sp["stop"] and not math.isnan(df["lvl"].iat[i]):
                st["stop"] = grid(D(df["lvl"].iat[i]), st["q"] < 0)
            sig = df["sig"].iat[i]
            if sig != 0:
                side = 1 if sig > 0 else -1
                held = 0 if st["q"] == 0 else (1 if st["q"] > 0 else -1)
                if (held == 0 or (sp["policy"] == "reverse" and held != side)) and armed():
                    # decided at this close: unless this bar closed the day, no entry while paused, at the trade
                    # limit, or when the next bar (from this bar's end) would end after the flat-by instant; a
                    # refused reversal still exits
                    if blocked_after(t):
                        bar["refused"] = 1
                        if held != 0:
                            st["pend_exit"] = True
                    else:
                        st["pend"] = side
            if not st["pend"] and st["q"] != 0 and df["ex"].iat[i]:
                st["pend_exit"] = True
        started = st["state"] != 0
        f = lambda x: nan if x is None else float(x)  # noqa: E731
        out["position"].append(float(st["q"]))
        out["cash"].append(float(st["cash"]))
        out["equity"].append(float(eq_at(c)) if stepped else nan)
        ex1 = bar["exits"][0] if bar["exits"] else (None, 0)
        out["exit_price"].append(f(ex1[0]))
        out["exit_reason"].append(float(ex1[1]))
        out["entry_price"].append(f(bar["entry"]))
        out["eval_state"].append(float(st["state"]))
        out["eval_day"].append(float(st["day"]))
        out["daily_floor"].append(f((st["day_cash"] if realized else st["day_start"]) - daily)
                                  if started and daily is not None else nan)
        out["dd_threshold"].append(f(T_of(st["peak"])) if started and dd is not None else nan)
        out["rule_level"].append(f(nearer(T_of(st["peak"]))[0]) if armed() and st["q"] != 0 else nan)
        out["eval_event"].append(float(bar["event"]))
        out["rule_refused"].append(float(bar["refused"]))
        out["rule_cut"].append(float(bar["cut"]))
        out["rule_ambiguous"].append(float(bar["amb"]))
        out["flat_gap"].append(float(bar["gap"]))
        out["eval_low"].append(float(min(bar["low"], eq_at(c))) if started and stepped else nan)
        out["rule_fill"].append(f(bar["fill"]))
    return out


def coverage(cases) -> dict:
    """How often each rule and edge fires across ``cases`` ([(sp, strategy, data, result)])."""
    from collections import Counter
    c = Counter()
    for sp, _, df, res in cases:
        b = res.bars
        ev, r1, r2 = (b[k].to_numpy() for k in ("eval_event", "exit_reason", "exit2_reason"))
        fails = bool(sp["fails"])
        c["daily pause"] += int((ev == E.EV_DAILY).sum()) * (not fails)
        c["daily failure"] += int((ev == E.EV_DAILY).sum()) * fails
        c[f"drawdown ({sp['trail']})"] += int((ev == E.EV_DRAWDOWN).sum())
        c["pass"] += int((ev == E.EV_PASS).sum())
        c["refused"] += int((b["rule_refused"] != 0).sum())
        c["cut"] += int((b["rule_cut"] != 0).sum())
        flat = (r1 == FLAT) | (r2 == FLAT)
        c["flat-by at a close"] += int((flat & (b["flat_gap"] == 0)).sum())
        c["flat-by after a gap"] += int((b["flat_gap"] != 0).sum())
        c["ambiguous, reached"] += int((b["rule_ambiguous"] == 1).sum())
        c["ambiguous, missed"] += int((b["rule_ambiguous"] == 2).sum())
        c["path=worst taking the other order"] += int((b["rule_ambiguous"] == 2).sum()) * (sp["path"] == "worst")
        acc = (r1 == ACCOUNT) | (r2 == ACCOUNT)
        c["account flatten"] += int(acc.sum())
        c["account flatten at the open (gap)"] += int((acc & (b["rule_fill"] == df["open"])).sum())
        c["account flatten on a fill bar"] += int((acc & b["entry_price"].notna()).sum())
        c["breach on a reversal's closing leg"] += int(((r1 == REVERSE) & (ev != 0) & b["entry_price"].isna()).sum())
        c["breach after a liquidation"] += int(((r1 == LIQ) & (ev != 0)).sum())
        c["breach after a stop"] += int(((r1 == STOP) & (ev != 0)).sum())
        c["realized-basis pause"] += int((ev == E.EV_DAILY).sum()) * (sp["basis"] == "realized")
        c["evaluation after start="] += int(sp["start"] and (b["eval_state"] != 0).any())
    return dict(c)


EXACT = ("exit_reason", "eval_state", "eval_day", "eval_event", "rule_refused", "rule_cut",
         "rule_ambiguous", "flat_gap")
MONEY = ("position", "cash", "equity", "daily_floor", "dd_threshold", "eval_low")
PRICES = ("exit_price", "entry_price", "rule_level", "rule_fill")


def _close(a, b, rel, absolute):
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= max(absolute, rel * max(abs(a), abs(b)))


def compare(sp, res, df) -> list:
    """The first differences between the broker and the reference, as messages (empty: they agree)."""
    ref = reference(sp, df)
    b = res.bars
    errs = []
    for i in range(len(df)):
        for k in EXACT:
            if not same(b[k].iat[i], ref[k][i]):
                errs.append(f"seed {sp['seed']} bar {i} {k}: broker {b[k].iat[i]!r}, reference {ref[k][i]!r}")
        for k in MONEY:
            if not _close(b[k].iat[i], ref[k][i], 1e-9, 1e-6):
                errs.append(f"seed {sp['seed']} bar {i} {k}: broker {b[k].iat[i]!r}, reference {ref[k][i]!r}")
        for k in PRICES:
            if not _close(b[k].iat[i], ref[k][i], 1e-11, 1e-9):
                errs.append(f"seed {sp['seed']} bar {i} {k}: broker {b[k].iat[i]!r}, reference {ref[k][i]!r}")
        if errs:
            return errs
    return errs


# --- §3.6's invariants, written apart from the kernels ------------------------------------------------
def invariant_failures(sp, res, df) -> list:
    b = res.bars
    out = []
    started = b["eval_state"].to_numpy() != 0
    stepped = b["equity"].notna().to_numpy()
    T = b["dd_threshold"].to_numpy()[started & stepped]
    if len(T) and np.any(np.diff(T) < 0):
        out.append(f"seed {sp['seed']}: the drawdown threshold fell")
    for d, g in b[started & stepped].groupby("eval_day"):
        if g["daily_floor"].nunique(dropna=False) > 1:
            out.append(f"seed {sp['seed']}: the daily floor moved within day {d}")
    state = b["eval_state"].to_numpy()
    over = np.flatnonzero((state == FAILED) | ((state == PASSED) & (sp["on_pass"] == "stop")))
    if len(over):
        after = b.iloc[over[0] + 1:]
        if after["entry_price"].notna().any() or after["exit_price"].notna().any():
            out.append(f"seed {sp['seed']}: a fill after the evaluation ended")
    pos = b["position"].abs().to_numpy()
    if sp["contracts"] is not None and np.any(pos > sp["contracts"]):
        out.append(f"seed {sp['seed']}: a position above max_contracts")
    if sp["trades"] is not None:
        per_day = b[started].groupby("eval_day")["entry_price"].count()
        if (per_day > sp["trades"]).any():
            out.append(f"seed {sp['seed']}: more entries in a day than max_trades_per_day")
    # no position at the close of a bar that ends after the day's flat-by instant
    if sp["flat_by"] is not None:
        t = df.index.as_unit("us").asi8
        sess = _sessions(sp, t[0], t[-1])
        flats = _flat_instants(sp, [a for a, _ in sess], [e for _, e in sess])
        ends = np.array([e for _, e in sess])
        for i in np.flatnonzero(started & stepped & (pos != 0)):
            j = int(np.searchsorted(ends, t[i], side="right"))
            if t[i] + 3_600_000_000 > flats[j]:
                out.append(f"seed {sp['seed']} bar {i}: a position held past the flat-by instant")
                break
    # a recorded breach has equity at or below its threshold (the level reached a tick early on a grid, then the
    # exit's slippage and commission)
    slack = (sp["tick"] or 0.0) * sp["n"] * sp["pv"] + 1e-6
    for i in np.flatnonzero(b["eval_event"].isin([E.EV_DAILY, E.EV_DRAWDOWN]).to_numpy()):
        col = "dd_threshold" if b["eval_event"].iat[i] == E.EV_DRAWDOWN else "daily_floor"
        if sp["basis"] == "realized" and col == "daily_floor":
            continue
        if not b["eval_low"].iat[i] <= b[col].iat[i] + slack:
            out.append(f"seed {sp['seed']} bar {i}: a breach above its threshold")
    # no bar reaches the account level on its path without a breach (constant thresholds, the position held from
    # the bar before, nothing filled at the open, the same day)
    if sp["trail"] != "intraday":
        lvl, held, day = (b[k].shift().to_numpy() for k in ("rule_level", "position", "eval_day"))
        for i in range(1, len(b)):
            if not (stepped[i] and lvl[i] == lvl[i] and held[i] != 0 and day[i] == b["eval_day"].iat[i]):
                continue
            if b["exit_reason"].iat[i] in (E.EXIT, REVERSE, STOP, LIQ, FLAT) or b["eval_state"].iat[i - 1] != ACTIVE:
                continue
            adverse = df["low"].iat[i] <= lvl[i] if held[i] > 0 else df["high"].iat[i] >= lvl[i]
            if adverse and b["eval_event"].iat[i] == 0:
                out.append(f"seed {sp['seed']} bar {i}: the account level reached without a breach")
                break
    # 0014's identity: final equity = capital + the trades' P&L (when the last bar is flat)
    last = int(np.flatnonzero(stepped)[-1])
    total = sp["capital"] + float(res.trades["pnl"].sum())
    if res.open_trade is None and not abs(total - b["equity"].iat[last]) <= 1e-6 * max(1.0, abs(total)):
        out.append(f"seed {sp['seed']}: final equity {b['equity'].iat[last]} != {total}")
    return out


# --- the guarantees ----------------------------------------------------------------------------------------
def live_rows(s, df):
    names = [n for n, _ in s.inputs]
    rows = []
    for t, row in zip(df.index, df.to_dict("records")):
        row = dict(row)
        if Strategy.TIME_INPUT in names:
            row[Strategy.TIME_INPUT] = t
        rows.append({n: row[n] for n in names})
    return rows


def live_steps(s, df):
    live = s.live()
    return live, [live.update(**r) for r in live_rows(s, df)]


def matrix(res):
    return res.bars[list(res.strategy.bar_columns)].to_numpy(dtype=float)


def steps_matrix(s, steps):
    return np.array([[st.values[k] for k in s.bar_columns] for st in steps], dtype=float)


def perturb(df, rows, rng, tick=None):
    noisy = df.copy()
    k = int(rows.sum())
    o = noisy.loc[rows, "open"].to_numpy()
    c = o + rng.normal(0.0, 40.0, k)
    noisy.loc[rows, "close"] = c
    noisy.loc[rows, "high"] = np.maximum(o, c) + 30.0 * rng.random(k)
    noisy.loc[rows, "low"] = np.minimum(o, c) - 30.0 * rng.random(k)
    for col in ("sig", "lvl", "ex"):
        noisy.loc[rows, col] = rng.permutation(noisy.loc[rows, col].to_numpy())
    if tick:
        for col in ("open", "high", "low", "close"):
            noisy[col] = np.round(noisy[col] / tick) * tick
        noisy["high"] = noisy[["open", "high", "close"]].max(axis=1)
        noisy["low"] = noisy[["open", "low", "close"]].min(axis=1)
    return noisy


def replay_failures(sp, s, df, steps) -> list:
    """Each bar's account fills from the previous step's intents and ``Step.evaluation``, the bar's prices and
    §3 alone: a market intent with reason ``account`` fills at the open; the ``account`` stop at its level, or
    at the open on a gap, for a position held from before with no other order working (no bracket stop, no exit,
    no reversal), on a bar of the same day with constant thresholds; a ``flat_time`` market-on-close at the close.
    Prices move by the slippage. The kinds and prices must match ``expected_fills``."""
    out = []
    adv = (sp["tick"] * sp["slip"]) if sp["tick"] else 0.37 * sp["slip"]
    for j in range(1, len(steps)):
        prev, st = steps[j - 1], steps[j]
        o, h, lo, c = (df[k].iat[j] for k in ("open", "high", "low", "close"))
        if any(math.isnan(x) for x in (o, h, lo, c)) or math.isnan(prev.values["equity"]):
            continue
        got = [(f["kind"], f["price"]) for f in st.expected_fills if f["kind"] in ("account", "flat_time")]
        pos = prev.values["position"]
        side = 1.0 if pos > 0 else -1.0
        kinds = {it["reason"] for it in prev.intents}
        want = None
        if "account" in kinds and any(it["type"] == "market" for it in prev.intents if it["reason"] == "account"):
            want = [("account", o - side * adv)]
        elif (pos != 0 and kinds == {"account"} and sp["trail"] != "intraday" and st.evaluation["day"] ==
              prev.evaluation["day"] and st.values["flat_gap"] == 0 and not sp["margin"]):
            level = next(it["price"] for it in prev.intents if it["reason"] == "account")
            if (o <= level) if pos > 0 else (o >= level):
                want = [("account", o - side * adv)]
            elif (lo <= level) if pos > 0 else (h >= level):
                want = [("account", level - side * adv)]
            else:
                want = []
        if any(x["reason"] == "flat_time" for x in st.on_close):
            want = (want or []) + [("flat_time", c - side * adv)] if want is not None else None
            if want is None and pos != 0 and not st.values["exit_reason"] in (STOP, LIQ, ACCOUNT, E.EXIT, REVERSE):
                want = [("flat_time", c - side * adv)]
        if want is None:
            continue
        if [w[0] for w in want] != [g[0] for g in got] or not all(
                abs(w[1] - g[1]) <= 1e-9 * max(1.0, abs(g[1])) for w, g in zip(want, got)):
            out.append(f"seed {sp['seed']} bar {j}: replay {want} != {got}")
            break
    return out


class Corpus(unittest.TestCase):
    def test_every_rule_fires(self):
        """The corpus is not vacuous: every rule and edge of §8.2 that phase 1 builds fires (counts in §13)."""
        got = coverage(corpus())
        minimum = {"daily pause": 30, "daily failure": 3, "drawdown (none)": 5, "drawdown (eod)": 10,
                   "drawdown (intraday)": 30, "pass": 5, "refused": 100, "cut": 100, "flat-by at a close": 50,
                   "flat-by after a gap": 5, "ambiguous, reached": 2, "ambiguous, missed": 5,
                   "path=worst taking the other order": 2, "account flatten": 100,
                   "account flatten at the open (gap)": 3, "account flatten on a fill bar": 50,
                   "breach on a reversal's closing leg": 1, "breach after a liquidation": 1,
                   "breach after a stop": 3, "realized-basis pause": 3, "evaluation after start=": 10}
        for k, v in minimum.items():
            with self.subTest(rule=k):
                self.assertGreaterEqual(got.get(k, 0), v, got)

    def test_the_reference(self):
        failures = [e for sp, _, df, res in corpus() for e in compare(sp, res, df)[:1]]
        self.assertEqual(failures, [])

    def test_invariants(self):
        failures = [e for sp, _, df, res in corpus() for e in invariant_failures(sp, res, df)[:1]]
        self.assertEqual(failures, [])

    def test_the_replay(self):
        failures = []
        for sp, s, df, _ in corpus()[:40]:
            _, steps = quiet(live_steps, s, df)
            failures += replay_failures(sp, s, df, steps)
        self.assertEqual(failures, [])

    def test_no_binding_rule_is_no_rule(self):
        """Rules that never bind (a contract limit far above the size) give the strategy without account rules,
        bit for bit, on every column they share."""
        for sp, _, df, _ in corpus()[:30]:
            loose = dict(sp, daily=None, dd=None, contracts=1e9, trades=None, flat_by=None, target=None,
                         start=False)
            s = build(loose, df.index)
            plain = Strategy(s.fn, "plain", size=s.size, costs=s.costs, capital=s.capital, margin=s.margin,
                             bar="1h")
            a, b = quiet(s.backtest, df).bars, quiet(plain.backtest, df).bars
            with self.subTest(seed=sp["seed"]):
                self.assertTrue(same(a[list(b.columns)].to_numpy(dtype=float), b.to_numpy(dtype=float)))


class Guarantees(unittest.TestCase):
    def test_batch_equals_live(self):
        for sp, s, df, res in corpus()[:40]:
            _, steps = quiet(live_steps, s, df)
            with self.subTest(seed=sp["seed"]):
                self.assertTrue(same(steps_matrix(s, steps), matrix(res)))

    def test_live_entry_intents_against_backtest_fills(self):
        """(Not a hand case: the planted bugs re-run those, and this reads ``corpus()``'s cached results.) On the
        corpus, a market entry intent at a close fills at the next bar, and every entry fill had one, except
        where the close couldn't know: a bar without prices (the entry waits), a next row later than one bar on
        (the fill-time backstop: W0959), or a breach at the next open (a reversal's closing leg)."""
        failures = []
        for sp, s, df, res in corpus()[:40]:
            _, steps = quiet(live_steps, s, df)
            b, t = res.bars, df.index.as_unit("us").asi8
            for j in range(1, len(df)):
                intent = any(it["reason"] == "entry" and it["type"] == "market" for it in steps[j - 1].intents)
                filled = not math.isnan(b["entry_price"].iat[j])
                if intent == filled:
                    continue
                explained = intent and (math.isnan(b["equity"].iat[j]) or t[j] - t[j - 1] != 3_600_000_000
                                        or b["eval_event"].iat[j] != 0)
                if not explained:
                    failures.append(f"seed {sp['seed']} bar {j}: entry intent {intent}, fill {filled}")
                    break
        self.assertEqual(failures, [])

    def test_backtest_of_the_live_log(self):
        """A strategy with an event input (a news blackout) and account rules: ``backtest(live.log,
        **live.event_log)`` gives the live outputs bit for bit, on the strategy's own ``t``."""
        from weir import Time, where
        from weir.events import Events

        def news(t: Time, open: Price, high: Price, low: Price, close: Price, sig: Ratio,
                 ev: Events(on=Ratio, bar="1h")) -> Orders:
            quiet_ = ev.on == 0.0
            return Orders(entry=where(quiet_, sig, 0.0), exit=~quiet_, when_in_position="reverse")

        s = Strategy(news, "news", size=MNQ, costs=Costs(commission_per_unit=0.62, slippage=0.25), capital=50_000.0,
                     bar="1h", account_rules=AccountRules(calendar=CME, daily_loss=DailyLoss(600),
                                                          max_drawdown=MaxDrawdown(1500, trail="intraday"),
                                                          flat_by=before_close("1h"), target=2000))
        df = corpus_data(next(k for k in range(200) if draw(k)["calendar"] == "cme"))[1].copy()
        df["t"] = df.index
        rng = np.random.default_rng(5)
        known = df.index[rng.random(len(df)) < 0.1] + pd.Timedelta("17min")
        ev = pd.DataFrame({"known_at": known, "on": (rng.random(len(known)) < 0.5).astype(float)})
        res = quiet(s.backtest, df[["t", "open", "high", "low", "close", "sig"]], ev=ev)
        live = s.live()
        rows = [{k: r[k] for k in ("t", "open", "high", "low", "close", "sig")} for r in df.to_dict("records")]
        pushed = 0
        steps = []
        for r in rows:
            while pushed < len(ev) and ev["known_at"].iat[pushed] < r["t"] + pd.Timedelta("1h"):
                quiet(live.event, "ev", known_at=ev["known_at"].iat[pushed], on=ev["on"].iat[pushed])
                pushed += 1
            steps.append(quiet(live.update, **r))
        again = quiet(s.backtest, live.log, **live.event_log)
        self.assertTrue(same(steps_matrix(s, steps), matrix(res)))
        self.assertTrue(same(matrix(again), matrix(res)))
        self.assertTrue((res.bars["eval_state"] != 0).any())

    def test_snapshots_split_mid_day(self):
        """Split at random bars, mid-day with a trailing peak above the start, and right after a breach."""
        rng = np.random.default_rng(3)
        kinds = {"peak": 0, "breach": 0}
        for sp, s, df, res in corpus()[:60]:
            b = res.bars
            ks = {int(rng.integers(1, len(df)))}
            peak = np.flatnonzero(((b["dd_threshold"] > b["dd_threshold"].iloc[0]) & (b["eval_state"] == ACTIVE)
                                   & (b["position"] != 0)).to_numpy())
            if len(peak) and peak[len(peak) // 2] + 1 < len(df):
                ks.add(int(peak[len(peak) // 2]) + 1)
                kinds["peak"] += 1
            hit = np.flatnonzero(b["eval_event"].isin([E.EV_DAILY, E.EV_DRAWDOWN]).to_numpy())
            if len(hit) and hit[0] + 1 < len(df):
                ks.add(int(hit[0]) + 1)
                kinds["breach"] += 1
            for k in ks:
                live = s.live()
                quiet(live.warmup, df.iloc[:k])
                again = load_state(s, live.state_bytes())
                rest = quiet(again.warmup, df.iloc[k:])
                with self.subTest(seed=sp["seed"], k=k):
                    self.assertTrue(same(matrix(rest), matrix(res)[k:]))
        self.assertGreater(kinds["peak"], 10)
        self.assertGreater(kinds["breach"], 20)

    def test_causality(self):
        rng = np.random.default_rng(4)
        for sp, s, df, res in corpus()[:40]:
            cut = int(rng.integers(0, len(df)))
            noisy = perturb(df, np.arange(len(df)) > cut, np.random.default_rng(sp["seed"]), sp["tick"])
            with self.subTest(seed=sp["seed"]):
                self.assertTrue(same(matrix(quiet(s.backtest, noisy))[: cut + 1], matrix(res)[: cut + 1]))


# --- the parallel designs (§9 and §13): every broker feature with account rules ---------------------------
def passing_days(s, df) -> list:
    """The days the reference engine's own ``Broker._close_day`` passed the evaluation on, or failed it, as they
    happened: ``(what, the day, the time of the last bar before the event)``."""
    seen, broker = [], engine_py.Broker
    close, breach = broker._close_day, broker._breach

    def close_day(self, equity):
        before = self.passed_once
        close(self, equity)
        if self.passed_once and not before:
            seen.append(("passed", int(self.ev_day), equity))

    def breached(self, rule):
        before = self.ev_state
        breach(self, rule)
        if self.ev_state == engine_py.S_FAILED and before != engine_py.S_FAILED:
            seen.append(("failed", int(self.ev_day), None))
    with mock.patch.object(broker, "_close_day", close_day), mock.patch.object(broker, "_breach", breached):
        quiet(s.backtest, df, engine="python")
    return seen


class DaysClosedLate(unittest.TestCase):
    """A day whose last bar is missing is closed by the next day's first bar: the report names the day it closed."""

    RULES = dict(calendar=CME, target=500)

    def half_day(self, on_pass="stop", then=()):
        """3 July 2024 ends at 12:15, inside the 12:00 bar, so its last hourly bar is 11:00; the next is a session on."""
        times = pd.DatetimeIndex(list(chicago("2024-07-03", 8, 4)) + list(chicago("2024-07-04", 17, 1 + len(then))))
        rows = [bar(18000, sig=1), bar(18000, c=18030), bar(18030, ex=1), bar(18030), bar(18030, sig=1), *then]
        return hand(rows, AccountRules(on_pass=on_pass, **self.RULES), times=times)

    def test_the_verdict_and_the_table(self):
        for engine in ENGINES:
            s, df, _ = self.half_day()
            ev = quiet(s.backtest, df, engine=engine).evaluation
            self.assertEqual((ev.verdict, ev.day, str(ev.date), ev.rule, ev.equity, ev.bar),
                             ("passed", 1, "2024-07-03", "profit target", 50_600.0, df.index[3]))
            self.assertEqual(str(ev), "passed on day 1 (2024-07-03, profit target): balance 50,600.00 at the day's close")
            self.assertEqual(ev.days["state"].tolist(), ["passed", "passed"])
            # the engine's columns say it on the bar that closed the day
            b = quiet(s.backtest, df, engine=engine).bars
            self.assertEqual((b["eval_event"].tolist(), b["eval_day"].tolist()), ([0, 0, 0, 0, 3], [1, 1, 1, 1, 2]))

    def test_an_evaluation_that_never_starts_has_an_empty_table(self):
        s, df, r = hand([bar(18000, sig=1), bar(18000)], utc(target=500, start="2030-01-01"))
        self.assertEqual((r.evaluation.verdict, len(r.evaluation.days)), ("not started", 0))

    def test_live_and_a_warmup_that_starts_on_the_next_day(self):
        s, df, _ = self.half_day()
        for engine in ENGINES:
            live = s.live(engine=engine)
            steps = [live.update(**r) for r in live_rows(s, df)]
            self.assertEqual([(x.evaluation["state"], x.evaluation["day"]) for x in steps][3:],
                             [("active", 1), ("passed", 2)])  # the state now, and today's day
            live = s.live(engine=engine)
            quiet(live.warmup, df.iloc[:4])
            ev = quiet(live.warmup, df.iloc[4:]).evaluation
            self.assertEqual((ev.verdict, ev.day, str(ev.date), ev.equity, ev.bar),
                             ("passed", 1, "2024-07-03", 50_600.0, None))

    def test_a_failure_on_the_bar_that_closed_a_passed_day(self):
        """With ``on_pass="continue"`` the account goes on; the bar that closes the passed day may buy and fall through
        the drawdown. Its event is then the failure, and the verdict is the first decisive event (design 0037, §13)."""
        times = pd.DatetimeIndex(list(chicago("2024-07-03", 8, 4)) + list(chicago("2024-07-04", 17, 2)))
        rows = [bar(18000, sig=1), bar(18000, c=18030), bar(18030, ex=1), bar(18030, sig=1),
                bar(18030, l=18000, c=18000), bar(18000)]
        rules = AccountRules(on_pass="continue", max_drawdown=MaxDrawdown(2000, trail="none"), **self.RULES)
        for engine in ENGINES:
            s, df, _ = hand(rows, rules, times=times)
            r = quiet(s.backtest, df, engine=engine)
            self.assertEqual(r.bars["eval_event"].tolist(), [0, 0, 0, 0, 3, 0])
            self.assertEqual((r.evaluation.verdict, r.evaluation.day), ("passed", 1))
            self.assertEqual(r.evaluation.days["state"].iat[0], "active")  # it goes on trading
            s, df, _ = hand(rows[:4] + [bar(18030, l=17700, c=17700), bar(17700)], rules, times=times)
            r = quiet(s.backtest, df, engine=engine)
            self.assertEqual(r.bars["eval_event"].iat[4], 2)
            self.assertEqual((r.evaluation.verdict, r.evaluation.day), ("failed", 2))

    def test_random_evaluations_name_the_day_the_engine_closed(self):
        """Random rules on data whose days often lose their last bar: the verdict is the bars' first decisive event, and
        its day the one the engine closed or breached on, on the whole run and in two warmups."""
        def verdict(r):
            decided = r.bars["eval_event"][r.bars["eval_event"].isin([engine_py.EV_DRAWDOWN, engine_py.EV_PASS])]
            if not len(decided):
                return "open" if (r.bars["eval_state"] > 0).any() else "not started"
            return "passed" if decided.iloc[0] == engine_py.EV_PASS else "failed"
        late = passed = failed = split = 0
        for seed in range(N_SINGLE):
            sp, df = corpus_data(seed)
            unit = sp["n"] * sp["pv"] * 15.0
            sp = {**sp, "target": round(unit * 1.5), "daily": None,
                  "dd": None if seed % 2 else round(unit * 12.0)}
            rng = np.random.default_rng(seed)
            last = np.r_[df.index[1:] - df.index[:-1] > pd.Timedelta("1h"), False] | (df.index.hour == 23)
            df = df[~(last & (rng.random(len(df)) < 0.7))]
            s = build(sp, df.index)
            days = passing_days(s, df)
            res = {e: quiet(s.backtest, df, engine=e) for e in ENGINES}
            for engine, r in res.items():
                ev = r.evaluation
                self.assertEqual(ev.verdict, verdict(r), (seed, engine))
                want = next((w for w in days if w[0] == ev.verdict), (ev.verdict, None, None))
                self.assertEqual(ev.day, want[1], (seed, engine))
                if ev.verdict == "passed":
                    self.assertAlmostEqual(ev.equity, want[2], places=6)
                    self.assertEqual(ev.date, ev.days.loc[ev.day, "date"])
            ev = res["python"].evaluation
            if ev.verdict in ("open", "not started"):
                continue
            passed, failed = passed + (ev.verdict == "passed"), failed + (ev.verdict == "failed")
            late += ev._late is not None
            at = df.index.get_loc(ev.bar) + 1  # the second warmup starts right after the deciding day's last bar
            for cut in {at, max(1, at - 30)}:
                live = s.live(engine=ENGINES[-1])
                first = quiet(live.warmup, df.iloc[:cut]).evaluation
                if cut < len(df):
                    res2 = quiet(live.warmup, df.iloc[cut:])
                    second = res2.evaluation
                    self.assertEqual(second.verdict, verdict(res2), seed)
                    if first.verdict == ev.verdict:
                        self.assertEqual(first.day, ev.day, seed)
                    else:
                        self.assertEqual((second.verdict, second.day, second.date), (ev.verdict, ev.day, ev.date), seed)
                        split += 1
        self.assertGreaterEqual(min(passed, failed, split), 10)
        self.assertGreaterEqual(late, 8)


def wide(seed, tight=True):
    """A strategy using the order layer's other features (design 0036's stop and stop-limit entries, expiry,
    fill-bar brackets, trails and breakevens; design 0039's percent costs, a cost series and a timetable; design
    0022's margin and financing; market-on-close; "reverse"), with account rules that bind (``tight``) or never
    do."""
    from weir import Breakeven, by_time, from_entry, lag, stop as stop_entry, stop_limit, trail, where
    rng = np.random.default_rng(90_000 + seed)
    k = seed % 6
    tick = [None, 0.25][seed % 2]
    P = Price if tick is None else Price(tick=tick)
    entry = ["market", "stop", "stop_limit", "market", "stop", "market"][k]
    reverse = entry == "market" and seed % 3 == 0
    fill_bar = bool(rng.integers(2))

    def fn(open: P, high: P, low: P, close: P, sig: Ratio, ex: Bool, lvl: Price) -> Orders:
        kw = {}
        hi = high if tick is None else weir.as_float(high)
        lo = low if tick is None else weir.as_float(low)
        side = where(sig > 0.0, 1.0, -1.0)
        if entry == "stop":
            kw.update(entry_type=stop_entry(where(sig > 0.0, hi + 2.0, lo - 2.0)), expire=2)
        elif entry == "stop_limit":
            lv = where(sig > 0.0, hi + 1.0, lo - 1.0)
            kw.update(entry_type=stop_limit(lv, lv * (1.0 + side * 0.0004)))
        st = [from_entry(-0.002), trail(from_entry(0.003)), lvl, trail(25.0, activate=from_entry(0.001)),
              from_entry(-0.004), None][k]
        if k == 5:
            kw["breakeven"] = Breakeven(from_entry(0.001))
        if k == 2:  # design 0039 phase 2: a cost series (bit 10 before the account's bit 11)
            kw["costs"] = Costs(commission_per_unit=0.62, slippage=(high - low) * 0.02)
        return Orders(entry=sig, exit=ex, stop=st, target=from_entry(0.006) if k in (0, 4) else None,
                      exits_on_fill_bar=fill_bar, when_in_position="reverse" if reverse else "ignore",
                      exit_on_close=(open < lag(close, 1) - 20.0) if reverse or k == 3 else None, **kw)

    costs = (Costs(commission_per_unit=0.62, slippage_pct=0.002, half_spread_pct=0.001) if k in (1, 4)
             else Costs(commission_per_unit=0.62, **({"slippage_ticks": 1} if tick else {"slippage": 0.25})))
    if k == 2:
        costs = None  # in the rules' `Orders(costs=)`
    if k == 0:  # design 0039 phase 2: a timetable, priced at the bar's start (a flat-by close at its end)
        costs = Costs(commission_per_unit=0.62,
                      slippage=by_time([("13:00", "16:00", 0.75)], 0.25, tz="America/Chicago", bar="1h"))
    margin = Margin(0.05, 0.04, liquidation_fee_pct=0.5) if k in (2, 3) else None
    if tight:
        rules = AccountRules(calendar=CME if seed % 2 else "24/7", daily_loss=DailyLoss(600 + 100 * (seed % 4)),
                             max_drawdown=MaxDrawdown(1500, trail=["eod", "intraday", "none"][seed % 3]),
                             max_contracts=3 if seed % 4 == 0 else None, max_trades_per_day=4,
                             flat_by=before_close("2h") if seed % 2 else "22:00", target=1200, min_days=1,
                             on_pass="continue", path=["tradingview", "worst"][seed % 2])
    else:
        rules = AccountRules(calendar=CME if seed % 2 else "24/7", max_contracts=1e9)
    s = Strategy(fn, f"w{seed}", size=MNQ, costs=costs, capital=20_000.0 if margin else 50_000.0, margin=margin,
                 bar="1h", borrow_pct=5.0 if k == 3 else None, account_rules=rules)
    sp, df = corpus_data(next(j for j in range(seed * 7, seed * 7 + 400)
                              if draw(j)["calendar"] == ("cme" if seed % 2 else "24/7")
                              and draw(j)["tick"] == tick))
    return s, df


N_WIDE = int(os.environ.get("WEIR_ACCOUNT_RULES_WIDE", "24"))


class Wide(unittest.TestCase):
    def test_rules_that_never_bind_change_nothing(self):
        """With rules that never bind, every column the strategy without account rules has is bit for bit the
        same, for every feature of the parallel designs."""
        for seed in range(N_WIDE):
            s, df = wide(seed, tight=False)
            plain = Strategy(s.fn, "plain", size=s.size, costs=s.costs, capital=s.capital, margin=s.margin, bar="1h",
                             borrow_pct=s.borrow_pct)
            a, b = quiet(s.backtest, df).bars, quiet(plain.backtest, df).bars
            with self.subTest(seed=seed):
                self.assertTrue(same(a[list(b.columns)].to_numpy(dtype=float), b.to_numpy(dtype=float)))

    def test_guarantees_with_every_feature(self):
        """Tight rules on the same strategies: batch == live, snapshots split mid-run, causality, the trade table,
        ``res.costs()`` and ``res.excursions()``; and every kind of account exit and breach happens."""
        rng = np.random.default_rng(8)
        seen = {"account": 0, "flat_time": 0, "breach": 0, "pass": 0}
        for seed in range(N_WIDE):
            s, df = wide(seed)
            res = quiet(s.backtest, df)
            b = res.bars
            for reason, code in (("account", ACCOUNT), ("flat_time", FLAT)):
                seen[reason] += int(((b["exit_reason"] == code) | (b["exit2_reason"] == code)).sum())
            seen["breach"] += int(b["eval_event"].isin([E.EV_DAILY, E.EV_DRAWDOWN]).sum())
            seen["pass"] += int((b["eval_event"] == E.EV_PASS).sum())
            _, steps = quiet(live_steps, s, df)
            k = int(rng.integers(1, len(df)))
            live = s.live()
            quiet(live.warmup, df.iloc[:k])
            rest = quiet(load_state(s, live.state_bytes()).warmup, df.iloc[k:])
            cut = int(rng.integers(0, len(df)))
            noisy = perturb(df, np.arange(len(df)) > cut, np.random.default_rng(seed), None)
            if s.inputs[0][1].tick is not None:
                noisy = perturb(df, np.arange(len(df)) > cut, np.random.default_rng(seed), 0.25)
            with self.subTest(seed=seed):
                self.assertTrue(same(steps_matrix(s, steps), matrix(res)))
                self.assertTrue(same(matrix(rest), matrix(res)[k:]))
                self.assertTrue(same(matrix(quiet(s.backtest, noisy))[: cut + 1], matrix(res)[: cut + 1]))
                quiet(res.costs)
                quiet(res.excursions, df)
                self.assertEqual(len(res.trades) + (res.open_trade is not None),
                                 int(b["entry_price"].notna().sum()))
        for kind, n in seen.items():
            with self.subTest(kind=kind):
                self.assertGreater(n, 3, seen)


# --- planted bugs (§8.3), each caught, then reverted ---------------------------------------------------
N_BUG = 40


def python_only():
    """The Rust engine turned off: ``engine="auto"`` runs on Python (the planted bugs patch the Python broker)."""
    return mock.patch("weir.engine_rust.available", lambda: False)


def all_failures() -> dict:
    """What the checks find, by check: the reference and the invariants on the corpus's first runs (rebuilt), and
    the hand cases (Python)."""
    with python_only():
        return _all_failures()


def _all_failures() -> dict:
    out = {"reference": [], "invariants": [], "replay": [], "hand": []}
    seeds = list(range(N_BUG)) + list(range(AMBIGUOUS_SEEDS, AMBIGUOUS_SEEDS + 10))
    for seed in seeds:
        sp, df = corpus_data(seed)
        try:
            s = build(sp, df.index)
            res = quiet(s.backtest, df)
            out["reference"] += compare(sp, res, df)[:1]
            out["invariants"] += invariant_failures(sp, res, df)[:1]
            if seed < 12:
                _, steps = quiet(live_steps, s, df)
                out["replay"] += replay_failures(sp, s, df, steps)[:1]
        except Exception as e:  # a broken broker can break the readers: a catch too
            out["reference"].append(f"{type(e).__name__}: {e}")
    for cls in (Hand, MoreHand):
        case = cls()
        case.failureException = AssertionError
        for name in [n for n in dir(cls) if n.startswith("test_")]:
            try:
                getattr(case, name)()
            except Exception as e:
                out["hand"].append(f"{name}: {str(e)[:160]}")
    return {k: v for k, v in out.items() if v}


B = engine_py.Broker
_orig = {n: getattr(B, n) for n in ("_account_event", "_a_level", "_day_of", "_account_roll", "_breach", "_new_day",
                                    "_close_check", "_T", "_close_day", "_flat_close", "_open", "_post_fill",
                                    "_ambiguity", "_account_bar", "_drop_rest", "_reached", "_other_walk",
                                    "_entry_blocked")}


class PlantedBugs(unittest.TestCase):
    def test_the_checks_pass_without_a_bug(self):
        self.assertEqual(all_failures(), {})

    def caught(self, *patches, by=("reference", "hand")):
        import contextlib
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            found = all_failures()
        self.assertTrue(found, "the bug went unnoticed")
        self.assertTrue(set(by) & set(found), f"caught only by {sorted(found)}")

    def test_the_check_at_the_close_instead_of_the_path(self):
        def event(self, side, path, seg, start, hi):
            return None, None, 0.0, nan, []
        self.caught(mock.patch.object(B, "_account_event", event))

    def test_the_level_inactive_on_the_fill_bar(self):
        def bar_(self, path, seg, start, o, h, l, out, w_open, w_bar, u_open, brackets, fill_bar):
            if brackets:
                return _orig["_account_bar"](self, path, seg, start, o, h, l, out, w_open, w_bar, u_open, brackets,
                                             fill_bar)
            state, self.ev_state = self.ev_state, S_WAIT_
            try:
                return _orig["_account_bar"](self, path, seg, start, o, h, l, out, w_open, w_bar, u_open, brackets,
                                             fill_bar)
            finally:
                self.ev_state = state
        self.caught(mock.patch.object(B, "_account_bar", bar_))

    def test_the_level_rounded_with_the_trader(self):
        def level(self, H):
            if self.qty == 0.0 or H != H or not self.tick:
                return _orig["_a_level"](self, H)
            x = self._price(self.avg) + (H - self.cash) / (self.qty * self.pv)
            from weir.ticks import level_to_ticks
            return level_to_ticks(x, self.tick[0], self.tick[1], self.qty < 0.0)
        self.caught(mock.patch.object(B, "_a_level", level))

    def test_the_daily_floor_reset_at_midnight(self):
        def day_of(self, t):
            _orig["_day_of"](self, t)
            day = 86_400_000_000.0
            start = math.floor(t / day) * day
            return start, start + day
        self.caught(mock.patch.object(B, "_day_of", day_of))

    def test_a_late_day_closed_on_the_next_sessions_close(self):
        def roll(self, t):
            if self.ev_state != S_WAIT_ and t == t:
                start, end = _orig["_day_of"](self, t)
                if end != self.day_end and not self.day_closed:
                    self.day_closed = True   # skipped here: as if the next session's close closed it
            _orig["_account_roll"](self, t)
        self.caught(mock.patch.object(B, "_account_roll", roll))

    def test_a_level_above_a_longs_open_discarded(self):
        def event(self, side, path, seg, start, hi):
            got = _orig["_account_event"](self, side, path, seg, start, hi)
            if got[1] and ((got[3] > path[0]) if side > 0 else (got[3] < path[0])):
                return None, None, 0.0, nan, got[4]
            return got
        self.caught(mock.patch.object(B, "_account_event", event))

    def test_a_reversals_new_leg_opened_after_its_closing_leg_breached(self):
        def post_fill(self, raw, exit_fill=True):
            if self.pend != 0.0 and not self._rests():
                return  # the closing leg's check skipped: the new leg opens, and only its own level can act
            _orig["_post_fill"](self, raw, exit_fill)
        self.caught(mock.patch.object(B, "_post_fill", post_fill), by=("reference", "hand", "invariants"))

    def test_a_pending_forced_flatten_cancelled_by_the_day_roll(self):
        def new_day(self, start, end, equity):
            _orig["_new_day"](self, start, end, equity)
            self.force_pend = False
        self.caught(mock.patch.object(B, "_new_day", new_day))

    def test_the_intraday_peak_before_the_adverse_segment(self):
        def event(self, side, path, seg, start, hi):
            if self.a_trail == 2.0 and self.qty != 0.0:
                best = max(path[seg + 1:]) if side > 0 else min(path[seg + 1:])
                peak = self.peak
                self.peak = max(self.peak, self._equity_at(best))
                try:
                    return _orig["_account_event"](self, side, path, seg, start, hi)
                finally:
                    self.peak = peak
            return _orig["_account_event"](self, side, path, seg, start, hi)
        self.caught(mock.patch.object(B, "_account_event", event))

    def test_the_eod_peak_updated_intraday(self):
        def close_check(self, equity):
            if self._armed() and self.a_trail == 1.0:
                self.peak = max(self.peak, equity)
            _orig["_close_check"](self, equity)
        self.caught(mock.patch.object(B, "_close_check", close_check))

    def test_the_lock_ignored(self):
        def T(self, peak=None):
            if self.dd != self.dd:
                return nan
            if self.a_trail == 0.0:
                return self.a_S - self.dd
            return (self.peak if peak is None else peak) - self.dd
        self.caught(mock.patch.object(B, "_T", T))

    def test_the_threshold_allowed_to_fall(self):
        def close_day(self, equity):
            _orig["_close_day"](self, equity)
            if self.a_trail == 1.0:
                self.peak = equity
        self.caught(mock.patch.object(B, "_close_day", close_day), by=("reference", "hand", "invariants"))

    def test_the_target_counted_with_a_position_open(self):
        def close_day(self, equity):
            qty, cash = self.qty, self.cash
            self.qty, self.cash = 0.0, equity
            try:
                _orig["_close_day"](self, equity)
            finally:
                self.qty, self.cash = qty, cash
        self.caught(mock.patch.object(B, "_close_day", close_day))

    def test_a_paused_day_carried_to_the_next_session(self):
        def new_day(self, start, end, equity):
            state = self.ev_state
            _orig["_new_day"](self, start, end, equity)
            if state == S_PAUSED_:
                self.ev_state = state
        self.caught(mock.patch.object(B, "_new_day", new_day))

    def test_resting_entries_kept_after_a_pause(self):
        def breach(self, rule):
            rest = (self.pend, self.pend_limit, self.pend_trigger) if self._rests() else None
            _orig["_breach"](self, rule)
            if rest is not None:
                self.pend, self.pend_limit, self.pend_trigger = rest
        self.caught(mock.patch.object(B, "_breach", breach), by=("hand",))

    def test_worst_choosing_the_order_that_avoids_the_rule(self):
        def ambiguity(self, reached, reached_other):
            amb, _ = _orig["_ambiguity"](self, reached, reached_other)
            return amb, self.worst and amb == 1.0
        self.caught(mock.patch.object(B, "_ambiguity", ambiguity))

    def test_a_missed_breach_reported_as_reached(self):
        def ambiguity(self, reached, reached_other):
            amb, other = _orig["_ambiguity"](self, reached, reached_other)
            return (1.0 if amb == 2.0 else amb), other
        self.caught(mock.patch.object(B, "_ambiguity", ambiguity))

    def test_entries_refused_only_at_the_fill(self):
        """The review's finding: the trade limit and the flat window enforced only at the fill, so the live intents
        list entries the backtest refuses."""
        def blocked(self):
            return not self._armed() or (self.ev_state == PAUSED and not self.day_closed)
        self.caught(mock.patch.object(B, "_entry_blocked", blocked))

    def test_ambiguity_skipped_after_an_intrabar_fill(self):
        """The review's finding: the other order judged only for a position held from the open."""
        def other_walk(bar, walk):
            return _orig["_other_walk"](bar, walk) if walk.start == bar.o else None
        self.caught(mock.patch.object(B, "_other_walk", staticmethod(other_walk)), by=("hand",))

    def test_the_flat_by_flatten_on_the_bar_containing_the_instant(self):
        def flat_close(self, c, t, out):
            if self.qty == 0.0 or t != t or not (t + self.a_bar > self.flat_at):
                return
            if self._close(c, FLAT, out):
                self.a_fill = c
                self._post_fill(c)
        self.caught(mock.patch.object(B, "_flat_close", flat_close), by=("reference", "hand", "invariants"))

    def test_a_reversals_new_leg_counted_as_two_trades(self):
        def open_(self, side, raw, out, *w):
            reversal = self.exits > 0
            _orig["_open"](self, side, raw, out, *w)
            if reversal and self.qty != 0.0:
                self.trades = self.trades + 1.0
        self.caught(mock.patch.object(B, "_open", open_))

    def test_the_contract_cut_after_the_margin_cut(self):
        margin_cut = B._margin_cut

        def contract_cut(self, q):
            return q  # the cut moves below, after margin's

        def margin_after(self, q, px, out):
            return _orig_contract(self, margin_cut(self, q, px, out))
        _orig_contract = B._contract_cut
        self.caught(mock.patch.object(B, "_contract_cut", contract_cut),
                    mock.patch.object(B, "_margin_cut", margin_after), by=("hand",))

    def test_a_breach_by_a_stop_at_the_level_not_recorded(self):
        def post_fill(self, raw, exit_fill=True):
            if self.exits and self.qty == 0.0:
                return
            _orig["_post_fill"](self, raw, exit_fill)
        self.caught(mock.patch.object(B, "_post_fill", post_fill))

    def test_the_paused_limit_firing_again(self):
        """LUC-140's own bug, found by the corpus: a paused day's daily limit checked again at each close."""
        def reached(self, equity, exit_fill=False):
            state, self.ev_state = self.ev_state, S_ACTIVE_ if self.ev_state == S_PAUSED_ else self.ev_state
            try:
                return _orig["_reached"](self, equity, exit_fill)
            finally:
                self.ev_state = state
        self.caught(mock.patch.object(B, "_reached", reached))


S_WAIT_, S_ACTIVE_, S_PAUSED_ = E.S_WAIT, E.S_ACTIVE, E.S_PAUSED


if __name__ == "__main__":
    unittest.main()
