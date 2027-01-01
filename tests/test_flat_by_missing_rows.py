"""``AccountRules(flat_by=)`` when a day's last rows are missing (design 0037, §3.2 step 0 and D6).

A position is closed at the last bar that ends by the flat-by time. If the data has no row there, nobody knows it until
the next row comes. When that row is the first of a new day, the position is closed at its open (reason ``flat_time``,
``flat_gap`` 1, W0962). Before the fix the new day's flat-by time replaced the old day's before it was checked, and the
position was held until the new day's.

- Hand cases: a weekend, several days, an early close the calendar doesn't know, a first row without prices, a futures
  night session, waiting entries, reversals and exits, the trade limit, the daily loss on the same row, the pass, a
  roll in the gap.
- Live: what is listed before the gap, and a restart in it.
- ``reference``: a slow model written from the design, against random data full of gaps, on both engines, live, and
  through snapshots at every row.
- Data without such a gap keeps every bit.
"""

import math
import os
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
import weir.futures as wf  # noqa: E402
from lost_ids import besides_ids  # noqa: E402
from test_futures import CME, nq, table, us  # noqa: E402
from weir import Bool, Calendar, Costs, Orders, Price, Ratio, contracts, engine_py, load_state, strategy, where  # noqa: E402
from weir.account_rules import AccountRules, DailyLoss, MaxDrawdown, before_close  # noqa: E402
from weir.orders import Strategy  # noqa: E402

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
NYT, CHI = "America/New_York", "America/Chicago"
NY = Calendar.session(NYT, "09:30", "16:00", holidays=["2024-03-29"], early_closes={"2024-03-20": "13:00"},
                      start="2024-01-01", end="2024-12-31", name="NY")
HALF = pd.Timedelta("30min")
HALF_US = 1_800_000_000
EXIT, REVERSE, ACCOUNT, FLAT = engine_py.EXIT, engine_py.REVERSE, engine_py.ACCOUNT_EXIT, engine_py.FLAT_TIME
nan = math.nan


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def day(date, first="09:30", last="15:30", tz=NYT):
    return pd.date_range(f"{date} {first}", f"{date} {last}", freq=HALF, tz=tz)


def program(rules, policy="ignore", n=1.0, pv=2.0, costs=None, bar="30min", **kw):
    def fn(open: Price, high: Price, low: Price, close: Price, sig: Ratio, ex: Bool) -> Orders:
        return Orders(entry=sig, exit=ex, when_in_position=policy, **kw)
    return Strategy(fn, "gap", size=contracts(n, point_value=pv), capital=50_000.0, bar=bar, account_rules=rules,
                    costs=costs or Costs())


def frame(times, prices=None, sig=(), ex=()):
    """Flat bars at 100, 101, ... (or ``prices``); ``sig``: {row: +1/-1}; ``ex``: the rows that ask for an exit."""
    p = np.arange(100.0, 100.0 + len(times)) if prices is None else np.asarray(prices, dtype=float)
    df = pd.DataFrame({k: p for k in ("open", "high", "low", "close")}, index=times)
    df["sig"], df["ex"] = 0.0, False
    for i, v in dict(sig).items():
        df.iloc[i, 4] = v
    for i in ex:
        df.iloc[i, 5] = True
    return df


def matrix(res):
    return res.bars[list(res.strategy.bar_columns)].to_numpy(dtype=float)


def rows_of(df):
    return [dict({k: r[k] for k in ("open", "high", "low", "close", "sig", "ex")}, _t=t)
            for t, r in zip(df.index, df.to_dict("records"))]


def live_values(s, df, restore=False):
    """The live outputs; with ``restore`` the state is saved and loaded before every row, on the engines in turn."""
    live, out = s.live(engine=ENGINES[-1]), []
    for i, r in enumerate(rows_of(df)):
        if restore:
            live = load_state(s, live.state_bytes(), engine=ENGINES[i % len(ENGINES)])
        step = quiet(live.update, **r)
        out.append([step.values[k] for k in s.bar_columns])
    return np.array(out, dtype=float)


class Case(unittest.TestCase):
    def run_it(self, s, df):
        """The backtest, the same on both engines, live, and restored at every row."""
        runs = [quiet(s.backtest, df, engine=e) for e in ENGINES]
        want = matrix(runs[0])
        for got in [matrix(r) for r in runs[1:]] + [live_values(s, df), live_values(s, df, restore=True)]:
            np.testing.assert_array_equal(got, want)
        return runs[0]

    def exits(self, res):
        return [(int(r.exit_bar), r.exit_price, r.reason) for r in res.trades.itertuples()]

    def gaps(self, res):
        return np.flatnonzero(res.bars["flat_gap"].to_numpy()).tolist()


LONG_WEEKEND = day("2024-03-08", last="14:30").append(day("2024-03-11"))  # Friday's last row is 14:30; Monday is row 11
RULES = AccountRules(calendar=NY, flat_by="15:30")


class Hand(Case):
    def test_a_weekend(self):
        """The reported case: long on Friday, no row after 14:30. Closed at Monday's open, and counted."""
        for rules in (RULES, AccountRules(calendar=NY, flat_by=before_close("30min"))):
            s = program(rules)
            df = frame(LONG_WEEKEND, sig={2: 1})
            res = self.run_it(s, df)
            self.assertEqual(self.exits(res), [(11, 111.0, "flat_time")])
            self.assertEqual(self.gaps(res), [11])
            self.assertEqual(res.evaluation.days["flat_time"].tolist(), [0, 1])
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                s.backtest(df)
            said = [str(x.message) for x in w if str(x.message).startswith("W0962")]
            self.assertEqual(len(said), 1)
            self.assertNotIn("reversal", said[0])

    def test_the_last_row_that_can_still_be_followed_in_time(self):
        """With a 14:30 row, a 15:00 row could still follow. With the 15:00 row there, nothing is late."""
        df = frame(day("2024-03-08", last="15:00").append(day("2024-03-11")), sig={2: 1})
        res = self.run_it(program(RULES), df)
        self.assertEqual((self.exits(res), self.gaps(res)), ([(11, 111.0, "flat_time")], []))
        self.assertEqual(res.trades["exit_time"].iloc[0], pd.Timestamp("2024-03-08 15:00", tz=NYT))

    def test_several_days(self):
        """Missing days between: closed once, at the first row there is."""
        df = frame(day("2024-03-08", last="12:00").append(day("2024-03-14", first="11:00")), sig={2: 1})
        res = self.run_it(program(RULES), df)
        self.assertEqual((self.exits(res), self.gaps(res)), ([(6, 106.0, "flat_time")], [6]))
        self.assertEqual(res.bars["eval_day"].tolist()[5:7], [1.0, 2.0])

    def test_an_early_close_the_calendar_does_not_know(self):
        """The market shut at 13:00, and the calendar says 16:00."""
        df = frame(day("2024-03-07", last="12:30").append(day("2024-03-08")), sig={2: 1})
        res = self.run_it(program(RULES), df)
        self.assertEqual((self.exits(res), self.gaps(res)), ([(7, 107.0, "flat_time")], [7]))

    def test_an_early_close_the_calendar_knows(self):
        """13:00 on 20 March: closed at the 12:30 row, nothing late."""
        df = frame(day("2024-03-20", last="12:30").append(day("2024-03-21")), sig={2: 1})
        res = self.run_it(program(AccountRules(calendar=NY, flat_by=before_close("30min"))), df)
        self.assertEqual((self.exits(res), self.gaps(res)), ([(5, 105.0, "flat_time")], []))

    def test_rows_without_prices(self):
        """Rows without prices are like missing ones: nothing can be sold on them. The first row with prices closes it,
        whether they end the old day or start the new one."""
        times = day("2024-03-08").append(day("2024-03-11"))
        for blank in (range(11, 13), range(11, 15), range(13, 15)):
            p = np.arange(100.0, 126.0)
            p[list(blank)] = nan
            res = self.run_it(program(RULES), frame(times, p, sig={2: 1}))
            late = 13 not in blank and 14 not in blank or 11 in blank
            if late:
                at = blank[-1] + 1
                self.assertEqual((self.exits(res), self.gaps(res)), ([(at, 100.0 + at, "flat_time")], [at]))
            else:
                self.assertEqual((self.exits(res), self.gaps(res)), ([(11, 111.0, "flat_time")], []))

    def test_a_night_session(self):
        """CME: the trading day changes at 17:00 Chicago time. The position is closed at that evening's first open."""
        rules = AccountRules(calendar=CME, flat_by="15:10")
        times = pd.DatetimeIndex(["2026-12-08 10:00", "2026-12-08 11:00", "2026-12-08 12:00", "2026-12-08 17:00",
                                  "2026-12-08 18:00", "2026-12-08 23:00", "2026-12-09 09:00"], tz=CHI)
        res = self.run_it(program(rules, bar="1h"), frame(times, sig={0: 1}))
        self.assertEqual((self.exits(res), self.gaps(res)), ([(3, 103.0, "flat_time")], [3]))

    def test_a_row_between_sessions_belongs_to_the_next_day(self):
        """A 17:00 row on Friday is Monday's by the calendar: the position is closed there."""
        times = day("2024-03-08", last="14:30").append(day("2024-03-08", first="17:00", last="17:00"))
        res = self.run_it(program(RULES), frame(times.append(day("2024-03-11")), sig={2: 1}))
        self.assertEqual((self.exits(res), self.gaps(res)), ([(11, 111.0, "flat_time")], [11]))

    def test_an_entry_waiting_over_the_gap(self):
        """An entry asked for at Friday's last close still fills at Monday's open: it is Monday's trade."""
        res = self.run_it(program(RULES), frame(LONG_WEEKEND, sig={10: 1}))
        self.assertEqual(res.trades["entry_bar"].tolist(), [11])
        self.assertEqual((self.exits(res), self.gaps(res)), ([(22, 122.0, "flat_time")], []))

    def test_a_reversal_waiting_over_the_gap(self):
        """It closes the old position at that open itself, and keeps its reason; the bar is counted as late."""
        res = self.run_it(program(RULES, "reverse"), frame(LONG_WEEKEND, sig={2: 1, 10: -1}))
        self.assertEqual(self.exits(res), [(11, 111.0, "reverse"), (22, 122.0, "flat_time")])
        self.assertEqual((res.trades["side"].tolist(), self.gaps(res)), ([1, -1], [11]))

    def test_an_exit_waiting_over_the_gap(self):
        """It would have filled at the same open; the reason is now the rule, as on a late row of the same day."""
        res = self.run_it(program(RULES), frame(LONG_WEEKEND, sig={2: 1}, ex=[10]))
        self.assertEqual((self.exits(res), self.gaps(res)), ([(11, 111.0, "flat_time")], [11]))

    def test_the_warning_names_a_reversal(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            program(RULES, "reverse").backtest(frame(LONG_WEEKEND, sig={2: 1, 10: -1}))
        said, = [str(x.message) for x in w if str(x.message).startswith("W0962")]
        self.assertTrue(said.endswith(". On 1 of them a waiting reversal closed the position itself, at that same open"))

    def test_a_refused_reversal_over_the_gap(self):
        """Monday starts at 15:30, in its own flat window: the rule closes the position and the reversal is refused."""
        times = day("2024-03-08", last="14:30").append(day("2024-03-11", first="15:30"))
        res = self.run_it(program(RULES, "reverse"), frame(times, sig={2: 1, 10: -1}))
        self.assertEqual((self.exits(res), self.gaps(res)), ([(11, 111.0, "flat_time")], [11]))
        self.assertEqual((res.bars["position"].iat[-1], res.bars["rule_refused"].iat[11]), (0.0, 1.0))

    def test_a_resting_entry_over_the_gap(self):
        """A limit rests while a position is held and fills from the bar after it closes, as after any other exit. A
        limit waiting without a position fills at Monday's open."""
        def fn(open: Price, high: Price, low: Price, close: Price, sig: Ratio, ex: Bool) -> Orders:
            return Orders(entry=sig, exit=ex, entry_type=weir.limit(close + 50.0))
        s = Strategy(fn, "rests", size=contracts(1), capital=50_000.0, bar="30min", account_rules=RULES)
        res = self.run_it(s, frame(LONG_WEEKEND, sig={2: 1, 6: 1}))
        self.assertEqual(res.trades["entry_bar"].tolist(), [3, 12])
        self.assertEqual(self.exits(res), [(11, 111.0, "flat_time"), (22, 122.0, "flat_time")])
        self.assertEqual((self.gaps(res), res.bars["rule_refused"].iat[11]), ([11], 1.0))
        res = self.run_it(s, frame(LONG_WEEKEND, sig={10: 1}))
        self.assertEqual((res.trades["entry_bar"].tolist(), self.gaps(res)), ([11], []))

    def test_the_trade_limit(self):
        """Closing late is not one of the new day's entries."""
        rules = AccountRules(calendar=NY, flat_by="15:30", max_trades_per_day=1)
        res = self.run_it(program(rules), frame(LONG_WEEKEND, sig={2: 1, 12: 1, 15: 1}))
        self.assertEqual(res.trades["entry_bar"].tolist(), [3, 13])
        self.assertEqual(res.bars["trades_left"].tolist()[11:14], [1.0, 1.0, 0.0])

    def test_the_daily_loss_on_the_same_row(self):
        """Monday opens 600 lower on a 500 limit: the position is sold once, and Monday, whose loss
        counts from Friday's last close, is paused, so the waiting short doesn't open."""
        p = np.full(24, 1000.0)
        p[11:] = 700.0
        rules = AccountRules(calendar=NY, flat_by="15:30", daily_loss=DailyLoss(500))
        res = self.run_it(program(rules, "reverse"), frame(LONG_WEEKEND, p, sig={2: 1, 10: -1}))
        self.assertEqual((self.exits(res), self.gaps(res)), ([(11, 700.0, "reverse")], [11]))
        self.assertEqual(res.bars["eval_state"].tolist()[10:12], [1.0, 2.0])
        self.assertEqual(res.bars["eval_event"].iat[11], engine_py.EV_DAILY)

    def test_the_drawdown_on_the_same_row(self):
        p = np.full(24, 1000.0)
        p[11:] = 700.0
        rules = AccountRules(calendar=NY, flat_by="15:30", max_drawdown=MaxDrawdown(500))
        res = self.run_it(program(rules), frame(LONG_WEEKEND, p, sig={2: 1}))
        self.assertEqual(self.exits(res), [(11, 700.0, "flat_time")])
        self.assertEqual((res.evaluation.verdict, res.evaluation.bar), ("failed", LONG_WEEKEND[11]))

    def test_the_pass(self):
        """The profit is made on Friday, with the position still open at its last row: Friday can't pass. Monday can,
        at its close, and then the account stops or goes on."""
        p = np.r_[np.full(5, 1000.0), np.full(19, 2000.0)]
        for on_pass, state in (("stop", 4.0), ("continue", 1.0)):
            rules = AccountRules(calendar=NY, flat_by="15:30", target=1000, on_pass=on_pass)
            res = self.run_it(program(rules), frame(LONG_WEEKEND, p, sig={2: 1}))
            self.assertEqual((res.evaluation.verdict, res.evaluation.day), ("passed", 2))
            self.assertEqual(res.bars["eval_state"].iat[-1], state)

    def test_after_a_pass_that_goes_on(self):
        rules = AccountRules(calendar=NY, flat_by="15:30", target=1, on_pass="continue")
        times = day("2024-03-07").append(LONG_WEEKEND)
        res = self.run_it(program(rules), frame(times, sig={2: 1, 15: 1}))
        self.assertEqual((res.evaluation.day, self.gaps(res)), (1, [24]))
        self.assertEqual(self.exits(res)[1], (24, 124.0, "flat_time"))

    def test_without_flat_by_nothing_is_closed(self):
        res = self.run_it(program(AccountRules(calendar=NY, max_contracts=5)), frame(LONG_WEEKEND, sig={2: 1}))
        self.assertEqual((len(res.trades), self.gaps(res), res.bars["position"].iat[-1]), (0, [], 1.0))


class Live(Case):
    def test_before_the_gap_and_after_a_restart_in_it(self):
        """Nobody can know at 14:30 that the rows will be missing: no order to close is listed. The next row reports
        the close at its open, also after a restart in the gap, on either engine."""
        s, df = program(RULES, stop=weir.from_entry(-0.5)), frame(LONG_WEEKEND, sig={2: 1})
        for first in ENGINES:
            for second in ENGINES:
                live = s.live(engine=first)
                rows = rows_of(df)
                for r in rows[:11]:
                    step = quiet(live.update, **r)
                self.assertEqual([x["reason"] for x in step.intents], ["stop"])
                self.assertEqual(step.on_close, [])
                self.assertEqual(step.evaluation["flat_at"], pd.Timestamp("2024-03-08 15:30", tz=NYT))
                live = load_state(s, live.state_bytes(), engine=second)
                step = quiet(live.update, **rows[11])
                self.assertEqual([(f["kind"], f["price"]) for f in step.expected_fills], [("flat_time", 111.0)])
                self.assertEqual((step.on_close, step.intents, step.values["flat_gap"]), ([], [], 1.0))
                self.assertEqual(step.evaluation["flat_at"], pd.Timestamp("2024-03-11 15:30", tz=NYT))


    def closing(self, rows, blank, sig, policy="ignore", state=False):
        """The intents after each row of ``rows`` (bars; ``blank``: those without prices), one list per engine."""
        p = np.arange(100.0, 100.0 + len(rows))
        p[list(blank)] = nan
        s, df = program(RULES, policy, stop=weir.from_entry(-0.5)), frame(rows, p, sig=sig)
        out = []
        for engine in ENGINES:
            live, got = s.live(engine=engine), []
            for r in rows_of(df):
                if state:
                    live = load_state(s, live.state_bytes(), engine=engine)
                got.append(besides_ids(quiet(live.update, **r).intents))
            out.append(got)
        self.assertTrue(all(x == out[0] for x in out))
        return out[0]

    def test_rows_without_prices_list_the_close(self):
        """Once a row without prices is so late that the next bar ends past the flat-by time, the close at the next
        open is certain: it is the one order listed, also from a restored state."""
        sell = [{"type": "market", "side": -1, "qty": 1.0, "reason": "flat_time"}]
        two = day("2024-03-08").append(day("2024-03-11"))
        for state in (False, True):
            got = self.closing(two, range(10, 15), {2: 1}, state=state)  # 14:30 to 15:30, then two rows of Monday
            self.assertEqual([x["reason"] for x in got[9]], ["stop"])
            self.assertEqual([x["reason"] for x in got[10]], ["stop"])   # 14:30: a bar at 15:00 would end in time
            self.assertEqual(got[11:15], [sell] * 4)
            self.assertEqual(got[15], [])                                # closed at that row's open
            # Monday's first row has no prices, and Friday's last ones are absent
            got = self.closing(LONG_WEEKEND, [11], {2: 1}, state=state)
            self.assertEqual((got[10][0]["reason"], got[11], got[12]), ("stop", sell, []))

    def test_a_waiting_reversal_is_the_order(self):
        """It closes the position itself. While the rules refuse it, the close is listed alone; after the
        day's last row the next one is a new day's, and the reversal is the order again."""
        got = self.closing(LONG_WEEKEND, [11], {2: 1, 10: -1}, "reverse")
        self.assertEqual(got[11], [{"type": "market", "side": -1, "reason": "entry"}])
        got = self.closing(day("2024-03-08"), [11, 12], {2: 1, 10: -1}, "reverse")
        self.assertEqual([[x["reason"] for x in o] for o in got[10:13]], [["entry"], ["flat_time"], ["entry"]])

    def test_a_paper_run_sends_the_order_it_fills(self):
        """The close has the id of the order listed on the row without prices, and the run replays."""
        import csv
        import glob
        import tempfile
        from weir.run import CsvBars, Runner, replay
        times = day("2024-03-08").append(day("2024-03-11"))
        p = np.arange(100.0, 100.0 + len(times))
        p[10:15] = nan
        s, df = program(RULES), frame(times, p, sig={2: 1})
        with tempfile.TemporaryDirectory() as d:
            run = os.path.join(d, "run")
            quiet(lambda: Runner(s, bars=CsvBars(df.reset_index(names="t")), run_dir=run).until_end())
            quiet(replay, run, s)
            steps = []
            for path in sorted(glob.glob(os.path.join(run, "**", "steps", "*.csv"), recursive=True)):
                with open(path) as f:
                    steps += list(csv.DictReader(x for x in f if not x.startswith("#")))
        listed = [r for r in steps if r["kind"] == "order" and r["reason"] == "flat_time"]
        filled = [r for r in steps if r["kind"] == "fill" and r["reason"] == "flat_time"]
        self.assertEqual((len(listed), len(filled), filled[0]["type"]), (4, 1, "market"))
        self.assertEqual(listed[-1]["id"], filled[0]["id"])


# --- a futures roll in the gap ---------------------------------------------------------------------------------------
ROLL_TIMES = ["2026-12-10 05:30", "2026-12-10 06:30", "2026-12-10 07:30", "2026-12-10 17:00", "2026-12-10 18:00",
              "2026-12-10 19:00"]  # Z26's roll is decided on the 07:30 row; the next row is the next day's first


class Roll(unittest.TestCase):
    def run_it(self, turn, whole):
        """Long Z26. No row from 08:30 to 17:00, and at 17:00 H27 has all its prices, or only its open."""
        @strategy(futures=nq(), size=contracts(1), capital=1_000_000, bar="1h",
                  account_rules=AccountRules(calendar=CME, flat_by="15:10"))
        def s(open: Price(tick=0.25), high: Price(tick=0.25), low: Price(tick=0.25),
              close: Price(tick=0.25)) -> Orders:
            return Orders(entry=where(close == 20000.0, 1.0, where(close == 21000.0, -1.0 if turn else 0.0, 0.0)),
                          when_in_position="reverse")
        old, new = [20000.0, 20500.0, 21000.0, 21100.0, 21100.0, 21100.0], [20200.0, 20700.0, 21210.0, 21310.0, 21320.0, 21320.0]
        raw = []
        for i, hhmm in enumerate(ROLL_TIMES):
            t = pd.Timestamp(us(hhmm), unit="us", tz="UTC")
            raw.append((t, "NQZ26", *[old[i]] * 4, 10.0))
            raw.append((t, "NQH27", new[i], *([new[i]] * 3 if whole or i != 3 else [nan] * 3), 10.0))
        tb = table()
        ch = wf.Chain(pd.DataFrame(raw, columns=["t", "contract", "open", "high", "low", "close", "volume"]), tb)
        runs = [quiet(s.backtest, ch, engine=e) for e in ENGINES]
        for restore in (False, True):
            live, got = s.live(contracts=tb, engine=ENGINES[-1]), []
            for i in range(len(ch)):
                if restore:
                    live = load_state(s, live.state_bytes(), contracts=tb, engine=ENGINES[i % len(ENGINES)])
                bars = {ch.contracts[int(ch.k[j])]: {c: float(ch.values[c][j]) for c in wf.RAW}
                        for j in range(ch.starts[i], ch.starts[i + 1])}
                step = quiet(live.update, float(ch.times[i]), bars=bars)
                got.append([step.values[k] for k in s.bar_columns])
            np.testing.assert_array_equal(np.array(got, dtype=float), matrix(runs[0]))
        for r in runs[1:]:
            np.testing.assert_array_equal(matrix(r), matrix(runs[0]))
        return runs[0].bars

    def test_the_position_is_closed_in_the_old_contract(self):
        b = self.run_it(False, True)
        self.assertEqual((b["exit_reason"].iat[3], b["exit_price"].iat[3], b["flat_gap"].iat[3]), (FLAT, 21100.0, 1.0))
        self.assertTrue(b["roll_new_price"].isna().all())
        self.assertEqual(b["position"].tolist(), [0, 1, 1, 0, 0, 0])

    def test_a_reversal(self):
        """Closed in the old contract, and the new position opens in the new one."""
        b = self.run_it(True, True)
        self.assertEqual((b["exit_reason"].iat[3], b["exit_price"].iat[3], b["flat_gap"].iat[3]), (REVERSE, 21100.0, 1.0))
        self.assertEqual((b["entry_price"].iat[3], b["position"].tolist()), (21310.0, [0, 1, 1, -1, -1, -1]))

    def test_a_roll_on_a_row_without_all_its_prices(self):
        """The position rolls there, and is closed on the next row, the new day's first with all its prices."""
        b = self.run_it(False, False)
        self.assertEqual(b["position"].tolist(), [0, 1, 1, 1, 0, 0])
        self.assertEqual((b["exit_reason"].iat[4], b["exit_price"].iat[4], b["flat_gap"].iat[4]), (FLAT, 21320.0, 1.0))

    def test_a_reversal_on_a_row_without_all_its_prices(self):
        """The position opened there is the new day's own: it is kept until that day's flat-by time."""
        b = self.run_it(True, False)
        self.assertEqual((b["exit_reason"].iat[3], b["flat_gap"].iat[3]), (REVERSE, 1.0))
        self.assertEqual((b["position"].tolist(), b["flat_gap"].sum()), ([0, 1, 1, -1, -1, -1], 1.0))
        self.assertEqual(b["flat_at"].iat[3], us("2026-12-11 15:10"))


    def test_an_expiry_in_the_gap(self):
        """The contract's last trade is 18 December. With a bar of it after the gap, the position is closed there by the
        flat-by rule. Without one it expired in the gap: closed at its last close, reason ``expiry``, not in
        ``flat_gap``."""
        tb = table()
        alone = tb[tb["contract"].isin(["NQU26", "NQZ26"])].reset_index(drop=True)

        @strategy(futures=nq(), size=contracts(1), capital=1_000_000, bar="1h",
                  account_rules=AccountRules(calendar=CME, flat_by="15:10"))
        def s(open: Price(tick=0.25), high: Price(tick=0.25), low: Price(tick=0.25),
              close: Price(tick=0.25)) -> Orders:
            return Orders(entry=where(close == 20000.0, 1.0, 0.0))
        for last, contracts_, want in (("2026-12-18 07:30", alone, (FLAT, 20030.0, 1.0)),
                                       ("2026-12-20 17:00", tb, (engine_py.EXPIRY, 20020.0, 0.0))):
            raw = []
            for i, hhmm in enumerate(["2026-12-17 10:00", "2026-12-17 11:00", "2026-12-17 12:00", last]):
                t, p = pd.Timestamp(us(hhmm), unit="us", tz="UTC"), 20000.0 + 10 * i
                if i < 3 or contracts_ is alone:
                    raw.append((t, "NQZ26", p, p, p, p, 10.0))
                if contracts_ is tb:  # H27 has closes but no open until the last row, so the roll keeps waiting
                    raw.append((t, "NQH27", *([nan] * 3 if i < 3 else [p] * 3), p, 10.0))
            ch = wf.Chain(pd.DataFrame(raw, columns=["t", "contract", "open", "high", "low", "close", "volume"]),
                          contracts_)
            for e in ENGINES:
                b = quiet(s.backtest, ch, engine=e).bars
                self.assertEqual(b["position"].tolist(), [0, 1, 1, 0])
                self.assertEqual((b["exit_reason"].iat[3], b["exit_price"].iat[3], b["flat_gap"].iat[3]), want)


# --- the reference: the rules one by one, from the design ----------------------------------------------------------
def sessions():
    """(open, close, flat-by "15:30", flat-by 45 minutes before the close) of every NY session, in µs."""
    out = []
    for d in pd.bdate_range("2024-02-01", "2024-08-30"):
        date = f"{d:%Y-%m-%d}"
        if date == "2024-03-29":
            continue
        at = lambda hhmm: int(pd.Timestamp(f"{date} {hhmm}", tz=NYT).value // 1000)  # noqa: E731
        end = at("13:00" if date == "2024-03-20" else "16:00")
        out.append((at("09:30"), end, min(at("15:30"), end), end - 45 * 60_000_000))
    return out


SESSIONS = sessions()


def reference(sp, df):
    """The account, row by row. Prices are whole and a point is worth a power of two, so floats are exact."""
    n, pv = sp["n"], 2.0
    cash, qty, avg = 50_000.0, 0.0, nan
    want, leave = 0, False                       # the entry and the exit waiting for the next open
    state, today, number, trades = "active", None, 0, 0
    closed = fills_today = pending_breach = passed = False
    day_start = last_eq = 50_000.0
    trading_days, last_t = 0, None
    rows = []
    for t, o, h, l, c, sig, ex in zip(df.index.as_unit("us").asi8.tolist(), df["open"], df["high"], df["low"],
                                      df["close"], df["sig"], df["ex"]):
        row = {"position": qty, "cash": cash, "entry": nan, "exits": [], "gap": 0.0}
        rows.append(row)
        if math.isnan(o):                        # nothing happens but the time passes
            last_t = t
            row.update(state=state, day=number)
            continue
        worth = lambda p: cash + (qty * pv * (p - avg) if qty else 0.0)  # noqa: E731

        def armed():
            return state in ("active", "paused")

        def breach_at(eq):
            nonlocal state, want, leave
            if sp["dd"] and armed() and eq <= 50_000.0 - sp["dd"]:
                state, want, leave = "failed", 0, False
                return True
            if sp["daily"] and state == "active" and eq <= day_start - sp["daily"]:
                state, want, leave = "paused", 0, False
                return True
            return False

        def fill():
            nonlocal fills_today, trading_days
            if not fills_today:
                fills_today, trading_days = True, trading_days + 1

        def close(p, why):
            nonlocal cash, qty
            cash, qty = cash + qty * pv * (p - avg), 0.0
            row["exits"].append((p, why))
            fill()
            breach_at(cash)

        def end_day(eq):
            nonlocal closed, state, passed, want, leave
            closed = True
            if sp["target"] and armed() and qty == 0.0 and cash - 50_000.0 >= sp["target"] and trading_days >= 1:
                passed = True
                if sp["on_pass"] == "stop":
                    state, want, leave = "passed", 0, False

        # what the last row could tell: whether an entry may fill on this one
        blocked = False
        if today is not None:
            _, end, flat = today
            if not armed():
                blocked = True
            elif not (closed or last_t + HALF_US >= end):
                blocked = (state == "paused" or (sp["trades"] and trades >= sp["trades"])
                           or last_t + 2 * HALF_US > flat)
        # the day of this row, and a position that is still there from another day
        s = next(x for x in SESSIONS if t < x[1])
        now = (s[0], s[1], {None: math.inf, "15:30": s[2], "45min": s[3]}[sp["flat_by"]])
        late = False
        if now != today:
            if today is not None:
                if not closed:
                    end_day(last_eq)
                late = qty != 0.0 and sp["flat_by"] is not None
            today, number, trades, closed, fills_today, day_start = now, number + 1, 0, False, False, last_eq
            if state == "paused":
                state = "active"
        flat = now[2]
        # the open
        if qty and pending_breach:
            leave = False
            close(o, ACCOUNT)
        elif late and want and not blocked and state == "active" and not t + HALF_US > flat:
            row["gap"] = 1.0                     # the waiting reversal closes it at this open
        elif qty and (late or t + HALF_US > flat):
            leave, row["gap"] = False, 1.0
            close(o, FLAT)
        pending_breach = False
        opened = False
        if want:
            if qty:
                close(o, REVERSE)
            if want and not blocked and state == "active" and not t + HALF_US > flat and not (
                    sp["trades"] and trades >= sp["trades"]):
                qty, avg, trades = want * n, o, trades + 1
                row["entry"] = o
                fill()
                opened = True
            want = 0
        elif leave and qty:
            close(o, EXIT)
        leave = False
        # inside the bar: the price at which the account meets the nearer limit
        if qty and armed():
            limits = [50_000.0 - sp["dd"]] if sp["dd"] else []
            if sp["daily"] and state == "active":
                limits.append(day_start - sp["daily"])
            if limits:
                level = avg + (max(limits) - cash) / (qty * pv)
                side = 1.0 if qty > 0 else -1.0
                worst = l if side > 0 else h
                if side * worst <= side * level:
                    p = o if side * o <= side * level else level
                    close(p, ACCOUNT)
        # the close
        if qty and t + 2 * HALF_US > flat:
            leave = False
            close(c, FLAT)
        if breach_at(worth(c)):
            pending_breach = qty != 0.0
        if not closed and t + HALF_US >= now[1]:
            end_day(worth(c))
        last_eq, last_t = worth(c), t
        # the orders for the next row
        if sig:
            side, held = np.sign(sig), np.sign(qty)
            if (held == 0 or (sp["policy"] == "reverse" and held != side)) and armed():
                refused = not (closed or t + HALF_US >= now[1]) and (
                    state == "paused" or (sp["trades"] and trades >= sp["trades"]) or t + 2 * HALF_US > flat)
                if not refused:
                    want = int(side)
                elif held:
                    leave = True
        if ex and qty and not want:
            leave = True
        row.update(position=qty, cash=cash, state=state, day=number, opened=opened)
    return rows


STATES = {1.0: "active", 2.0: "paused", 3.0: "failed", 4.0: "passed"}


def random_case(seed):
    """Half-hour bars on NY's days: ends and starts of days missing or without prices, whole days gone, a few rows
    missing inside a day, and a few after hours."""
    rng = np.random.default_rng(91_000 + seed)
    pick = lambda xs: xs[int(rng.integers(len(xs)))]  # noqa: E731
    sp = {"n": float(pick([1, 2, 4])), "policy": pick(["ignore", "reverse"]),
          "flat_by": pick(["15:30", "45min", "15:30", None]), "trades": pick([None, None, 1, 3]),
          "daily": pick([None, 200.0, 600.0]), "dd": pick([None, 1500.0, 3000.0]),
          "target": pick([None, None, 800.0]), "on_pass": pick(["stop", "continue"])}
    if not any((sp["flat_by"], sp["trades"], sp["daily"], sp["dd"], sp["target"])):
        sp["trades"] = 3
    times, blank = [], []
    k0 = int(rng.integers(5, 40))
    for start, end, *_ in SESSIONS[k0:k0 + 22]:
        if times and rng.random() < 0.1:
            continue
        rows = list(range(start, end, HALF_US))
        lost = rng.random(len(rows)) < 0.04
        if rng.random() < 0.5:                   # the day's end
            lost[len(rows) - int(rng.integers(1, 7)):] = True
        if rng.random() < 0.25:                  # its start
            lost[:int(rng.integers(1, 4))] = True
        as_blank = rng.random() < 0.3
        if rng.random() < 0.1:
            rows, lost = rows + [end + 2 * HALF_US], np.r_[lost, False]
        for t, gone in zip(rows, lost):
            if not gone or as_blank or not times:
                times.append(t)
                blank.append(bool(gone) and len(times) > 1)
    T = len(times)
    c = 5_000.0 + np.cumsum(np.round(rng.normal(0.0, 12.0, T)))
    o = np.r_[c[0], c[:-1]] + np.round(rng.normal(0.0, 40.0, T)) * (rng.random(T) < 0.15)
    h, lo = np.maximum(o, c) + rng.integers(0, 15, T), np.minimum(o, c) - rng.integers(0, 15, T)
    side = np.where(rng.random(T) < 0.5, 1.0, -1.0)
    df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "sig": np.where(rng.random(T) < 0.35, side, 0.0),
                       "ex": rng.random(T) < 0.06}, index=pd.to_datetime(times, unit="us", utc=True))
    df.loc[blank, ["open", "high", "low", "close"]] = nan
    rules = AccountRules(calendar=NY, max_trades_per_day=sp["trades"], target=sp["target"], on_pass=sp["on_pass"],
                         min_days=1, flat_by=before_close("45min") if sp["flat_by"] == "45min" else sp["flat_by"],
                         daily_loss=DailyLoss(sp["daily"]) if sp["daily"] else None,
                         max_drawdown=MaxDrawdown(sp["dd"], trail="none") if sp["dd"] else None)
    return sp, program(rules, sp["policy"], n=sp["n"]), df


def difference(sp, df, res):
    """The first row where the reference and the result disagree, or None."""
    b = res.bars
    cols = {k: b[k].to_numpy(dtype=float) for k in ("position", "cash", "entry_price", "exit_price", "exit_reason",
                                                    "exit2_price", "exit2_reason", "flat_gap", "eval_state",
                                                    "eval_day") if k in b}
    for i, r in enumerate(reference(sp, df)):
        got = [(cols[f"exit{k}_price"][i], cols[f"exit{k}_reason"][i]) for k in ("", "2")
               if f"exit{k}_reason" in cols and cols[f"exit{k}_reason"][i] != 0.0]
        a = (cols["position"][i], cols["cash"][i], cols["flat_gap"][i], STATES[cols["eval_state"][i]],
             cols["eval_day"][i], sorted(got), str(cols["entry_price"][i]))
        w = (r["position"], r["cash"], r["gap"], r["state"], float(r["day"]), sorted(r["exits"]), str(r["entry"]))
        if a != w:
            return i, a, w
    return None


def before_the_fix():
    """The Python broker as it was: a position from the day before isn't late."""
    roll = engine_py.Broker._account_roll

    def old(self, t):
        roll(self, t)
        return False
    return mock.patch.object(engine_py.Broker, "_account_roll", old)


N = int(os.environ.get("WEIR_FLAT_BY_N", 150))


class Random(Case):
    def test_the_reference(self):
        """Both engines, live, and restored at every row, against the reference."""
        late = over_a_day = refused = states = 0
        for seed in range(N):
            sp, s, df = random_case(seed)
            res = quiet(s.backtest, df) if seed % 5 else self.run_it(s, df)
            with self.subTest(seed=seed):
                self.assertIsNone(difference(sp, df, res))
            for e in ENGINES:
                np.testing.assert_array_equal(matrix(quiet(s.backtest, df, engine=e)), matrix(res))
            b = res.bars
            gap = b["flat_gap"].to_numpy() != 0
            new = np.r_[False, np.diff(b["eval_day"].to_numpy()) > 0]
            late, over_a_day = late + int(gap.sum()), over_a_day + int((gap & new).sum())
            refused += int((b["rule_refused"] != 0).sum())
            states |= sum(1 << int(x) for x in b["eval_state"].unique())
        if N >= 150:
            self.assertGreater(over_a_day, 100)
            self.assertGreater(late - over_a_day, 5)
            self.assertGreater(refused, 100)
            self.assertEqual(states, 0b11110)    # active, paused, failed, passed

    def test_the_trades_add_up(self):
        """The trade table's results sum to the account's, with market, limit and stop entries and stops: a bar that
        closes a late position never hides or invents a trade."""
        late = 0
        for seed in range(60):
            sp, base, df = random_case(seed)
            kind = seed % 3

            def fn(open: Price, high: Price, low: Price, close: Price, sig: Ratio, ex: Bool) -> Orders:
                how = {} if kind == 0 else {"entry_type": weir.limit(where(sig > 0.0, close - 5.0, close + 5.0)) if kind == 1 else
                                            weir.stop(where(sig > 0.0, close + 5.0, close - 5.0))}
                return Orders(entry=sig, exit=ex, stop=weir.from_entry(-0.004),
                              when_in_position=sp["policy"] if kind == 0 else "ignore", **how)
            s = Strategy(fn, "sum", size=contracts(sp["n"], point_value=2.0), capital=50_000.0, bar="30min",
                         account_rules=base.account_rules)
            res = self.run_it(s, df) if seed % 4 == 0 else quiet(s.backtest, df)
            late += int((res.bars["flat_gap"] != 0).sum())
            with self.subTest(seed=seed):
                self.assertAlmostEqual(res.trades["pnl"].sum(), res.bars["cash"].iloc[-1] - 50_000.0, 6)
                b = res.bars
                fills = b["exit_price"].notna().sum() + (b["exit2_price"].notna().sum() if "exit2_price" in b else 0)
                self.assertEqual(len(res.trades), fills)
        self.assertGreater(late, 30)

    def test_the_close_is_listed_after_every_late_row_without_prices(self):
        """Live, on every random run: after a row without prices, the close at the next open is listed exactly when the
        next row with prices, whatever its time, is late; what is listed is what happens."""
        seen = 0
        for seed in range(60):
            sp, s, df = random_case(seed)
            if sp["flat_by"] is None:
                continue
            live = s.live(engine=ENGINES[seed % len(ENGINES)])
            before, held = None, 0.0
            for i, r in enumerate(rows_of(df)):
                step = quiet(live.update, **r)
                if before is not None and not math.isnan(r["open"]):
                    asked = [x for x in before if x["type"] == "market" and x["reason"] in ("flat_time", "account")]
                    done = [f for f in step.expected_fills if f["kind"] == "flat_time" and f["price"] == r["open"]]
                    if asked:
                        self.assertEqual((asked[0]["qty"], asked[0]["side"]), (abs(held), -np.sign(held)), (seed, i))
                        self.assertEqual(step.expected_fills[0]["kind"], asked[0]["reason"], (seed, i))
                        self.assertEqual(step.expected_fills[0]["price"], r["open"], (seed, i))
                        seen += 1
                    elif done and step.values["flat_gap"]:  # not certain then: a row in time could have followed
                        self.assertNotEqual(i, 0)
                        t, flat = df.index[i - 1], last.evaluation["flat_at"]
                        self.assertLessEqual(t + 2 * HALF, flat, (seed, i))
                before = step.intents if math.isnan(r["open"]) else None
                held, last = step.values["position"], step
        self.assertGreater(seen, 10)

    def test_the_reference_finds_the_old_fault(self):
        found = 0
        with before_the_fix():
            for seed in range(25):
                sp, s, df = random_case(seed)
                found += difference(sp, df, quiet(s.backtest, df, engine="python")) is not None
        self.assertGreater(found, 8)

    def test_no_position_is_ever_held_from_one_day_to_the_next(self):
        for seed in range(40):
            sp, s, df = random_case(seed)
            if sp["flat_by"] is None:
                continue
            b = quiet(s.backtest, df).bars
            new = np.flatnonzero(np.diff(b["eval_day"].to_numpy()) > 0) + 1
            entry = b["entry_price"].notna().to_numpy()
            for i in new:
                self.assertTrue(b["position"].iat[i] == 0.0 or entry[i], (seed, i))

    def test_data_without_such_a_gap_keeps_every_bit(self):
        """Only rows inside a day are missing, never the ones that end by its flat-by time."""
        for seed in range(40):
            sp, s, df = random_case(seed)
            times = [t for a, e, *_ in SESSIONS[10:25] for t in range(a, e, HALF_US)]
            rng = np.random.default_rng(seed)
            times = [t for t in times if rng.random() > 0.05 or t % 86_400_000_000 >= 17 * 3_600_000_000]
            full = pd.DataFrame(np.resize(df.dropna().to_numpy(), (len(times), 6)), columns=df.columns,
                                index=pd.to_datetime(times, unit="us", utc=True))
            full = full.astype({"ex": bool, **{k: float for k in df.columns[:5]}})
            now = matrix(quiet(s.backtest, full, engine="python"))
            with before_the_fix():
                old = matrix(quiet(s.backtest, full, engine="python"))
            np.testing.assert_array_equal(now, old)


if __name__ == "__main__":
    unittest.main()
