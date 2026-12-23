"""A live row that is refused leaves the live object as it was, on both engines, so the corrected row can follow.

For every kind of live object (a signal, a strategy, a panel, a portfolio, futures) and every kind of refusal (a price
off its grid or not a number, a missing input, a time out of order or not a time, rows too close together, a row outside
a calendar, an instrument or contract that isn't there): the state is the same bytes after the refusal, and the
corrected row then gives what it gives an object that never saw the bad one.

The other side: a row that was taken before a warning turned into an error is in the log, and the next row goes on from
it."""

import os
import sys
import unittest
import warnings

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
import weir.futures as wf  # noqa: E402
from test_futures import nq  # noqa: E402
from test_futures_roll import DECIDE, FILL, chain_table, hand_case_rows, hand_chain, quiet  # noqa: E402
from test_futures_rust import rows_of  # noqa: E402
from weir import (Bool, Calendar, Costs, Events, Orders, Price, Ratio, Time, WeirWarning, Weights, adjusted,  # noqa: E402
                  by_time, contracts, cs_rank, ema, from_entry, lag, portfolio, session_close, signal, strategy,
                  timeframe, units, where)
from weir.account_rules import AccountRules, DailyLoss  # noqa: E402

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
P = Price(tick=0.25)
nan, inf = float("nan"), float("inf")
CHI, HOUR = "America/Chicago", 3_600_000_000


def calendar(end):
    return Calendar.session(CHI, "17:00", "16:00", start="2026-01-01", end=end, name="short")


SHORT = calendar("2026-12-09")
RULES = {"bar": "1h", "account_rules": AccountRules(calendar=SHORT, daily_loss=DailyLoss(5_000.0))}


def us(text) -> int:
    return int(pd.Timestamp(text, tz="UTC").value // 1000)


def text(x) -> str:
    """What an update gave, NaN equal to NaN."""
    return repr(getattr(x, "__dict__", x)) if not isinstance(x, dict) else repr(x)


# --- one instrument ------------------------------------------------------------------------------------------------
@signal
def plain(t: Time, close: P) -> {"a": P, "b": Ratio}:
    return {"a": close, "b": close / lag(close, 1)}


@signal
def closes(t: Time, close: P) -> {"a": Bool, "b": Ratio}:
    return {"a": session_close(t, bar="1h", calendar=SHORT), "b": close / lag(close, 1)}


@signal
def daily(t: Time, close: P) -> Ratio:
    return close / timeframe("1D", bar="1h", calendar=SHORT).last(close)


def turns(t: Time, open: P, high: P, low: P, close: P) -> Orders:
    return Orders(entry=where(close > lag(close, 1), 1.0, -1.0), stop=from_entry(-0.01), when_in_position="reverse")


one = strategy(size=units(1), capital=100_000)(turns)
judged = strategy(size=units(1), capital=100_000, **RULES)(turns)


# --- panels and portfolios -----------------------------------------------------------------------------------------
@signal
def ranks(t: Time, close: P) -> Ratio:
    return where(session_close(t, bar="1h", calendar=SHORT), 1.0, cs_rank(close / lag(close, 1)))


sleeves = strategy(size=units(1), capital=100_000, sleeves=2)(turns)


@portfolio(capital=100_000)
def book(t: Time, open: Price, close: Price) -> Weights:
    return Weights(where(close > lag(close, 1), 0.3, 0.1), rebalance=session_close(t, bar="1h", calendar=SHORT))


# --- futures -------------------------------------------------------------------------------------------------------
@signal(futures=nq())
def returns(t: Time, close: P) -> Ratio:
    return adjusted(close) / lag(adjusted(close), 1)


@signal(futures=nq())
def f_closes(t: Time, close: P) -> Bool:
    return session_close(t, bar="1h", calendar=SHORT)


@signal(futures=nq())
def f_daily(t: Time, close: P) -> Ratio:
    return adjusted(close) / timeframe("1D", bar="1h", calendar=SHORT).last(adjusted(close))


def f_turns(t: Time, open: P, high: P, low: P, close: P) -> Orders:
    a = adjusted(close)
    return Orders(entry=where(a >= ema(a, 3), 1.0, -1.0), when_in_position="reverse")


FUTURES = {"futures": nq(), "size": contracts(1), "capital": 1_000_000}
f_one = strategy(**FUTURES)(f_turns)
f_judged = strategy(**FUTURES, **RULES)(f_turns)
f_costs = strategy(costs=Costs(slippage=by_time([("08:30", "10:00", 0.5)], 0.25, calendar=SHORT)), **FUTURES)(f_turns)


def bar(i, **odd):
    c = 400.0 + (i * 7 % 5) * 0.25
    return {"t": us("2026-12-07 12:00") + i * HOUR, "open": c, "high": c + 1, "low": c - 1, "close": c, **odd}


class Refused(unittest.TestCase):
    N = 8
    LATE, NO_TIME, OUTSIDE = us("2026-12-07 13:00"), nan, us("2026-12-15 12:00")

    def check(self, make, feed, good, bads):
        """``bads``: each odd row, and whether this program must refuse it."""
        for engine in ENGINES:
            for name, (bad, must) in bads.items():
                with self.subTest(engine=engine, refusal=name):
                    live, other = make(engine), make(engine)
                    for row in good[:-1]:
                        quiet(feed, live, row)
                        quiet(feed, other, row)
                    before = live.state_bytes()
                    try:
                        quiet(feed, live, bad)
                    except (ValueError, TypeError, KeyError):
                        pass
                    else:
                        self.assertFalse(must, "not refused")
                        continue
                    self.assertEqual(live.state_bytes(), before)
                    self.assertEqual(text(quiet(feed, live, good[-1])), text(quiet(feed, other, good[-1])))
                    self.assertEqual(live.state_bytes(), other.state_bytes())
                    if hasattr(live, "chain"):  # futures: what a restart doesn't keep
                        self.assertEqual(live.roll, other.roll)
                        pd.testing.assert_frame_equal(live.log, other.log)
                        self.assertEqual(live.chain.times.tolist(), other.chain.times.tolist())

    def test_one_instrument(self):
        for p, dated in ((plain, False), (closes, True), (daily, True), (one, False), (judged, True)):
            names = [n for n, _ in p.inputs if not n.startswith("_")]

            def row(i=self.N - 1, names=names, **odd):
                return {k: v for k, v in bar(i, **odd).items() if k in names}
            missing = row()
            del missing["close"]
            bads = {"off the grid": (row(close=400.1), True), "text": (row(close="x"), True),
                    "infinite": (row(close=inf), True), "missing": (missing, True), "late": (row(t=self.LATE), True),
                    "no time": (row(t=self.NO_TIME), True), "outside the calendar": (row(t=self.OUTSIDE), dated),
                    "too close": (row(t=bar(self.N - 2)["t"] + 60_000_000), p is daily)}
            with self.subTest(p.name):
                self.check(lambda e, p=p: p.live(engine=e), lambda live, r: live.update(**r),
                           [row(i) for i in range(self.N)], bads)

    def test_panels_and_portfolios(self):
        for p, dated in ((ranks, True), (sleeves, False), (book, True)):
            names = [n for n, _ in p.inputs if not n.startswith("_") and n != "t"]

            def row(i=self.N - 1, t=None, names=names, **odd):
                b = bar(i)
                rows = {k: {n: b[n] + j for n in names} for j, k in enumerate("AB")}
                rows["B"].update(odd)
                return b["t"] if t is None else t, rows
            missing, stranger = row(), row()
            del missing[1]["B"]["close"]
            stranger[1]["Z"] = dict(stranger[1]["A"])
            bads = {"off the grid": (row(close=400.1), p is not book), "text": (row(close="x"), True),
                    "infinite": (row(close=inf), p is not book), "missing": (missing, True),
                    "late": (row(t=self.LATE), True), "no time": (row(t=self.NO_TIME), True),
                    "outside the calendar": (row(t=self.OUTSIDE), dated),
                    "another instrument": (stranger, True)}
            with self.subTest(p.name):
                self.check(lambda e, p=p: p.live(universe=["A", "B"], engine=e), lambda live, r: live.update(*r),
                           [row(i) for i in range(self.N)], bads)

    def test_futures(self):
        ch = hand_chain(hand_case_rows(), day="2026-12-08")
        good, z = list(rows_of(ch)), "NQZ26"
        t, bars = good[-1]

        def row(t=t, **odd):
            return t, {**bars, z: {**bars[z], **odd}}
        for p, dated in ((returns, False), (f_closes, True), (f_daily, True), (f_one, False), (f_judged, True),
                         (f_costs, True)):
            bads = {"off the grid": (row(close=21000.1), True), "text": (row(close="x"), True),
                    "infinite": (row(close=inf), True), "late": (row(t=good[2][0]), True),
                    "no time": (row(t=self.NO_TIME), True), "too close": (row(t=good[-2][0] + 60_000_000), True),
                    "another contract": ((t, {**bars, "ESZ26": bars[z]}), True),
                    "after the last trade": (row(t=us("2026-12-29 16:30")), True),
                    "outside the calendar": (row(t=us("2026-12-10 13:30")), dated)}
            with self.subTest(p.name):
                self.check(lambda e, p=p: p.live(contracts=chain_table(ch), engine=e),
                           lambda live, r: live.update(r[0], bars=r[1]), good, bads)

    def test_a_refused_roll(self):
        """The refused row is a roll's fill: the stage's roll, pushed to the program as an action, is taken back."""
        ch = hand_chain(hand_case_rows(), day="2026-12-10")
        rows = list(rows_of(ch))
        cut = Calendar.session(CHI, "17:00", "08:30", start="2026-01-01", end="2026-12-10", name="cut")  # at the fill

        @signal(futures=nq())
        def s(t: Time, close: P) -> Ratio:
            return adjusted(close) / timeframe("1D", bar="1h", calendar=cut).last(adjusted(close))
        states = []
        for engine in ENGINES:
            live = s.live(contracts=chain_table(ch), engine=engine)
            for t, bars in rows[:DECIDE + 1]:
                quiet(live.update, t, bars=bars)
            before, roll = live.state_bytes(), live.roll
            self.assertEqual(roll["to"], "NQH27")
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, "outside the calendar"):
                    quiet(live.update, rows[FILL][0], bars=rows[FILL][1])
                self.assertEqual((live.state_bytes(), live.roll, len(live.log)), (before, roll, DECIDE + 1))
            states.append(before)
        self.assertEqual(len(set(states)), 1)

    def test_open_interest_of_a_refused_row(self):
        """The row's own open interest, waiting for its publication, is taken back too."""
        def rules(t: Time, open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=1.0)
        s = strategy(**{**FUTURES, "futures": nq(roll=wf.Roll.open_interest())}, **RULES)(rules)
        ch = hand_chain(hand_case_rows(), day="2026-12-08")
        good = [(t, {k: {**b, "open_interest": 1_000.0 + i} for k, b in bars.items()})
                for i, (t, bars) in enumerate(rows_of(ch))]
        bads = {"outside the calendar": ((us("2026-12-10 13:30"), good[-1][1]), True),
                "off the grid": ((good[-1][0], {"NQZ26": {**good[-1][1]["NQZ26"], "close": 1.1}}), True)}
        self.check(lambda e: s.live(contracts=chain_table(ch), engine=e), lambda live, r: live.update(r[0], bars=r[1]),
                   good, bads)


class Taken(unittest.TestCase):
    def test_a_warning_turned_into_an_error_after_the_row(self):
        """W0919 is raised once the program has the row: the row is in the log, and the later ones are the same."""
        @strategy(**FUTURES)
        def s(t: Time, open: P, high: P, low: P, close: P, ev: Events(v=Ratio, bar="1h")) -> Orders:
            return Orders(entry=where(ev.v > 1.0, 1.0, -1.0), when_in_position="reverse")
        ch = hand_chain(hand_case_rows())
        rows, at = list(rows_of(ch)), 2
        for engine in ENGINES:
            runs = []
            for strict in (False, True):
                now = [0.0]
                live, steps = s.live(contracts=chain_table(ch), engine=engine, clock=lambda now=now: now[0] / 1e6), []
                for i, (t, bars) in enumerate(rows):
                    now[0] = t + (1_000 if i == at else 2 * HOUR)  # the row `at` comes before its end
                    if i == 1:
                        live.event("ev", known_at=int(t) + 1, v=2.0)
                    if strict and i == at:
                        with warnings.catch_warnings():
                            warnings.simplefilter("error", WeirWarning)
                            with self.assertRaisesRegex(WeirWarning, "W0919"):
                                live.update(t, bars=bars)
                        continue
                    step = quiet(live.update, t, bars=bars)
                    if i != at:
                        steps.append((repr(step.expected_fills), repr(step.intents), repr(step.values)))
                runs.append((steps, live.state_bytes(), live.log))
            with self.subTest(engine=engine):
                self.assertEqual(runs[0][0], runs[1][0])
                self.assertEqual(runs[0][1], runs[1][1])
                pd.testing.assert_frame_equal(runs[0][2], runs[1][2])


if __name__ == "__main__":
    unittest.main()
