"""No futures position is held in a contract at its deadline or later (design 0038, §3.3), in any session calendar, but for
what §3.3 says remains around missing rows and a roll into a contract that is about to end.

The model here is a plain list of the bars the calendar has, made session by session, part by part. It asks nothing of
the stage: from the list alone it says which bar is the last that opens before a deadline, and a position in the
contract must be gone at that bar's open, by a roll or by an ``expiry``, with the order for it live at the close before.
Deadlines fall inside bars, on their ends, on a session's open or close, in breaks, nights, weekends and holidays."""

import bisect
import datetime as dt
import os
import sys
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
import weir.futures as wf  # noqa: E402
from test_futures import CME, nq, quiet, table  # noqa: E402
from weir import Calendar, Orders, Price, contracts, strategy  # noqa: E402

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
N = int(os.environ.get("WEIR_DEADLINES_N", "120"))
FIRST = int(os.environ.get("WEIR_DEADLINES_FIRST", "0"))
P = Price(tick=0.25)
MIN = 60_000_000
BARS = {"30min": 30 * MIN, "1h": 60 * MIN, "2h": 120 * MIN, "1D": None}
KW = {"start": "2026-01-01", "end": "2027-12-31"}
CALENDARS = [
    CME,
    Calendar.session("America/New_York", "09:30", "16:00", holidays=["2026-11-26", "2026-12-25"],
                     early_closes={"2026-11-27": "13:00", "2026-12-24": "13:00"}, name="DAY", **KW),
    Calendar.session("Asia/Tokyo", "09:00", "15:00", breaks=("11:30", "12:30"),
                     holidays=["2026-11-03", "2026-11-23", "2026-12-07", "2026-12-08", "2026-12-09"], name="LUNCH", **KW),
    Calendar.session("Europe/London", "01:00", "21:00", holidays=["2026-12-25", "2026-12-28"],
                     early_closes={"2026-12-24": "12:15"}, name="LONG", **KW),
]


def listed_bars(cal, bar, first, last):
    """Every bar's start: each part of each session cut into bars from the part's open (a daily bar: the session's)."""
    out = []
    for o, c, b0, b1, _ in cal.sessions(first, last):
        if bar is None:
            out.append(o)
            continue
        for a, b in ([(o, c)] if b0 is None else [(o, b0), (b1, c)]):
            out += range(int(a), int(b), bar)
    return out


def deadline_near(rng, cal, i, sessions):
    """An instant around session ``i``: in it, at its ends, in its break, or in the time before it."""
    o, c, b0, b1, _ = sessions[i]
    before = sessions[i - 1][1]
    kind = rng.integers(0, 8)
    if kind == 0:
        return o
    if kind == 1:
        return c
    if kind == 2:
        return o + int(rng.integers(1, (c - o) // (60 * MIN) + 1)) * 60 * MIN
    if kind == 3:
        return int(rng.integers(o // MIN, c // MIN)) * MIN
    if kind == 4:
        return int(rng.integers(before // MIN + 1, o // MIN + 1)) * MIN
    if kind == 5:
        return (o // (1440 * MIN)) * 1440 * MIN   # midnight UTC, where a date alone falls
    if kind == 6 and b0 is not None:
        return int(rng.choice([b0, b1, (b0 + b1) // 2]))
    return before


class Case:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.cal = cal = CALENDARS[seed % len(CALENDARS)]
        self.bar = str(rng.choice([b for b in BARS if b != "2h" or cal.name != "LUNCH"]))  # 09:00, 11:00, 12:30: too close
        step = BARS[self.bar]
        sessions = cal.sessions(dt.date(2026, 11, 2), dt.date(2027, 1, 8))
        a = int(rng.integers(10, 30))
        at = [a, a + int(rng.integers(6, 12))]
        cut = [deadline_near(rng, cal, int(i), sessions) for i in at]
        self.exit_before = int(rng.integers(0, 3))
        rule = [wf.Roll.volume(confirm=99, exit_before=self.exit_before), wf.Roll.volume(exit_before=self.exit_before),
                wf.Roll.before_expiry(days=int(rng.integers(0, 3)), at="12:00", exit_before=self.exit_before)][
                    int(rng.integers(0, 3))]
        self.futures = wf.Futures(wf.NQ, roll=rule, bar=self.bar, calendar=cal)
        tb = table().iloc[1:4].reset_index(drop=True)
        notice = rng.random() < 0.5
        tb["last_trade"] = [*(x + (3 * 1440 * MIN if notice else 0) for x in cut), cut[1] + 200 * 1440 * MIN]
        tb["first_notice"] = np.array([*(float(x) if notice else np.nan for x in cut), np.nan])
        self.alone = rng.random() < 0.25   # no contract after the second
        self.table = tb.iloc[:2] if self.alone else tb
        self.deadline = cut
        self.bars = listed_bars(cal, step, dt.date(2026, 11, 2), dt.date(2027, 1, 8))
        a = int(rng.integers(0, 8))
        self.bars, rest = self.bars[a:a + 1200], self.bars[a + 1200:a + 1201]
        self.bars += rest      # one more than the data has, so that the last row's next bar is known
        self.gaps = seed % 3 == 2
        gone = rng.random(len(self.bars)) < 0.2 if self.gaps else np.zeros(len(self.bars), dtype=bool)
        if self.gaps:   # and every row for some time before a deadline
            j = bisect.bisect_left(self.bars, cut[0])
            gone[max(1, j - int(rng.integers(0, 60))):j] = True
        rows = []
        for i, t in enumerate(self.bars):
            for name, last, first in () if i >= 1200 else zip(tb["contract"][:len(self.table)], tb["last_trade"], range(3)):
                if t < last and not gone[i]:
                    p = 20000.0 + 100.0 * first + (i % 7)
                    rows.append((t, name, p, p, p, p, float(rng.integers(1, 100))))
        df = pd.DataFrame(rows, columns=["t", "contract", "open", "high", "low", "close", "volume"])
        df["t"] = pd.to_datetime(df["t"], unit="us", utc=True)
        self.chain = wf.Chain(df, self.table)

        @strategy(futures=self.futures, size=contracts(1), capital=1_000_000)
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=1.0)
        self.s = s

    def __repr__(self):
        return f"{self.cal.name} {self.bar} {self.futures.roll!r} {[pd.Timestamp(x, unit='us', tz='UTC') for x in self.deadline]}"


def live_steps(case, engine):
    ch = case.chain
    live, steps = case.s.live(contracts=case.table, engine=engine), []
    for i in range(len(ch)):
        if i % 41 == 40:
            engine = ENGINES[i % len(ENGINES)]
            live = weir.load_state(case.s, live.state_bytes(), contracts=case.table, engine=engine)
        steps.append(quiet(live.update, float(ch.times[i]), bars={ch.contracts[int(ch.k[j])]: {
            c: float(ch.values[c][j]) for c in wf.RAW} for j in range(ch.starts[i], ch.starts[i + 1])}))
    return [x for x in steps if x is not None]


class Deadlines(unittest.TestCase):
    def test_against_a_list_of_the_calendars_bars(self):
        seen = {"roll": 0, "expiry": 0, "gap": 0}
        for seed in range(FIRST, FIRST + N):
            case = Case(seed)
            with self.subTest(seed=seed, case=repr(case)):
                try:
                    results = [quiet(case.s.backtest, case.chain, engine=e) for e in ENGINES]
                except ValueError as e:
                    self.assertRegex(str(e), "no contract of the table can be held")
                    continue
                for other in results[1:]:
                    pd.testing.assert_frame_equal(results[0].bars, other.bars)
                    pd.testing.assert_frame_equal(results[0].futures.rolls, other.futures.rolls)
                self.check(case, results[0], seen)
                if seed % 5 == 0:
                    for e in ENGINES:
                        steps = live_steps(case, e)
                        np.testing.assert_array_equal(results[0].bars["equity"], [x.values["equity"] for x in steps])
                        self.orders(case, results[0], steps)
        self.assertGreater(min(seen.values()), N // 20, seen)

    def check(self, case, res, seen):
        f, b = res.futures.frame, res.bars
        t, k = f.index.as_unit("us").asi8, f["_contract"].to_numpy().astype(int)
        pos, why = b["position"].to_numpy(), b["exit_reason"].to_numpy()
        for i in range(len(t)):
            if k[i] >= 2:   # its last trade is far away
                continue
            d = case.deadline[k[i]]
            j = bisect.bisect_right(case.bars, t[i])
            after = case.bars[j:j + 1] or [d]
            if after[0] >= d and not (case.gaps and i and t[i - 1] != case.bars[j - 2]):
                # the last bar that opens before the deadline (or a later one): no position is left at its open
                self.assertEqual(pos[i], 0.0, f"held in {k[i]} at {f.index[i]}")
            if t[i] >= d:
                seen["gap"] += case.gaps
                self.assertEqual(pos[i], 0.0, f"held in {k[i]} at {f.index[i]}, after the deadline")
            if why[i] == 11.0:
                seen["expiry"] += 1
                end = after[0] + (BARS[case.bar] or 23 * 60 * MIN)
                self.assertTrue(after[0] >= d or end > d, f"closed too early, at {f.index[i]}")
                if not case.gaps and not (case.alone and k[i] == 1):   # it could have been rolled here instead
                    self.assertEqual(case.exit_before, 0, f"closed, not rolled, at {f.index[i]}")
                    self.assertLessEqual(self.end(case, t[i]), d, f"closed, not rolled, at {f.index[i]}")
                    if i + 1 < len(t):
                        self.assertEqual(k[i + 1], k[i] + 1, f"flat too long after {f.index[i]}")
        old = f["_roll_old_open"].notna().to_numpy()
        for i in np.flatnonzero(old):
            seen["roll"] += 1
            if not case.gaps:
                self.assertLess(t[i], case.deadline[k[i] - 1], f"rolled at {f.index[i]}")

    @staticmethod
    def end(case, t):
        if BARS[case.bar] is not None:
            return t + BARS[case.bar]
        return next(c for o, c, *_ in case.cal.sessions(dt.date(2026, 11, 2), dt.date(2027, 1, 20)) if c > t)

    def orders(self, case, res, steps):
        """A position that an expiry closes at a bar's open has the order at the close before."""
        pos, why = res.bars["position"].to_numpy(), res.bars["exit_reason"].to_numpy()
        for i in np.flatnonzero(why == 11.0):
            if case.gaps:
                continue
            before = steps[i - 1]
            orders = before.intents + ((before.roll or {}).get("orders") or {}).get("only_old_open", [])
            self.assertIn("expiry", [x["reason"] for x in orders])
            self.assertEqual(pos[i], 0.0)


class FarFromADeadline(unittest.TestCase):
    """More than three sessions before a deadline the stage doesn't look at the calendar (``ChainStage.far``). The
    answers are those of the look itself, up to the edge of that time and past it."""

    SHORT = Calendar.session("America/New_York", "09:30", "16:00", holidays=["2026-11-26"], name="SHORT", early_closes={
        "2026-11-24": "10:00", "2026-11-27": "10:30", "2026-12-08": "11:00", "2026-12-15": "10:29"}, **KW)

    def test_the_same_answers_as_the_calendar(self):
        seen = {"far": 0, "not far": 0, "yes": 0, "never far": 0}
        rng = np.random.default_rng(5)
        for cal in [*CALENDARS, self.SHORT]:
            sessions = cal.sessions(dt.date(2026, 11, 2), dt.date(2027, 1, 8))
            for bar in ("5min", "30min", "1h", "4h", "8h", "1D"):
                for exit_before in (0, 1, 2):
                    f = wf.Futures(wf.NQ, roll=wf.Roll.volume(exit_before=exit_before), bar=bar, calendar=cal)
                    with self.subTest(calendar=cal.name, bar=bar, exit_before=exit_before):
                        for i in range(8, 32):
                            before, (o, c, *_) = sessions[i - 1][1], sessions[i]
                            d = float([o, c, before, int(rng.integers(before // MIN, c // MIN)) * MIN][i % 4])
                            self.check(wf.ChainStage(f, ["A", "B"], [d, d + 1e14], [np.nan, np.nan]), sessions, i, seen)
        self.assertGreater(min(seen.values()), 100, seen)

    def check(self, stage, sessions, i, seen):
        edges = [x for s in sessions[i - 5:i + 1] for x in s[:4] if x is not None]
        times = [x + y for x in edges for y in (-stage.bar, -1, 0, 1, stage.bar)]
        times += [x - 2 * stage.bar + y for x in edges for y in (-1, 0, 1)]
        look = wf.ChainStage(stage.f, stage.names, stage.last_trade, stage.first_notice)
        look.far = lambda t, k: False
        for t in map(float, times):
            for ask in (lambda s: s.must_roll(t, 0), lambda s: s.last_chance(t, 0, False),
                        lambda s: s.last_chance(t, 0, True)):
                a = ask(look)
                self.assertEqual(ask(stage), a, (t, stage.deadline[0]))
                seen["yes"] += a
            seen["far" if stage.far(t, 0) else "not far"] += 1
        seen["never far"] += stage._near[0] == -np.inf

    def test_the_edge_is_the_open_of_the_third_session_before(self):
        """A deadline on Tuesday at 16:00: before it come Monday, Friday's half day and, over Thanksgiving, Wednesday."""
        day, at = CALENDARS[1], lambda x: float(pd.Timestamp(x, tz="America/New_York").value // 1000)
        f = wf.Futures(wf.NQ, roll=wf.Roll.volume(), bar="1h", calendar=day)
        stage = wf.ChainStage(f, ["A", "B"], [at("2026-12-01 16:00"), at("2027-03-01 16:00")], [np.nan, np.nan])
        self.assertTrue(stage.far(at("2026-11-25 09:30") - 1, 0))
        self.assertFalse(stage.far(at("2026-11-25 09:30"), 0))

    def test_the_calendar_is_not_read_on_every_row(self):
        case = next(c for c in map(Case, range(40)) if c.bar == "30min" and len(c.chain) > 700)
        calls, look = [], wf.ChainStage.later_open
        wf.ChainStage.later_open = lambda *a: calls.append(1) or look(*a)
        try:
            wf.run(case.futures, case.chain)
        finally:
            wf.ChainStage.later_open = look
        self.assertGreater(len(calls), 0)
        self.assertLess(len(calls), len(case.chain) // 2)   # one or two for each row without the shortcut


class AfterABreak(unittest.TestCase):
    """CME hours, 1-hour bars: Friday 5 December 2025 ends at 22:00 UTC, and Sunday's first bar starts at 23:00."""

    def run_case(self, exit_before, deadline, notice=True):
        """The rows from Friday 20:00 on, as (hour, position, contract, exit reason), and the live steps, on each engine."""
        d = int(pd.Timestamp(deadline, tz="UTC").value // 1000)
        tb = pd.DataFrame({"contract": ["NQZ25", "NQH26"], "last_trade": [d + 14400 * MIN * notice, d + 90 * 1440 * MIN],
                           "first_notice": [float(d) if notice else np.nan, np.nan]})
        rows = [(pd.Timestamp(t, unit="us", tz="UTC"), n, p, p, p, p, v)
                for t in listed_bars(CME, 60 * MIN, dt.date(2025, 12, 1), dt.date(2025, 12, 10))
                for n, p, v, last in zip(tb["contract"], (100.0, 101.0), (9.0, 1.0), tb["last_trade"]) if t < last]
        chain = wf.Chain(pd.DataFrame(rows, columns=["t", "contract", "open", "high", "low", "close", "volume"]), tb)

        @strategy(futures=nq(wf.Roll.volume(exit_before=exit_before)), size=contracts(1), capital=1_000_000)
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=1.0)
        case = type("C", (), {"chain": chain, "s": s, "table": tb})
        for e in ENGINES:
            res = quiet(s.backtest, chain, engine=e)
            at = res.bars.index.get_loc(pd.Timestamp("2025-12-05 20:00", tz="UTC"))
            k = res.futures.frame["_contract"]
            yield ([(t.hour, res.bars["position"].iloc[i], int(k.iloc[i]), res.bars["exit_reason"].iloc[i])
                    for i, t in enumerate(res.bars.index[at:at + 4], at)], live_steps(case, e)[at:])

    def test_a_deadline_an_hour_after_the_weekend(self):
        """Midnight UTC on Monday: Sunday's 23:00 bar is the last. The order is live at Friday's last close."""
        for notice in (True, False):
            for rows, steps in self.run_case(0, "2025-12-08 00:00", notice):
                self.assertEqual(rows, [(20, 1.0, 0, 0.0), (21, 1.0, 0, 0.0), (23, 0.0, 0, 11.0), (0, 1.0, 1, 0.0)])
                self.assertEqual([[x["reason"] for x in y.intents] for y in steps[:2]], [[], ["expiry"]])

    def test_a_deadline_at_sundays_open(self):
        """Friday's 21:00 bar is the last. With `exit_before` of 1 the roll is decided a bar earlier and fills there."""
        for rows, _ in self.run_case(1, "2025-12-07 23:00"):
            self.assertEqual([r[:3] for r in rows], [(20, 1.0, 0), (21, 1.0, 1), (23, 1.0, 1), (0, 1.0, 1)])
        for rows, steps in self.run_case(0, "2025-12-07 23:00"):
            self.assertEqual([r[:3] for r in rows[:3]], [(20, 1.0, 0), (21, 0.0, 0), (23, 1.0, 1)])
            self.assertEqual([x["reason"] for x in steps[0].intents], ["expiry"])


if __name__ == "__main__":
    unittest.main()
