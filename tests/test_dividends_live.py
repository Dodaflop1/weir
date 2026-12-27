"""The live rules of ``_split`` (tests/test_live_handover.py, tests/test_actions_whose.py) for ``_cash``, the dividends
paid in the broker (design 0020, phase 4): state that Rust or C ran on, a ``_cash`` given and its dividend pushed later,
logs replayed, tables with several instruments or none named.

A dividend is paid once or the row is refused, never skipped or paid twice in silence."""

import os
import random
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
from weir import Orders, Price, Time, Weights, adjusted, as_traded, lag, portfolio, strategy, units, where  # noqa: E402
from weir.live import LiveDividends, LiveSplits  # noqa: E402
from weir.orders import MissingActionsError  # noqa: E402

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
N = 12
T = pd.date_range("2024-06-03", periods=N, freq="1D", tz="UTC")
PX = np.array([10.0] * 5 + [9.5] * 3 + [4.75] * 4)  # $0.50 on the sixth bar, 2-for-1 on the ninth
BARS = pd.DataFrame({"open": PX, "high": PX + 1.0, "low": PX - 1.0, "close": PX}, index=T)


def table(*acts, names=None):
    """Rows of ``(bar, cash, split)`` or ``(bar, cash, split, the bar it is known on)``."""
    out = pd.DataFrame({"known_at": [T[a[3] if len(a) > 3 else 0] for a in acts], "effective": [T[a[0]] for a in acts],
                        "split": [float(a[2]) for a in acts], "cash": [float(a[1]) for a in acts], "roll": 1.0})
    return out if names is None else out.assign(instrument=names)


ACTS = table((5, 0.5, 1.0), (8, 0.0, 2.0))


@strategy(size=units(100), dividends="cash")
def hold(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(where(close > 0.0 * close, 1.0, 0.0))


@strategy(size=units(100), dividends="cash", sleeves=2)
def hold_panel(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(where(close > 0.0 * close, 1.0, 0.0))


@portfolio(dividends="cash")
def half(open: Price, close: Price) -> Weights:
    return Weights(where(close > 0.0 * close, 0.5, 0.0))


@strategy(size=units(100), dividends="cash")
def adjusts(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
    a = adjusted(close, dividends=True)
    return Orders(where(close > 0.0 * close, 1.0, 0.0), stop=as_traded(lag(a, 1)) * 0.25)


def cash(live, i, **more):
    row = BARS.iloc[i].to_dict()
    key = {} if any(n == "t" for n, _ in live.signal.inputs) and "t" in more else {"t": T[i]}
    return live.update(**key, **row, **more).values["cash"]


def push(live, at, d=0.0, q=1.0, known=None):
    live.event("actions", known_at=T[at if known is None else known], effective=T[at], cash=d, split=q)


def quiet(f, *a, **k):
    """What ``f`` returns, and the codes it warned."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = f(*a, **k)
    return out, [str(x.message)[:5] for x in w if str(x.message).startswith("W09") or str(x.message).startswith("W02")]


def elsewhere(program, engine, rows, state=None):
    """The state after ``rows`` run as a Rust or C process runs them: every input given, no memo written."""
    prog = program._program(weir.compiler._engine(engine, program.ir))
    stream = prog.stream() if state is None else prog.restore(state)
    for r in rows:
        stream.update_all([float(v) for v in r])
    return stream.snapshot()


def rows(lo, hi):
    return [[*BARS.iloc[i], 2.0 if i == 8 else 1.0, 0.5 if i == 5 else 0.0] for i in range(lo, hi)]


WANT = hold.backtest(BARS, actions=ACTS).bars["cash"].tolist()  # the realized balance: 50 more from the sixth bar


class AfterAHandover(unittest.TestCase):
    def test_the_hand_case(self):
        self.assertEqual(WANT[1:], [10_000.0] * 4 + [10_050.0] * 7)

    def test_a_dividend_due_on_the_first_row_after_rust(self):
        for engine in ENGINES:
            with self.subTest(engine=engine):
                live = weir.load_state(hold, elsewhere(hold, engine, rows(0, 5)), engine=engine)
                push(live, 5, 0.5)
                with self.assertRaisesRegex(MissingActionsError, r"whether the dividend of 0\.5 .* may have paid it "
                                            r"already\. Pass `_cash=` .*: 0\.5 if it is, 0 if not"):
                    cash(live, 5)
                push(live, 8, q=2.0)
                self.assertEqual([cash(live, 5, _cash=0.5)] + [cash(live, i) for i in range(6, N)], WANT[5:])

    def test_a_dividend_due_later_needs_nothing_more(self):
        for engine in ENGINES:
            live = weir.load_state(hold, elsewhere(hold, engine, rows(0, 3)), engine=engine)
            push(live, 5, 0.5)
            push(live, 8, q=2.0)
            self.assertEqual([cash(live, i) for i in range(3, N)], WANT[3:])

    def test_a_dividend_rust_paid_is_not_paid_again(self):
        for engine in ENGINES:
            with self.subTest(engine=engine):
                live = hold.live(engine=engine)
                for i in range(3):
                    cash(live, i)
                push(live, 5, 0.5)
                push(live, 8, q=2.0)
                live = weir.load_state(hold, elsewhere(hold, engine, rows(3, 7), live.state_bytes()), engine=engine)
                for _ in range(2):
                    with self.assertRaisesRegex(MissingActionsError, "_cash="):
                        cash(live, 7)
                    live = weir.load_state(hold, live.state_bytes(), engine=engine)  # still so after a restart
                self.assertEqual([cash(live, 7, _cash=0.0)] + [cash(live, i) for i in range(8, N)], WANT[7:])

    def test_several_due_name_their_sum_in_the_rows_shares(self):
        # $0.50 before a 2-for-1 that took effect with the row: $0.25 a share trading on it
        live = weir.load_state(hold, elsewhere(hold, "python", rows(0, 5)))
        push(live, 5, 0.5)
        push(live, 6, 1.0)
        push(live, 8, q=2.0)
        with self.assertRaisesRegex(MissingActionsError, r"dividends of 0\.25 .* and 0\.5 .*the sum of those not paid "
                                    "yet, 0 if all were"):
            cash(live, 8, _split=2.0)
        self.assertEqual(cash(live, 8, _split=2.0, _cash=0.75), 10_150.0)

    def test_rows_without_their_time(self):
        live = hold.live()
        for i in range(3):
            live.update(**BARS.iloc[i].to_dict(), _split=1.0, _cash=0.0)
        push(live, 3, 0.5)
        with self.assertRaises(MissingActionsError):
            cash(live, 3)
        self.assertEqual(cash(live, 3, _cash=0.5), 10_050.0)

    def test_an_adjusting_program_knows_what_its_engine_applied(self):
        for engine in ENGINES:
            with self.subTest(engine=engine):
                live = adjusts.live(engine=engine)
                want = adjusts.backtest(BARS.assign(t=T), actions=ACTS).bars["cash"].tolist()
                for i in range(3):
                    cash(live, i, t=T[i])
                push(live, 5, 0.5, known=2)
                push(live, 8, q=2.0, known=2)
                us = [float(t.value // 1000) for t in T]
                more = [[us[i], *r] for i, r in zip(range(3, 7), rows(3, 7))]
                live = weir.load_state(adjusts, elsewhere(adjusts, engine, more, live.state_bytes()), engine=engine)
                # the engine no longer holds the dividend, and still holds the split
                self.assertEqual([cash(live, i, t=T[i]) for i in range(7, N)], want[7:])

    def test_a_panel_and_a_portfolio(self):
        long = pd.concat({n: BARS for n in "AB"}, names=["i", "t"]).swaplevel().sort_index()
        acts = table((5, 0.5, 1.0), names=["A"])
        for prog, cols in ((hold_panel, ["open", "high", "low", "close"]), (half, ["open", "close"])):
            want = prog.backtest(long[cols], actions=acts, engine="python").bars
            for engine in ENGINES:
                with self.subTest(prog=prog.name, engine=engine):
                    live = prog.live(universe=["A", "B"], engine=engine)
                    live.warmup(long[cols].loc[:T[2]], actions=acts)
                    memo = live._stream.split_memo
                    for i in (3, 4):
                        live.update(T[i], {n: {**BARS[cols].iloc[i].to_dict(), "_split": 1.0, "_cash": 0.0}
                                           for n in "AB"})
                    live._stream.split_memo = memo  # as Rust and C leave it
                    live = weir.load_state(prog, live.state_bytes(), universe=["A", "B"], instruments=["A", "B"],
                                           t=T[4], engine=engine)
                    row = {n: BARS[cols].iloc[5].to_dict() for n in "AB"}
                    with self.assertRaisesRegex(MissingActionsError, "of `A`.*_cash="):
                        live.update(T[5], row)
                    row["A"]["_cash"] = 0.5
                    live.update(T[5], row)
                    for i in range(6, N):
                        out = live.update(T[i], {n: BARS[cols].iloc[i].to_dict() for n in "AB"})
                    name = "account_cash" if "account_cash" in want else "cash"
                    self.assertEqual(out.cash, want[name].iloc[-1])


class GivenThenPushed(unittest.TestCase):
    def given(self, engine, d):
        live = hold.live(engine=engine)
        for i in range(5):
            cash(live, i)
        cash(live, 5, _cash=d)
        return live

    def test_the_row_gave_it(self):
        for engine in ENGINES:
            live = self.given(engine, 0.5)
            _, codes = quiet(push, live, 5, 0.5)
            self.assertEqual(codes, [])
            push(live, 8, q=2.0)
            self.assertEqual([cash(live, i) for i in range(6, N)], WANT[6:])

    def test_part_of_what_the_row_gave(self):
        # $0.75 on the row: $0.50 and $0.25 are both in it, and then nothing more is
        live = self.given("python", 0.75)
        for d in (0.5, 0.25):
            self.assertEqual(quiet(push, live, 5, d)[1], [])
        self.assertEqual(cash(live, 6), 10_075.0)
        self.assertEqual(quiet(push, live, 5, 0.125)[1], ["W0917"])
        self.assertEqual(cash(live, 7), 10_087.5)

    def test_one_that_contradicts_it(self):
        live = self.given("python", 0.5)
        before = live.state_bytes()
        with self.assertRaisesRegex(ValueError, r"the dividend of 0\.75 for `actions` .* contradicts the `_cash` given "
                                    r"on its row, .*: 0\.5 of that isn't explained"):
            push(live, 5, 0.75)
        self.assertEqual(live.state_bytes(), before)

    def test_the_message_says_to_push_the_split_first(self):
        # the ex-date's bar is missing, and the next row gave both: 0.25 is $0.50 a share before the 2-for-1
        for engine in ENGINES:
            for prog, more in ((hold, {}), (adjusts, {"t": T[8]})):
                with self.subTest(engine=engine, prog=prog.name):
                    live = prog.live(engine=engine)
                    for i in range(5):
                        cash(live, i, **({"t": T[i]} if more else {}))
                    cash(live, 8, _split=2.0, _cash=0.25, **more)
                    before = live.state_bytes()
                    with self.assertRaisesRegex(ValueError, "a split of 2 that wasn't pushed.*push the split first"):
                        push(live, 5, 0.5, known=4)
                    self.assertEqual(live.state_bytes(), before)
                    push(live, 8, q=2.0, known=4)
                    # an adjusting program's prices weren't told in time: late there, and paid once all the same
                    self.assertEqual(quiet(push, live, 5, 0.5, known=4)[1], ["W0917"] if more else [])
                    self.assertEqual(cash(live, 9, **({"t": T[9]} if more else {})), WANT[9])
        # and nothing about a split where there is none
        with self.assertRaisesRegex(ValueError, r"this one is more\. Nothing was changed$"):
            push(self.given("python", 0.5), 5, 0.75)

    def test_another_amount_is_another_dividend(self):
        # two on one day are both paid; `_cash=` on the ex-date's update is how an amount is corrected
        for engine in ENGINES:
            for given, want in (({}, 10_110.0), ({"_cash": 0.6}, 10_060.0)):
                live = hold.live(engine=engine)
                for i in range(5):
                    cash(live, i)
                push(live, 5, 0.5)
                self.assertEqual(quiet(push, live, 5, 0.6, known=4)[1], [])
                self.assertEqual([cash(live, 5, **given), cash(live, 6)], [want] * 2)

    def test_a_dividend_of_another_row(self):
        live = self.given("python", 0.5)
        self.assertEqual(quiet(push, live, 4, 0.5)[1], [])  # perhaps in row 5's `_cash`: asked
        with self.assertRaises(MissingActionsError):
            cash(live, 6)
        self.assertEqual(cash(live, 6, _cash=0.5), 10_100.0)

    def test_in_the_shares_of_the_row(self):
        # the bars of the ex-date and the days after it are missing: the row gave 0.25, per share after the split
        live = hold.live()
        for i in range(5):
            cash(live, i)
        cash(live, 8, _split=2.0, _cash=0.25)
        push(live, 8, q=2.0)
        self.assertEqual(quiet(push, live, 5, 0.5)[1], [])
        self.assertEqual([cash(live, i) for i in range(9, N)], WANT[9:])

    def test_zero_given_for_one_that_was_due(self):
        # the caller's `_cash` wins over what was pushed: the dividend isn't paid later either
        live = hold.live()
        push(live, 5, 0.5)
        got = [cash(live, i, **({"_cash": 0.0} if i == 5 else {})) for i in range(8)]
        self.assertEqual(got[1:], [10_000.0] * 7)

    def test_before_the_first_row(self):
        live = hold.live()
        cash(live, 5)
        self.assertEqual(quiet(push, live, 4, 0.5)[1], [])  # absorbed, as in a backtest
        self.assertEqual(cash(live, 6), 10_000.0)


class Replays(unittest.TestCase):
    """``warmup(live.log, actions=...)`` goes on like the run that never stopped."""

    def check(self, pushes, cut, engine, prog=hold):
        def run(live, lo, hi):
            out = []
            for i in range(lo, hi):
                for at, *what in pushes:
                    if at == i:
                        quiet(push, live, *what)
                out.append(cash(live, i, **({"t": T[i]} if prog is adjusts else {})))
            return out
        live = prog.live(engine=engine)
        want = run(live, 0, N)
        first = prog.live(engine=engine)
        run(first, 0, cut)
        sent = [(eff, d, q, known) for at, eff, d, q, known in pushes if at < cut]
        again = prog.live(engine=engine)
        quiet(again.warmup, first.log, actions=table(*sent))
        self.assertEqual(run(again, cut, N), want[cut:], (pushes, cut))

    def test_pushed_in_time(self):
        for engine in ENGINES:
            for prog in (hold, adjusts):
                for cut in range(1, N):
                    self.check([(1, 5, 0.5, 1.0, 1), (2, 8, 0.0, 2.0, 2), (3, 9, 0.25, 1.0, 3)], cut, engine, prog)

    def test_pushed_late(self):
        # known, and pushed, after its row: paid on a later one, across the split too
        for engine in ENGINES:
            for at in (6, 7, 9, 10):
                for cut in range(at + 1, N):
                    self.check([(2, 8, 0.0, 2.0, 2), (at, 5, 0.5, 1.0, at)], cut, engine)

    def test_equal_dividends_on_two_dates(self):
        for cut in range(1, N):
            self.check([(1, 3, 0.5, 1.0, 1), (1, 5, 0.5, 1.0, 1), (2, 8, 0.0, 2.0, 2)], cut, "python")

    def test_a_log_that_left_one_out_asks(self):
        live = hold.live()
        log = pd.concat([BARS, pd.DataFrame({"_split": 1.0, "_cash": 0.0}, index=T)], axis=1).iloc[:7]
        live.warmup(log, actions=table((5, 0.5, 1.0)))
        with self.assertRaisesRegex(MissingActionsError, "_cash="):
            cash(live, 7)

    def test_a_log_without_a_cash_column(self):
        # `_split` given, `_cash` derived from the table: the backtest's
        log = BARS.assign(_split=[2.0 if i == 8 else 1.0 for i in range(N)])
        for engine in ENGINES:
            live = hold.live(engine=engine)
            self.assertEqual(live.warmup(log, actions=ACTS).bars["cash"].tolist(), WANT)
            other = BARS.assign(_cash=[0.5 if i == 5 else 0.0 for i in range(N)])
            self.assertEqual(hold.live(engine=engine).warmup(other, actions=ACTS).bars["cash"].tolist(), WANT)

    def test_a_table_given_after_its_rows(self):
        # rows fed with a table that didn't have it: late, paid on the next row
        live = hold.live()
        live.warmup(BARS.iloc[:7], actions=table((8, 0.0, 2.0)))
        self.assertEqual(live.warmup(BARS.iloc[7:], actions=ACTS).bars["cash"].tolist(), WANT[7:])

    def test_a_log_without_times(self):
        live = hold.live()
        for i in range(7):
            live.update(**BARS.iloc[i].to_dict(), _split=1.0, _cash=0.5 if i == 5 else 0.0)
        again = hold.live()
        again.warmup(live.log, actions=ACTS)
        with self.assertRaisesRegex(MissingActionsError, "_cash="):
            cash(again, 7)
        self.assertEqual([cash(again, 7, _cash=0.0)] + [cash(again, i) for i in range(8, N)], WANT[7:])


class WhoseActions(unittest.TestCase):
    LONG = pd.concat({n: BARS for n in "AB"}, names=["i", "t"]).swaplevel().sort_index()

    def test_several_instruments_for_one(self):
        acts = table((5, 0.5, 1.0), (5, 0.25, 1.0), names=["A", "B"])
        for f in (lambda: hold.backtest(BARS, actions=acts), lambda: hold.live().warmup(BARS, actions=acts),
                  lambda: weir.actions.cash_column(BARS, acts)):
            with self.assertRaisesRegex(ValueError, "2 instruments"):
                f()

    def test_no_names_for_a_panel(self):
        acts = table((5, 0.5, 1.0))
        for f in (lambda: hold_panel.backtest(self.LONG, actions=acts), lambda: half.backtest(self.LONG, actions=acts),
                  lambda: hold_panel.live(universe=["A", "B"]).warmup(self.LONG, actions=acts),
                  lambda: weir.actions.cash_column(self.LONG, acts)):
            with self.assertRaisesRegex(KeyError, "`instrument` column"):
                f()

    def test_a_push_for_no_instrument(self):
        live = half.live(universe=["A", "B"])
        with self.assertRaisesRegex(TypeError, "per instrument"):
            live.event("actions", known_at=T[0], effective=T[5], cash=0.5)

    def test_a_name_the_panel_does_not_have(self):
        acts = table((5, 0.5, 1.0), names=["C"])
        for f in (lambda: hold_panel.backtest(self.LONG, actions=acts), lambda: half.backtest(self.LONG, actions=acts),
                  lambda: half.live(universe=["A", "B"]).warmup(self.LONG, actions=acts),
                  lambda: weir.actions.cash_column(self.LONG, acts),
                  lambda: half.live(universe=["A", "B"]).event("actions", "C", known_at=T[0], effective=T[5], cash=0.5)):
            self.assertIn("W0918", quiet(f)[1])

    def test_times_in_the_index(self):
        want = weir.actions.cash_column(BARS, ACTS)
        self.assertEqual(want.name, "_cash")
        self.assertEqual(want.tolist(), [0.5 if i == 5 else 0.0 for i in range(N)])
        self.assertEqual(hold.live().warmup(BARS, actions=ACTS).bars["cash"].tolist(), WANT)
        with self.assertRaisesRegex(Exception, "cash_column"):
            weir.actions.cash_column([1, 2], ACTS)


class SecondWarmups(unittest.TestCase):
    def test_a_dividend_pushed_before_a_second_warmup(self):
        for engine in ENGINES:
            for acts in (ACTS, table((8, 0.0, 2.0)), ACTS.iloc[:0]):
                live = hold.live(engine=engine)
                live.warmup(BARS.iloc[:3], actions=ACTS.iloc[:0])
                push(live, 5, 0.5, known=2)
                push(live, 8, q=2.0, known=2)
                self.assertEqual(live.warmup(BARS.iloc[3:], actions=acts).bars["cash"].tolist(), WANT[3:])


class Assemblers(unittest.TestCase):
    def test_the_row_can_be_pushed_again_with_its_cash(self):
        cols = ["open", "close"]
        live = half.live(universe=["A"])
        for i in range(5):
            live.update(T[i], {"A": BARS[cols].iloc[i].to_dict()})
        live.event("actions", "A", known_at=T[0], effective=T[5], cash=0.5)
        memo = live._stream.split_memo
        live.update(T[5], {"A": {**BARS[cols].iloc[5].to_dict(), "_split": 1.0, "_cash": 0.5}})
        live._stream.split_memo = memo  # as Rust and C leave it
        live = weir.load_state(half, live.state_bytes(), universe=["A"], instruments=["A"], t=T[5])
        a = live.assembler()
        with self.assertRaises(MissingActionsError):
            a.push("A", T[6], BARS[cols].iloc[6].to_dict())
        closed, = a.push("A", T[6], {**BARS[cols].iloc[6].to_dict(), "_cash": 0.0})
        frame = pd.concat({"A": BARS[cols].iloc[:7]}, names=["i", "t"]).swaplevel()
        want = half.backtest(frame, actions=table((5, 0.5, 1.0), names=["A"])).bars["cash"]
        self.assertEqual(closed.values.cash, want.iloc[-1])


def scenario(seed):
    """Random bars missing, dividends and splits, and how a live run is cut: pushes ``(row, effective bar, d, q)``."""
    rng = random.Random(seed)
    keep = sorted(rng.sample(range(N), rng.randint(6, N)))
    acts, seen = [], set()
    for _ in range(rng.randint(1, 4)):
        at, split = rng.randrange(N), rng.random() < 0.4
        a = (at, 0.0, rng.choice([2.0, 0.5, 3.0])) if split else (at, rng.randint(1, 8) / 8.0, 1.0)
        if a not in seen:
            seen.add(a)
            acts.append(a)
    return rng, keep, acts


def restarts(seed, engine):
    """A live run told of every action before its first row, restarted at random by state, by log or by a table given
    again: each update's cash next to the backtest's, and how many updates were refused."""
    rng, keep, acts = scenario(seed)
    df = BARS.iloc[keep]
    want = hold.backtest(df, actions=table(*acts), engine=engine).bars["cash"].tolist()
    live, got, asked, logs = hold.live(engine=engine), [], 0, []
    for a in acts:
        push(live, a[0], a[1], a[2], known=0)
    for j, i in enumerate(keep):
        how = rng.random()
        if j and how < 0.2:
            live = weir.load_state(hold, live.state_bytes(), engine=rng.choice(ENGINES))
            logs.append(None)
        elif j and how < 0.4 and not logs:
            old, live = live, hold.live(engine=engine)
            live.warmup(old.log, actions=table(*acts))
        elif j and how < 0.5:
            got += live.warmup(df.iloc[j:j + 1], actions=table(*acts)).bars["cash"].tolist()
            continue
        try:
            got.append(cash(live, i))
        except MissingActionsError:
            asked += 1
            break
    return got, want[:len(got)], asked


class RandomRestarts(unittest.TestCase):
    def test_each_dividend_once(self):
        asked = 0
        for seed in range(150):
            for engine in ENGINES:
                (got, want, a), _ = quiet(restarts, seed, engine)
                self.assertEqual(got, want, (seed, engine))
                asked += a
        self.assertEqual(asked, 0)  # Python saw every row, and every action was known in time

    @staticmethod
    def differs(seed):
        try:
            (got, want, asked), _ = quiet(restarts, seed, "python")
        except ValueError:
            return True
        return got != want or asked > 0

    def test_planted_bugs(self):
        real_on, real_pay = LiveDividends._on, LiveDividends._pay

        def new_shares(self, instrument, t_us, acts):  # the split after it forgotten
            return sorted(acts)

        def paid_and_kept(self, instrument, done):  # stays pending once paid
            before = list(self.pending.get(instrument, ()))
            real_pay(self, instrument, done)
            if before:
                self.pending[instrument] = before

        def forgotten(self):  # a snapshot without what was paid
            return {**{n: [] for n in ("pending", "applied", "given")}, "gap": [], "settled": []}

        def replayed_as_new(self, instrument, before, t_us, given, due):  # a log's row pays, and nothing is marked paid
            return None
        self.assertFalse(any(self.differs(seed) for seed in range(60)))
        for bug in ({"_on": new_shares}, {"_pay": paid_and_kept}, {"state": forgotten}, {"_replay": replayed_as_new}):
            with mock.patch.multiple(LiveDividends, **bug):
                self.assertTrue(any(self.differs(seed) for seed in range(60)), bug)
        self.assertIs(LiveDividends._on, real_on)


class Memo(unittest.TestCase):
    def test_a_program_without_dividends_writes_none(self):
        class Holder:
            split_memo = b""
        plain, paid = Holder(), Holder()
        LiveSplits(plain).commit(None, 1.0)
        LiveSplits(paid, True).commit(None, 1.0)
        self.assertNotIn(b"cash", plain.split_memo)
        self.assertIn(b'"cash":{"pending":[]', paid.split_memo)

    def test_every_table_comes_back(self):
        class Holder:
            split_memo = b""
        sp = LiveSplits(Holder(), True)
        sp.cash.pending, sp.cash.applied = {None: [(3.0, 1, 0.5)]}, {"A": [(1.0, 0.25)]}
        sp.cash.given, sp.cash.gap, sp.cash.settled = {("A", 1): [(1.0, 2.0, 0.125)]}, {"A": 2.0}, {None: 4.0}
        sp._dump()
        again = LiveSplits(sp._stream, True)
        self.assertEqual(again.cash.saved(), sp.cash.saved())


if __name__ == "__main__":
    unittest.main()
