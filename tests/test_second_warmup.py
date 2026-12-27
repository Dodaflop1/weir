"""An actions table (design 0020) that a live object gets again, in a second ``warmup`` or after ``load_state``: each
split, dividend and roll adjusts the prices once. What is right is one warmup over all the bars, bit for bit.

Before, a table given again applied its rolls and dividends twice, and in a signal its splits too, when all it had
applied was announced at one time; with several announcements it was refused (``known_at`` went back)."""

import os
import random
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import (Orders, Price, Time, Weights, adjusted, as_traded, lag, portfolio, signal, strategy, units)  # noqa: E402
from weir import live as live_module  # noqa: E402

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
N = 12
T = pd.date_range("2024-01-01", periods=N, freq="1D", tz="UTC")
PX = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 16.0, 15.0, 17.0, 18.0])
BARS = pd.DataFrame({c: PX for c in ("open", "high", "low", "close")}, index=T)
LONG = pd.concat({"A": BARS, "B": BARS * 2.0}, names=["i", "t"]).swaplevel().sort_index()
NAMES = {"split": "split", "dividend": "cash", "roll": "roll"}
VALUES = {"split": (2.0, 4.0), "dividend": (0.5, 1.0), "roll": (1.25, 0.5)}


@signal
def yesterday(t: Time, close: Price):
    return as_traded(lag(adjusted(close, dividends=True), 1))


def _orders(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(1.0, stop=as_traded(lag(adjusted(close, dividends=True), 1)) * 0.25)


@portfolio
def book(t: Time, open: Price, close: Price) -> Weights:
    return Weights(as_traded(lag(adjusted(close, dividends=True), 1)) / close * 0.125)


one = strategy(size=units(1), name="one")(_orders)
sleeves = strategy(size=units(1), sleeves=2, name="sleeves")(_orders)
PROGRAMS = {"signal": (yesterday, False), "signal panel": (yesterday, True), "strategy": (one, False),
            "sleeves": (sleeves, True), "portfolio": (book, True)}


def table(acts, panel=False):
    """``acts``: ``(kind, bar, value)``, or with the bar it is announced on."""
    out = pd.DataFrame({"kind": [a[0] for a in acts], "value": [float(a[2]) for a in acts],
                        "effective": pd.DatetimeIndex([T[a[1]] for a in acts], tz="UTC"),
                        "announced": pd.DatetimeIndex([T[a[3] if len(a) > 3 else a[1]] for a in acts], tz="UTC")})
    return pd.concat([out.assign(instrument=n) for n in "AB"], ignore_index=True) if panel else out


def values(res):
    bars = getattr(res, "bars", res)
    return np.asarray(bars, dtype=np.float64).reshape(len(bars), -1)


@strategy(size=units(8), splits=True)
def plain(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(1.0)  # its broker splits, and it doesn't adjust prices


@strategy(size=units(8), splits=True, sleeves=2)
def plain_sleeves(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(1.0)


class Run:
    """A live object of a program, fed in parts."""

    def __init__(self, program, panel, engine):
        self.program, self.panel, self.engine = program, panel, engine
        self.live = program.live(universe=["A", "B"], engine=engine) if panel else program.live(engine=engine)

    def warmup(self, lo, hi, acts):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data = LONG if self.panel else BARS
            data = data.loc[T[lo]:T[hi - 1]] if hi > lo else data.iloc[:0]
            return values(self.live.warmup(data, actions=acts if isinstance(acts, pd.DataFrame)
                                           else table(acts, self.panel)))

    def push(self, kind, at, value, known=None):
        for n in "AB" if self.panel else [None]:
            self.live.event("actions", *([] if n is None else [n]), known_at=T[at if known is None else known],
                            effective=T[at], **{NAMES[kind]: value})

    def reload(self, engine=None):
        old = self.live
        more = dict(universe=["A", "B"], instruments=old.instruments, listing=old.listing, t=old._last_t) \
            if self.panel else {}
        self.live = weir.load_state(self.program, old.state_bytes(), engine=engine or self.engine, **more)


def once(program, panel, engine, acts):
    return Run(program, panel, engine).warmup(0, N, acts)


def every(kinds=tuple(NAMES)):
    for name, (program, panel) in PROGRAMS.items():
        for kind in kinds:
            for engine in ENGINES:
                yield name, program, panel, kind, engine


class AWholeTableAgain(unittest.TestCase):
    def test_the_hand_case(self):
        # one action on the third bar, a warmup of five bars and one of the rest: yesterday's 14.0 is 14.0
        for kind in NAMES:
            for engine in ENGINES:
                with self.subTest(kind=kind, engine=engine):
                    run, acts = Run(yesterday, False, engine), [(kind, 2, VALUES[kind][0])]
                    run.warmup(0, 5, acts)
                    self.assertEqual(run.warmup(5, N, acts)[0, 0], 14.0)

    def test_every_program_in_parts(self):
        for name, program, panel, kind, engine in every():
            v, w = VALUES[kind]
            for acts in ([(kind, 2, v)], [(kind, 2, v), (kind, 4, w)], [(kind, 2, v), (kind, 9, w)],
                         [(kind, 3, v, 1), (kind, 7, w, 2)], [(kind, 2, v, 6)], [(kind, 0, v), (kind, 2, w)]):
                want = once(program, panel, engine, acts)
                for restore in (False, True):
                    with self.subTest(program=name, kind=kind, engine=engine, acts=acts, restore=restore):
                        run, got = Run(program, panel, engine), []
                        for lo, hi in ((0, 1), (1, 5), (5, 8), (8, N)):
                            got.append(run.warmup(lo, hi, acts))
                            if restore:
                                run.reload(ENGINES[hi % len(ENGINES)])
                        np.testing.assert_array_equal(np.concatenate(got), want)

    def test_a_table_with_new_rows(self):
        for name, program, panel, kind, engine in every():
            v, w = VALUES[kind]
            final = [(kind, 2, v), (kind, 8, w)]
            with self.subTest(program=name, kind=kind, engine=engine):
                run = Run(program, panel, engine)
                run.warmup(0, 5, final[:1])
                np.testing.assert_array_equal(run.warmup(5, N, final), once(program, panel, engine, final)[
                    (5 * (2 if panel else 1)):])

    def test_pushed_and_then_in_the_table(self):
        for name, program, panel, kind, engine in every():
            v = VALUES[kind][0]
            for at in (3, 8):  # applied by the second warmup, or still waiting
                for restore in (False, True):
                    with self.subTest(program=name, kind=kind, engine=engine, at=at, restore=restore):
                        run = Run(program, panel, engine)
                        run.warmup(0, 2, [])
                        run.push(kind, at, v, known=2)
                        run.warmup(2, 5, [])
                        if restore:
                            run.reload()
                        got = run.warmup(5, N, [(kind, at, v, 2)])
                        np.testing.assert_array_equal(got, once(program, panel, engine, [(kind, at, v, 2)])[-len(got):])

    def test_pushed_before_any_row(self):
        for name, program, panel, kind, engine in every():
            for restore in (False, True):
                with self.subTest(program=name, kind=kind, engine=engine, restore=restore):
                    run, v = Run(program, panel, engine), VALUES[kind][0]
                    run.push(kind, 3, v, known=0)
                    if restore:
                        run.reload()
                    np.testing.assert_array_equal(run.warmup(0, N, [(kind, 3, v, 0)]),
                                                  once(program, panel, engine, [(kind, 3, v, 0)]))

    def test_one_push_with_two_parts(self):
        # a split and a dividend pushed as one action are two rows of the table
        for engine in ENGINES:
            run = Run(yesterday, False, engine)
            run.warmup(0, 2, [])
            run.live.event("actions", known_at=T[2], effective=T[2], split=2.0, cash=0.5)
            run.warmup(2, 5, [])
            acts = [("split", 2, 2.0), ("dividend", 2, 0.5)]
            np.testing.assert_array_equal(run.warmup(5, N, acts), once(yesterday, False, engine, acts)[5:])

    def test_a_row_the_table_really_gives_twice(self):
        # two equal dividends on one date are both paid (§11), once each
        acts = [("dividend", 2, 0.5)] * 2
        for name, (program, panel) in PROGRAMS.items():
            run = Run(program, panel, "python")
            got = np.concatenate([run.warmup(0, 5, acts), run.warmup(5, N, acts)])
            np.testing.assert_array_equal(got, once(program, panel, "python", acts), name)
            self.assertFalse(np.array_equal(got, once(program, panel, "python", acts[:1]), equal_nan=True), name)

    def test_a_state_that_rust_ran_on(self):
        for engine in ENGINES:
            prog = yesterday._program(weir.compiler._engine(engine, yesterday.ir))
            acts = [("roll", 2, 1.25), ("dividend", 3, 0.5)]
            run = Run(yesterday, False, engine)
            run.warmup(0, 2, acts)
            stream = prog.restore(run.live.state_bytes())
            for i in range(2, 5):
                stream.update_all([float(T[i].value // 1000), PX[i]])
            run.live = weir.load_state(yesterday, stream.snapshot(), engine=engine)
            np.testing.assert_array_equal(run.warmup(5, N, acts), once(yesterday, False, engine, acts)[5:])

    def test_the_event_log_lists_each_once_and_the_state_is_the_same(self):
        acts = [("split", 2, 2.0), ("dividend", 3, 0.5), ("roll", 9, 1.25, 1)]
        for name, (program, panel) in PROGRAMS.items():
            with self.subTest(program=name):
                run, whole = Run(program, panel, "python"), Run(program, panel, "python")
                whole.warmup(0, N, acts)
                for lo, hi in ((0, 5), (5, 8), (8, N)):
                    run.warmup(lo, hi, acts)
                pd.testing.assert_frame_equal(run.live.event_log["actions"].drop(columns="seq"),
                                              whole.live.event_log["actions"].drop(columns="seq"))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    again = program.backtest(run.live.log, **run.live.event_log, engine="python")
                np.testing.assert_array_equal(values(again), once(program, panel, "python", acts))


class NotToldYet(unittest.TestCase):
    """An action of the past that the live object was never given can't be put on rows already processed."""

    def test_it_is_late_as_a_push_is(self):
        for name, program, panel, kind, engine in every():
            v, w = VALUES[kind]
            with self.subTest(program=name, kind=kind, engine=engine):
                run, pushed = Run(program, panel, engine), Run(program, panel, engine)
                run.warmup(0, 5, [(kind, 2, v)])
                pushed.warmup(0, 5, [(kind, 2, v)])
                with self.assertWarnsRegex(weir.WeirWarning, "W0917"):
                    data = LONG if panel else BARS
                    got = values(run.live.warmup(data.loc[T[5]:], actions=table([(kind, 2, v), (kind, 3, w)], panel)))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pushed.push(kind, 3, w)
                np.testing.assert_array_equal(got, pushed.warmup(5, N, []))

    def test_a_corrected_value_or_date_is_refused(self):
        for name, program, panel, kind, engine in every():
            v, w = VALUES[kind]
            for wrong in ([(kind, 2, w)], [(kind, 3, v)]):
                with self.subTest(program=name, kind=kind, engine=engine, wrong=wrong):
                    run = Run(program, panel, engine)
                    run.warmup(0, 5, [(kind, 2, v)])
                    before = run.live.state_bytes()
                    with self.assertRaisesRegex(ValueError, f"the {kind} of .* isn't what was applied.*new live object"):
                        run.warmup(5, N, wrong)
                    self.assertEqual(run.live.state_bytes(), before)
                    np.testing.assert_array_equal(run.warmup(5, N, [(kind, 2, v)]),
                                                  once(program, panel, engine, [(kind, 2, v)])[5 * (1 + panel):])

    def test_after_a_restart(self):
        # splits and rolls: the state's products contradict the table. It says nothing of a dividend's amount
        for name, program, panel, kind, engine in every(("split", "roll")):
            v, w = VALUES[kind]
            with self.subTest(program=name, kind=kind, engine=engine):
                run = Run(program, panel, engine)
                run.warmup(0, 5, [(kind, 2, v)])
                run.reload()
                with self.assertRaisesRegex(ValueError, f"the {kind} of .*(may have been applied|isn't what was)"):
                    run.warmup(5, N, [(kind, 2, w)])

    def test_a_missed_action_is_never_dropped_in_silence(self):
        # after a restart the state has only totals: a table with just a missed split of the same ratio isn't the one
        # that was applied, as it was announced later. It is refused; the whole table with it applies it, late
        for name, program, panel, kind, engine in every(("split", "roll")):
            if kind == "split" and name not in ("signal", "signal panel"):
                continue  # Python's own record names the splits applied
            v = VALUES[kind][0]
            with self.subTest(program=name, kind=kind, engine=engine):
                run = Run(program, panel, engine)
                run.warmup(0, 5, [(kind, 2, v)])
                run.reload()
                before = run.live.state_bytes()
                with self.assertRaisesRegex(ValueError, f"the {kind} of .*may have been applied"):
                    run.warmup(5, N, [(kind, 3, v)])
                self.assertEqual(run.live.state_bytes(), before)
                pushed = Run(program, panel, engine)
                pushed.warmup(0, 5, [(kind, 2, v)])
                pushed.push(kind, 3, v)
                with self.assertWarnsRegex(weir.WeirWarning, "W0917"):
                    data = LONG if panel else BARS
                    got = values(run.live.warmup(data.loc[T[5]:], actions=table([(kind, 2, v), (kind, 3, v)], panel)))
                np.testing.assert_array_equal(got, pushed.warmup(5, N, []))

    def test_a_split_and_its_reverse_missed_together(self):
        # their product is 1, as if nothing were missing: both are late all the same
        run = Run(yesterday, False, "python")
        run.warmup(0, 5, [])
        with self.assertWarnsRegex(weir.WeirWarning, "W0917"):
            run.live.warmup(BARS.iloc[5:], actions=table([("split", 2, 2.0), ("split", 3, 0.5)]))
        self.assertEqual(sorted(run.live.event_log["actions"]["split"]), [0.5, 2.0])

    def test_a_dividend_newer_than_the_restored_state(self):
        # announced after the last one the state had been given: it can't have been applied
        run = Run(yesterday, False, "python")
        run.warmup(0, 5, [("dividend", 2, 0.5)])
        run.reload()
        acts = [("dividend", 2, 0.5), ("dividend", 3, 1.0)]
        with self.assertWarnsRegex(weir.WeirWarning, "W0917"):
            got = values(run.live.warmup(BARS.iloc[5:], actions=table(acts)))
        self.assertAlmostEqual(got[0, 0], 13.0)

    def test_the_table_is_still_checked(self):
        run = Run(yesterday, False, "python")
        run.warmup(0, 5, [("split", 2, 2.0)])
        with self.assertRaisesRegex(ValueError, "2 instruments"):
            run.warmup(5, N, table([("split", 2, 2.0)], panel=True))
        run = Run(yesterday, True, "python")
        run.warmup(0, 5, [("split", 2, 2.0)])
        with self.assertRaisesRegex(KeyError, "`instrument` column"):
            run.warmup(5, N, table([("split", 2, 2.0)]))


class StillToCome(unittest.TestCase):
    """A split or a roll given and not yet effective, that a later table gives with another date or value."""

    CASES = [*[(n, p, panel, k) for n, (p, panel) in PROGRAMS.items() for k in ("split", "roll")],
             ("splits only", plain, False, "split"), ("splits only, sleeves", plain_sleeves, True, "split")]

    def test_postponed_or_with_another_value(self):
        for name, program, panel, kind in self.CASES:
            v, w = VALUES[kind]
            for engine in ENGINES:
                for new in ((kind, 9, v, 4), (kind, 8, w, 4), (kind, 6, v, 4)):
                    for restore in (False, True):
                        for push in (False, True):
                            with self.subTest(program=name, kind=kind, engine=engine, new=new, restore=restore, push=push):
                                run = Run(program, panel, engine)
                                run.warmup(0, 3, [] if push else [(kind, 8, v, 2)])
                                if push:
                                    run.push(kind, 8, v, known=2)
                                if restore:
                                    run.reload()
                                before = run.live.state_bytes()
                                with self.assertRaisesRegex(ValueError, f"the {kind} of .* is still to come"):
                                    run.warmup(3, N, [new])
                                self.assertEqual(run.live.state_bytes(), before)

    def test_what_is_no_correction(self):
        # a table of new rows alone, and one without an action pushed: the one waiting applies once, with the new ones
        for name, program, panel, kind in self.CASES:
            v, w = VALUES[kind]
            for engine in ENGINES:
                for new in ([], [(kind, 10, w, 4)]):
                    with self.subTest(program=name, kind=kind, engine=engine, new=new):
                        run = Run(program, panel, engine)
                        run.warmup(0, 3, [])
                        run.push(kind, 8, v, known=2)
                        np.testing.assert_array_equal(run.warmup(3, N, new), once(
                            program, panel, engine, [(kind, 8, v, 2), *new])[3 * (1 + panel):])

    def test_dividends_are_not_refused(self):
        # two on one day, and one amount every quarter, are usual: both count
        for new in (("dividend", 8, 1.0, 4), ("dividend", 10, 0.5, 4)):
            for name, (program, panel) in PROGRAMS.items():
                run = Run(program, panel, "python")
                run.warmup(0, 3, [("dividend", 8, 0.5, 2)])
                np.testing.assert_array_equal(run.warmup(3, N, [new]), once(
                    program, panel, "python", [("dividend", 8, 0.5, 2), new])[3 * (1 + panel):], name)


class AppliedAndCorrected(unittest.TestCase):
    """A split or a roll that rows already processed applied, that a later table gives with another value or date: also
    announced anew, and in a program that only splits."""

    SPLITS_ONLY = (("splits only", plain, False), ("splits only, sleeves", plain_sleeves, True))
    # after a restart only Python's record of a strategy's or portfolio's splits names what was applied
    KNOWN = [*SPLITS_ONLY, *[(n, *PROGRAMS[n]) for n in ("strategy", "sleeves", "portfolio")]]

    def fed(self, program, panel, engine, acts, restore, hi=5):
        run = Run(program, panel, engine)
        run.warmup(0, hi, acts)
        if restore:
            run.reload()
        return run

    def test_it_is_refused(self):
        for restore in (False, True):
            cases = [(n, p, panel, "split") for n, p, panel in self.KNOWN]
            if not restore:
                cases += [(n, p, panel, "roll") for n, (p, panel) in PROGRAMS.items()]
                cases += [(n, *PROGRAMS[n], "split") for n in ("signal", "signal panel")]
            for name, program, panel, kind in cases:
                v, w = VALUES[kind]
                for engine in ENGINES:
                    for new in ((kind, 3, w), (kind, 3, w, 7), (kind, 4, v)):
                        with self.subTest(program=name, kind=kind, engine=engine, new=new, restore=restore):
                            run = self.fed(program, panel, engine, [(kind, 3, v)], restore)
                            before = run.live.state_bytes()
                            with self.assertRaisesRegex(ValueError, f"the {kind} of .* isn't what was applied"):
                                run.warmup(5, N, [new])
                            self.assertEqual(run.live.state_bytes(), before)

    def test_giving_both_is_the_way_on(self):
        # two real splits on one day, the second announced later: the table with both is taken, and each applies once
        for name, program, panel in self.SPLITS_ONLY:
            for engine in ENGINES:
                run = self.fed(program, panel, engine, [("split", 3, 2.0)], False)
                got = run.warmup(5, N, [("split", 3, 2.0), ("split", 3, 1.5, 4)])
                self.assertEqual(run.live.log["_split"].groupby(level=1).prod().tolist() if panel
                                 else [run.live.log["_split"].prod()], [3.0] * (1 + panel), name)
                self.assertEqual(len(got), 7 * (1 + panel))

    def test_what_is_no_correction(self):
        # a table of new rows alone, with the ratio of last time; the whole table; one split of before the first row
        for name, program, panel in self.KNOWN:
            for engine in ENGINES:
                for restore in (False, True):
                    for first, then, whole in (
                            ([("split", 3, 2.0)], [("split", 9, 2.0)], [("split", 3, 2.0), ("split", 9, 2.0)]),
                            ([("split", 3, 2.0)], [("split", 9, 2.0, 6)], [("split", 3, 2.0), ("split", 9, 2.0, 6)]),
                            ([("split", 3, 2.0)], [("split", 3, 2.0), ("split", 9, 2.0)],
                             [("split", 3, 2.0), ("split", 9, 2.0)]),
                            ([("split", 0, 2.0)], [("split", 0, 4.0), ("split", 8, 2.0)], [("split", 8, 2.0)]),
                            ([("split", 3, 2.0)], [], [("split", 3, 2.0)])):
                        with self.subTest(program=name, engine=engine, restore=restore, first=first, then=then):
                            run = self.fed(program, panel, engine, first, restore)
                            got = run.warmup(5, N, then)
                            np.testing.assert_array_equal(got, once(program, panel, engine, whole)[5 * (1 + panel):])


def in_parts(seed, engine):
    """Random actions, announced early or late, and random cuts, restarts and updates: next to one warmup."""
    rng = random.Random(seed)
    program, panel = PROGRAMS[rng.choice(list(PROGRAMS))]
    acts = []
    for _ in range(rng.randint(1, 5)):
        kind, at = rng.choice(list(NAMES)), rng.randrange(N)
        acts.append((kind, at, rng.choice(VALUES[kind]), max(0, min(N - 1, at + rng.randint(-4, 2)))))
    run, got, lo = Run(program, panel, engine), [], 0
    while lo < N:
        hi = min(N, lo + rng.randint(1, 4))
        got.append(run.warmup(lo, hi, acts))
        lo = hi
        if rng.random() < 0.4:
            run.reload(rng.choice(ENGINES))
    return np.array_equal(np.concatenate(got), once(program, panel, engine, acts), equal_nan=True)


class RandomParts(unittest.TestCase):
    def test_each_action_once(self):
        for seed in range(150):
            for engine in ENGINES:
                self.assertTrue(in_parts(seed, engine), (seed, engine))

    def test_planted_bugs(self):
        """The table as it is given, one that looks at splits only, and one that forgets what a state had applied."""
        real = live_module.untold

        def splits_only(live, ev):
            new = real(live, ev)
            return ev if len(new) == len(ev) else ev[(ev["split"] == 1.0) | ev.index.isin(new.index)]

        def differs(seed):
            try:
                return not in_parts(seed, "python")
            except ValueError:
                return True
        at = lambda self, live, k, instrument: (-np.inf, -np.inf, [])  # noqa: E731
        for name, bug in {"as given": mock.patch.object(live_module, "untold", lambda live, ev: ev),
                          "splits only": mock.patch.object(live_module, "untold", splits_only),
                          "no state": mock.patch.object(live_module.LiveEvents, "restored_at", at)}.items():
            with bug:
                self.assertTrue(any(differs(seed) for seed in range(40)), name)


if __name__ == "__main__":
    unittest.main()
