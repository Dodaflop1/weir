"""A live object that goes on from rows it didn't see: state that Rust or C ran on (they give ``_split`` themselves and
don't write the splits memo), and updates without the bar's time.

A split is applied once or the row is refused, never skipped or applied twice in silence."""

import json
import os
import random
import sys
import time
import unittest
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import (Events, Orders, Price, Time, Weights, adjusted, lag, portfolio, strategy, units, where)  # noqa: E402
from weir.orders import MissingActionsError  # noqa: E402

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
T = pd.date_range("2024-06-03", periods=7, freq="1D", tz="UTC")
PX = np.array([100.0, 101.0, 102.0, 51.0, 52.0, 53.0, 54.0])  # a 2-for-1 split on the fourth bar
BARS = pd.DataFrame({"open": PX, "high": PX + 1.0, "low": PX - 1.0, "close": PX}, index=T)
ACTIONS = pd.DataFrame({"known_at": [T[1]], "effective": [T[3]], "split": [2.0], "cash": [0.0], "roll": [1.0]})
PUSH = {"known_at": T[1], "effective": T[3], "split": 2.0}


@strategy(size=units(10), splits=True)
def hold(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(where(close > 0.0 * close, 1.0, 0.0))


@strategy(size=units(10), splits=True, sleeves=2)
def hold_panel(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(where(close > 0.0 * close, 1.0, 0.0))


@portfolio(splits=True)
def half(open: Price, close: Price) -> Weights:
    return Weights(where(close > 0.0 * close, 0.5, 0.0))


def row(i):
    return BARS.iloc[i].to_dict()


def equity(live, i, **more):
    return live.update(t=T[i], **row(i), **more).values["equity"]


def elsewhere(program, engine, rows, state=None):
    """The state after ``rows`` (every input, ``_split`` included) run as a Rust or C process runs them: on the
    engine's stream itself, which keeps the memo it was given and writes none."""
    prog = program._program(weir.compiler._engine(engine, program.ir))
    stream = prog.stream() if state is None else prog.restore(state)
    for r in rows:
        stream.update_all([float(v) for v in r])
    return stream.snapshot()


class SplitsAfterAHandover(unittest.TestCase):
    def setUp(self):
        self.want = hold.backtest(BARS, actions=ACTIONS).bars["equity"].tolist()

    def test_a_split_due_on_the_first_row_after_rust_is_not_skipped(self):
        for engine in ENGINES:
            with self.subTest(engine=engine):
                state = elsewhere(hold, engine, [[*BARS.iloc[i], 1.0] for i in range(3)])
                live = weir.load_state(hold, state, engine=engine)
                live.event("actions", **PUSH)
                with self.assertRaisesRegex(MissingActionsError, "Pass `_split=`"):
                    equity(live, 3)
                got = [equity(live, 3, _split=2.0)] + [equity(live, i) for i in range(4, 7)]
                self.assertEqual(got, self.want[3:])

    def test_a_split_due_later_needs_nothing_more(self):
        for engine in ENGINES:
            with self.subTest(engine=engine):
                live = weir.load_state(hold, elsewhere(hold, engine, [[*BARS.iloc[i], 1.0] for i in range(2)]),
                                       engine=engine)
                live.event("actions", **PUSH)
                self.assertEqual([equity(live, i) for i in range(2, 7)], self.want[2:])

    def test_a_split_rust_applied_is_not_applied_again(self):
        for engine in ENGINES:
            with self.subTest(engine=engine):
                live = hold.live(engine=engine)
                for i in range(2):
                    equity(live, i)
                live.event("actions", **PUSH)
                rows = [[*BARS.iloc[i], 2.0 if i == 3 else 1.0] for i in range(2, 5)]
                live = weir.load_state(hold, elsewhere(hold, engine, rows, live.state_bytes()), engine=engine)
                with self.assertRaises(MissingActionsError):
                    equity(live, 5)
                live = weir.load_state(hold, live.state_bytes(), engine=engine)  # still unsure after a restart
                with self.assertRaises(MissingActionsError):
                    equity(live, 5)
                self.assertEqual([equity(live, 5, _split=1.0), equity(live, 6)], self.want[5:])

    def test_rows_without_their_time(self):
        def updates(live):
            for i in range(3):
                live.update(**row(i), _split=1.0)

        def positions(live):
            for i in range(3):
                live.update(*BARS.iloc[i], 1.0)

        def warmup(live):
            live.warmup(BARS.iloc[:3].assign(_split=1.0).reset_index(drop=True))

        for engine in ENGINES:
            for feed in (updates, positions, warmup):
                with self.subTest(engine=engine, feed=feed.__name__):
                    live = hold.live(engine=engine)
                    feed(live)
                    live.event("actions", **PUSH)
                    with self.assertRaises(MissingActionsError):
                        equity(live, 3)
                    got = [equity(live, 3, _split=2.0)] + [equity(live, i) for i in range(4, 7)]
                    self.assertEqual(got, self.want[3:])

    def test_a_panel_and_a_portfolio(self):
        long = pd.concat([BARS.assign(instrument=n) for n in ("A", "B")]).set_index("instrument", append=True)
        long = long.sort_index()
        table = ACTIONS.assign(instrument="A")
        long.loc[(slice(None), "B"), :] = 100.0  # B has no split
        for program, names in ((hold_panel, ["open", "high", "low", "close"]), (half, ["open", "close"])):
            want = program.backtest(long[names], actions=table).bars
            for engine in ENGINES:
                with self.subTest(program=program.name, engine=engine):
                    first = program.live(universe=["A", "B"], engine=engine)
                    rows = [{n: long.loc[(t, n), names].to_dict() for n in ("A", "B")} for t in T]
                    for i in range(3):
                        first.update(T[i], {n: {**r, "_split": 1.0} for n, r in rows[i].items()})
                    first._stream.split_memo = b""  # as Rust and C leave it
                    live = weir.load_state(program, first.state_bytes(), universe=["A", "B"], engine=engine,
                                           instruments=first.instruments, t=T[2])
                    live.event("actions", "A", **PUSH)
                    with self.assertRaisesRegex(MissingActionsError, "of `A`"):
                        live.update(T[3], rows[3])
                    rows[3]["A"]["_split"] = 2.0
                    for i in range(3, 7):
                        step = live.update(T[i], rows[i])
                        got = step.equity
                        col = "account_equity" if program is hold_panel else "equity"
                        self.assertEqual(got, want.loc[(T[i], "B"), col])

    def test_an_empty_cross_section_is_no_gap(self):
        live = hold_panel.live(universe=["A"])
        live.event("actions", "A", **PUSH)
        live.update(T[0], {"A": row(0)})
        live.update(T[1], {"A": row(1)})
        live.update(T[2], {})
        live = weir.load_state(hold_panel, live.state_bytes(), universe=["A"], instruments=["A"], t=T[2])
        self.assertEqual(live.update(T[3], {"A": row(3)})["A"].values["position"], 20.0)

    def test_state_saved_by_0_8_1(self):
        """Its memo doesn't count rows: it loads, and only a split due on the very first row needs ``_split``."""
        for engine in ENGINES:
            for stop in range(1, 7):
                with self.subTest(engine=engine, stop=stop):
                    live = hold.live(engine=engine)
                    for i in range(stop):
                        if i == 1:
                            live.event("actions", **PUSH)
                        equity(live, i)
                    memo = json.loads(live._stream.split_memo)
                    del memo["rows"], memo["unsure"]
                    live._stream.split_memo = json.dumps(memo, separators=(",", ":")).encode()
                    live = weir.load_state(hold, live.state_bytes(), engine=engine)
                    if stop == 1:
                        live.event("actions", **PUSH)
                    if stop == 3:
                        with self.assertRaises(MissingActionsError):
                            equity(live, 3)
                    got = [equity(live, i, **({"_split": 2.0} if i == stop == 3 else {})) for i in range(stop, 7)]
                    self.assertEqual(got, self.want[stop:])


class RoundTrips(unittest.TestCase):
    """Python runs to bar ``a``, Rust to bar ``b``, then Python again, for every ``a <= b`` around a split: each step is
    the backtest's, or the row is refused and, given its ``_split``, is the backtest's."""

    SPLIT = [1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0]

    def check(self, step, want, a, b):
        refused = []
        for i in range(b, 7):
            try:
                got = step(i, False)
            except MissingActionsError:
                refused.append(i)
                got = step(i, True)
            self.assertEqual(got, want[i], (a, b, i))
        self.assertIn(refused, ([], [b]))
        # due by the first row after rows Python didn't see, and not applied before them: the one case it can't know
        self.assertEqual(refused, [b] if a <= 3 <= b < 7 and a < b else [])

    def test_one_instrument(self):
        want = hold.backtest(BARS, actions=ACTIONS).bars["equity"].tolist()
        for engine in ENGINES:
            for a in range(8):
                for b in range(a, 8):
                    live = hold.live(engine=engine)
                    if a == 0:
                        live.event("actions", **PUSH)
                    for i in range(a):
                        if i == 0:
                            live.event("actions", **PUSH)
                        equity(live, i)
                    rows = [[*BARS.iloc[i], self.SPLIT[i]] for i in range(a, b)]
                    live = weir.load_state(hold, elsewhere(hold, engine, rows, live.state_bytes()), engine=engine)
                    with self.subTest(engine=engine, a=a, b=b):
                        self.check(lambda i, give: equity(live, i, **({"_split": self.SPLIT[i]} if give else {})),
                                   want, a, b)

    def test_sleeves_and_a_portfolio(self):
        """Two instruments, one with the split; the engine's own panel stream runs the middle, as Rust does."""
        names = ["A", "B"]
        for program, cols in ((hold_panel, ["open", "high", "low", "close"]), (half, ["open", "close"])):
            long = pd.concat([BARS.assign(instrument=n) for n in names]).set_index("instrument", append=True)
            long = long.sort_index()[cols]
            long.loc[(slice(None), "B"), :] = 100.0
            col = "account_equity" if program is hold_panel else "equity"
            want = program.backtest(long, actions=ACTIONS.assign(instrument="A")).bars[col].xs("B", level=1).tolist()
            rows = [{n: long.loc[(t, n)].to_dict() for n in names} for t in T]
            inputs = [n for n, _ in program.inputs]
            for engine in ENGINES:
                for a in range(1, 8):
                    for b in range(a, 8):
                        live = program.live(universe=names, engine=engine)
                        live.event("actions", "A", **PUSH)
                        for i in range(a):
                            live.update(T[i], rows[i])
                        stream = live._stream
                        for i in range(a, b):
                            full = [{**rows[i][n], "_split": self.SPLIT[i] if n == "A" else 1.0, "_delist": 0.0}
                                    for n in names]
                            stream.update(np.array([[r[c] for c in inputs] for r in full]), np.ones(2, dtype=bool))
                        live = weir.load_state(program, stream.snapshot(), universe=names, engine=engine,
                                               instruments=names, t=T[b - 1])

                        def step(i, give):
                            r = {n: dict(v) for n, v in rows[i].items()}
                            if give:
                                r["A"]["_split"] = self.SPLIT[i]
                            return live.update(T[i], r).equity
                        with self.subTest(program=program.name, engine=engine, a=a, b=b):
                            self.check(step, want, a, b)


class InstrumentNames(unittest.TestCase):
    """A row must never be taken and its step then lost because the snapshot can't write an instrument's name."""

    def test_numpy_labels_and_tuples_run_and_restore(self):
        for names in (np.array([1, 2]), np.array(["A", "B"]), [("X", 1), ("Y", 2)]):
            for engine in ENGINES:
                with self.subTest(names=str(names), engine=engine):
                    names = list(names)
                    live = hold_panel.live(universe=names, engine=engine)
                    live.update(T[0], {n: row(0) for n in names})
                    live.event("actions", names[0], **PUSH)
                    live = weir.load_state(hold_panel, live.state_bytes(), universe=names, engine=engine,
                                           instruments=live.instruments, t=T[0])
                    for i in range(1, 4):
                        step = live.update(T[i], {n: row(i) for n in names})
                    self.assertEqual([step[n].values["position"] for n in names], [20.0, 10.0])

    def test_other_labels_are_refused_before_a_row(self):
        with self.assertRaisesRegex(ValueError, "its live state names each instrument"):
            hold_panel.live(universe=[pd.Timestamp("2024-01-01")])
        live = hold_panel.live(universe=["A"])
        with self.assertRaisesRegex(ValueError, "its live state names each instrument"):
            live.add(pd.Timestamp("2024-01-01"))
        self.assertEqual(live.universe, ["A"])


@strategy(size=units(10))
def adjusts(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
    a = adjusted(close)
    return Orders(where(a / lag(a, 1) < 100.0, 1.0, 1.0))


@strategy(size=units(10), sleeves=2)
def adjusts_panel(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
    a = adjusted(close)
    return Orders(where(a / lag(a, 1) < 100.0, 1.0, 1.0))


def raw(live, k, known, eff, q, lane=None):
    """An action pushed to the engine alone, as ``Stream::push_event`` or ``weir_stream_push_event`` does."""
    stamp = lambda t: float(pd.Timestamp(t).as_unit("us").value // 1000)  # noqa: E731
    values = [stamp(eff), q, 0.0, 1.0, float("nan"), float("nan"), stamp(known), float("nan")]
    if lane is None:
        live._stream.push_event(k, stamp(known), values)
    else:
        live._stream.push_event(k, lane, stamp(known), values)


class AdjustingPrograms(unittest.TestCase):
    """The engine holds these programs' actions itself, so after a handover nothing has to be asked: a split announced
    to Rust before it is applied once, and pushing it again is a repeat."""

    def rust(self, live, rows, given, program=adjusts):
        """Bars ``rows`` as Rust runs them, on the stream of ``live``, with the ``_split`` of ``given``."""
        for i in rows:
            v = {**row(i), "t": float(T[i].as_unit("us").value // 1000), "_split": given.get(i, 1.0)}
            live._stream.update_all([float(v[n]) for n, _ in program.inputs])
        return live._stream.snapshot()

    def test_a_split_announced_to_rust_is_applied_once(self):
        want = adjusts.backtest(BARS, actions=ACTIONS).bars["equity"].tolist()
        for engine in ENGINES:
            for start in (2, 3, 4, 6):  # the bar Python goes on from
                with self.subTest(engine=engine, start=start):
                    first = adjusts.live(engine=engine, clock=lambda: 0.0)
                    raw(first, 0, T[1], T[3], 2.0)
                    state = self.rust(first, range(start), {3: 2.0})
                    live = weir.load_state(adjusts, state, engine=engine, clock=lambda: 0.0)
                    if start <= 3:
                        with self.assertWarnsRegex(weir.WeirWarning, "W0219"):
                            live.event("actions", **PUSH)
                    self.assertEqual([equity(live, i) for i in range(start, 7)], want[start:])
                    kernel = weir.load_state(adjusts, live.state_bytes(), engine="python")._stream.adjust_state()
                    self.assertEqual(kernel.q, 2.0)

    def test_a_split_pushed_in_rust_with_no_row_after_it(self):
        """The memo knows of every row then, but not of the split."""
        want = adjusts.backtest(BARS, actions=ACTIONS).bars["equity"].tolist()
        for engine in ENGINES:
            for start in (0, 1, 2, 3):
                for again in (False, True):
                    with self.subTest(engine=engine, start=start, again=again):
                        first = adjusts.live(engine=engine, clock=lambda: 0.0)
                        for i in range(start):
                            equity(first, i)
                        raw(first, 0, T[1], T[3], 2.0)
                        live = weir.load_state(adjusts, first.state_bytes(), engine=engine, clock=lambda: 0.0)
                        if again:
                            with self.assertWarnsRegex(weir.WeirWarning, "W0219"):
                                live.event("actions", **PUSH)
                        self.assertEqual([equity(live, i) for i in range(start, 7)], want[start:])
                        kernel = weir.load_state(adjusts, live.state_bytes(), engine="python")._stream.adjust_state()
                        self.assertEqual(kernel.q, 2.0)

    def test_a_late_split_pushed_in_rust_is_asked_about(self):
        """Effective on a row already processed, whose given `_split` may have had it."""
        for engine in ENGINES:
            with self.subTest(engine=engine):
                first = adjusts.live(engine=engine, clock=lambda: 0.0)
                for i in range(5):
                    equity(first, i, _split=2.0 if i == 3 else 1.0)
                raw(first, 0, T[4], T[3], 2.0)
                live = weir.load_state(adjusts, first.state_bytes(), engine=engine, clock=lambda: 0.0)
                with self.assertRaisesRegex(MissingActionsError, "whether the split of 2"):
                    equity(live, 5)
                want = adjusts.backtest(BARS, actions=ACTIONS).bars["equity"].tolist()
                self.assertEqual([equity(live, 5, _split=1.0), equity(live, 6)], want[5:])

    def test_a_split_before_the_first_row_is_not_asked_about(self):
        """Pushed in Rust after that row: the engine ignores it, and so does the account."""
        for engine in ENGINES:
            with self.subTest(engine=engine):
                first = adjusts.live(engine=engine, clock=lambda: 0.0)
                for i in range(2):
                    equity(first, i)
                raw(first, 0, T[1], T[0], 5.0)
                live = weir.load_state(adjusts, first.state_bytes(), engine=engine, clock=lambda: 0.0)
                equity(live, 2)
                equity(live, 3)
                self.assertEqual(live.log["_split"].tolist(), [1.0, 1.0])

    def test_a_table_given_twice_then_saved(self):
        """A warmup in parts, each with the same table: the engine holds the split twice, the account has it once."""
        long = pd.concat([BARS.assign(instrument=n) for n in ("A", "B")]).set_index("instrument", append=True)
        long = long.sort_index()
        late = {"known_at": [T[1]], "effective": [T[5]]}
        for program in (adjusts, adjusts_panel, half_adjusted):
            for engine in ENGINES:
                with self.subTest(program=program.name, engine=engine):
                    panel = program is not adjusts
                    data = long[["open", "close"]] if program is half_adjusted else long if panel else BARS
                    table = ACTIONS.assign(**late, **({"instrument": "A"} if panel else {}))
                    days = data.index.get_level_values(0)
                    more = {"universe": ["A", "B"]} if panel else {}
                    live = program.live(engine=engine, clock=lambda: 0.0, **more)
                    live.warmup(data[days < T[3]], actions=table)
                    live.warmup(data[(days >= T[3]) & (days < T[5])], actions=table)
                    more = {**more, "instruments": ["A", "B"], "t": T[4]} if panel else {}
                    live = weir.load_state(program, live.state_bytes(), engine=engine, clock=lambda: 0.0, **more)
                    for i in (5, 6):
                        if panel:
                            live.update(T[i], {n: data.loc[(T[i], n)].to_dict() for n in "AB"})
                        else:
                            equity(live, i)
                    used = live.log["_split"]
                    self.assertEqual((used.unstack()["A"] if panel else used).tolist(), [2.0, 1.0])

    def test_python_to_rust_and_back(self):
        want = adjusts.backtest(BARS, actions=ACTIONS).bars["equity"].tolist()
        for engine in ENGINES:
            for a in range(1, 7):
                for b in range(a, 7):
                    with self.subTest(engine=engine, a=a, b=b):
                        live = adjusts.live(engine=engine, clock=lambda: 0.0)
                        live.event("actions", **PUSH)
                        for i in range(a):
                            equity(live, i)
                        live = weir.load_state(adjusts, self.rust(live, range(a, b), {3: 2.0}), engine=engine,
                                               clock=lambda: 0.0)
                        self.assertEqual([equity(live, i) for i in range(b, 7)], want[b:])

    def test_a_panel(self):
        long = pd.concat([BARS.assign(instrument=n) for n in ("A", "B")]).set_index("instrument", append=True)
        long = long.sort_index()
        want = adjusts_panel.backtest(long, actions=ACTIONS.assign(instrument="A")).bars["position"].unstack()
        for engine in ENGINES:
            for start in (2, 3):
                with self.subTest(engine=engine, start=start):
                    first = adjusts_panel.live(universe=["A", "B"], engine=engine, clock=lambda: 0.0)
                    for i in range(start):
                        first.update(T[i], {n: {**row(i), "_split": 1.0} for n in "AB"})
                        if i == 1:
                            raw(first, 0, T[1], T[3], 2.0, lane=0)
                    first._stream.split_memo = b""
                    live = weir.load_state(adjusts_panel, first.state_bytes(), universe=["A", "B"], engine=engine,
                                           instruments=["A", "B"], t=T[start - 1], clock=lambda: 0.0)
                    for i in range(start, 7):
                        step = live.update(T[i], {n: row(i) for n in "AB"})
                        self.assertEqual([step[n].values["position"] for n in "AB"], want.iloc[i].tolist())


class SplitsPushedAgain(unittest.TestCase):
    """A program that adjusts prices, told again of a split that Rust applied without Python knowing it: the engine
    would apply it to the prices once more, so the push is refused."""

    def handed_over(self, engine, start=5):
        first = adjusts.live(engine=engine, clock=lambda: 0.0)
        raw(first, 0, T[1], T[3], 2.0)
        state = AdjustingPrograms().rust(first, range(start), {3: 2.0})
        return weir.load_state(adjusts, state, engine=engine, clock=lambda: 0.0)

    def test_a_split_rust_applied_is_refused(self):
        want = adjusts.backtest(BARS, actions=ACTIONS).bars["equity"].tolist()
        for engine in ENGINES:
            for known in (T[0], T[1]):  # T[0]: the engine alone would say that `known_at` went back
                with self.subTest(engine=engine, known=known):
                    live = self.handed_over(engine)
                    before = live.state_bytes()
                    with self.assertRaisesRegex(ValueError, "already applied splits of 2 in total that Python has no "
                                                            "record of. Push only actions effective after 2024-06-07"):
                        live.event("actions", **{**PUSH, "known_at": known})
                    self.assertEqual(live.state_bytes(), before)
                    self.assertEqual([equity(live, i) for i in (5, 6)], want[5:])

    def test_a_later_split_is_still_taken(self):
        table = pd.concat([ACTIONS, ACTIONS.assign(known_at=T[5], effective=T[6], split=4.0)])
        want = adjusts.backtest(BARS, actions=table).bars["equity"].tolist()
        for engine in ENGINES:
            with self.subTest(engine=engine):
                live = self.handed_over(engine)
                live.event("actions", known_at=T[5], effective=T[6], split=4.0)
                self.assertEqual([equity(live, i) for i in (5, 6)], want[5:])

    def test_a_late_split_python_alone_knows_of_is_taken(self):
        """Nothing ran elsewhere: a split pushed after its row still applies on the next one (W0917)."""
        for engine in ENGINES:
            with self.subTest(engine=engine), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                live = adjusts.live(engine=engine, clock=lambda: 0.0)
                live.event("actions", **PUSH)
                for i in range(5):
                    equity(live, i)
                live.event("actions", known_at=T[4], effective=T[2], split=3.0)
                equity(live, 5)
                self.assertEqual(live.log["_split"].tolist(), [1.0, 1.0, 1.0, 2.0, 1.0, 3.0])
                self.assertTrue(any("W0917" in str(w.message) for w in seen))

    def test_a_split_before_the_first_row_is_absorbed(self):
        for engine in ENGINES:
            with self.subTest(engine=engine):
                live = adjusts.live(engine=engine, clock=lambda: 0.0)
                for i in range(2):
                    equity(live, i)
                live.event("actions", known_at=T[0], effective=T[0], split=5.0)
                equity(live, 2)
                self.assertEqual(live.log["_split"].tolist(), [1.0] * 3)
                live.event("actions", known_at=T[2], effective=T[3], split=2.0)
                with self.assertWarnsRegex(weir.WeirWarning, "W0219"):
                    live.event("actions", known_at=T[2], effective=T[0], split=5.0)
                equity(live, 3)
                kernel = weir.load_state(adjusts, live.state_bytes(), engine="python")._stream.adjust_state()
                self.assertEqual(kernel.q, 2.0)

    def test_a_panel(self):
        for engine in ENGINES:
            with self.subTest(engine=engine):
                first = adjusts_panel.live(universe=["A", "B"], engine=engine, clock=lambda: 0.0)
                for i in range(5):
                    first.update(T[i], {n: {**row(i), "_split": 2.0 if (i, n) == (3, "B") else 1.0} for n in "AB"})
                    if i == 1:
                        raw(first, 0, T[1], T[3], 2.0, lane=1)
                first._stream.split_memo = b""
                live = weir.load_state(adjusts_panel, first.state_bytes(), universe=["A", "B"], engine=engine,
                                       instruments=["A", "B"], t=T[4], clock=lambda: 0.0)
                with self.assertRaisesRegex(ValueError, "of `B`.*already applied splits of 2 in total"):
                    live.event("actions", "B", **PUSH)


@strategy(size=units(10), sleeves=3)
def adjusts_three(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
    a = adjusted(close)
    return Orders(where(a / lag(a, 1) < 100.0, 1.0, 1.0))


@portfolio
def half_adjusted(t: Time, open: Price, close: Price) -> Weights:
    a = adjusted(close)
    return Weights(where(a / lag(a, 1) < 100.0, 0.5, 0.5))


class FirstCallAfterARestore(unittest.TestCase):
    def test_a_row_with_its_own_split_leaves_the_others_known(self):
        """The first call after a restore gives `_split` for every row: the memo is read before it, not after, so the
        instruments it leaves out aren't taken for ones that ran elsewhere."""
        for program in (adjusts_three, half_adjusted, hold_panel):
            names = ["open", "close"] if program is half_adjusted else ["open", "high", "low", "close"]
            rows = lambda i: {n: row(i)[n] for n in names}  # noqa: B023, E731
            for engine in ENGINES:
                with self.subTest(program=program.name, engine=engine):
                    live = program.live(universe=["A", "B"], engine=engine, clock=lambda: 0.0)
                    live.event("actions", "B", **PUSH)
                    for i in range(2):
                        live.update(T[i], {"A": rows(i), "B": rows(i)})
                    live = weir.load_state(program, live.state_bytes(), universe=["A", "B"], engine=engine,
                                           instruments=live.instruments, t=T[1], clock=lambda: 0.0)
                    live.update(T[2], {"A": {**rows(2), "_split": 1.0}})
                    live.update(T[3], {"A": {**rows(3), "_split": 1.0}, "B": rows(3)})
                    self.assertEqual(live.log["_split"].unstack()["B"].tolist()[-1], 2.0)


class RestartsByReplay(unittest.TestCase):
    """`warmup(old.log, ...)` with the actions: the log's rows give their `_split`, and the splits still to come are
    kept for the account as well."""

    def test_one_instrument(self):
        for program in (hold, adjusts):
            for engine in ENGINES:
                want = program.backtest(BARS, actions=ACTIONS).bars["equity"].tolist()
                for n in range(1, 7):
                    with self.subTest(program=program.name, engine=engine, n=n):
                        old = program.live(engine=engine, clock=lambda: 0.0)
                        old.event("actions", **PUSH)
                        for i in range(n):
                            equity(old, i)
                        tables = [{"actions": ACTIONS}] + ([old.event_log] if program is adjusts and n > 1 else [])
                        for table in tables:
                            live = program.live(engine=engine, clock=lambda: 0.0)
                            live.warmup(old.log, **table)
                            with self.assertWarnsRegex(weir.WeirWarning, "W0219"):
                                live.event("actions", **PUSH)
                            self.assertEqual([equity(live, i) for i in range(n, 7)], want[n:])

    def test_sleeves_and_a_portfolio(self):
        long = pd.concat([BARS.assign(instrument=n) for n in ("A", "B")]).set_index("instrument", append=True)
        long = long.sort_index()
        table = ACTIONS.assign(instrument="A")
        for program in (hold_panel, half, adjusts_panel, half_adjusted):
            names = ["open", "close"] if program in (half, half_adjusted) else ["open", "high", "low", "close"]
            bars = program.backtest(long[names], actions=table).bars
            want = bars["account_equity" if "account_equity" in bars else "equity"].xs("B", level=1)
            for engine in ENGINES:
                for n in range(1, 7):
                    with self.subTest(program=program.name, engine=engine, n=n):
                        rows = lambda i: {k: {c: row(i)[c] for c in names} for k in "AB"}  # noqa: B023, E731
                        old = program.live(universe=["A", "B"], engine=engine, clock=lambda: 0.0)
                        old.event("actions", "A", **PUSH)
                        for i in range(n):
                            old.update(T[i], rows(i))
                        live = program.live(universe=["A", "B"], engine=engine, clock=lambda: 0.0)
                        live.warmup(old.log, actions=table)
                        with self.assertWarnsRegex(weir.WeirWarning, "W0219"):
                            live.event("actions", "A", **PUSH)
                        self.assertEqual([live.update(T[i], rows(i)).equity for i in range(n, 7)], want.tolist()[n:])


def price_factor(live, program=adjusts):
    return weir.load_state(program, live.state_bytes(), engine="python")._stream.adjust_state().q


class LateSplitsInALog(unittest.TestCase):
    """The log's `_split` says when each split was applied: one still waiting when the process stopped is still to come
    after the replay, as it was there."""

    def test_pushed_after_its_row(self):
        for program in (hold, adjusts):
            for engine in ENGINES:
                for n in (5, 6):  # the bars before the restart; the split is pushed after bar 4
                    with self.subTest(program=program.name, engine=engine, n=n):
                        old = program.live(engine=engine, clock=lambda: 0.0)
                        for i in range(5):
                            equity(old, i)
                        old.event("actions", **{**PUSH, "known_at": T[4]})
                        for i in range(5, n):
                            equity(old, i)
                        live = program.live(engine=engine, clock=lambda: 0.0)
                        log = old.log if program is adjusts else old.log.set_axis(T[:n])
                        live.warmup(log, actions=ACTIONS.assign(known_at=T[4]))
                        with self.assertWarnsRegex(weir.WeirWarning, "W0219"):
                            live.event("actions", **{**PUSH, "known_at": T[4]})
                        for i in range(n, 7):
                            self.assertEqual(equity(live, i), equity(old, i))
                        self.assertEqual(live.log["_split"].tolist(), [1.0] * 5 + [2.0, 1.0])

    def test_a_log_that_disagrees_asks(self):
        live = hold.live()
        rows = BARS.iloc[:5].assign(_split=[1.0, 1.0, 1.0, 3.0, 1.0])
        live.warmup(rows, actions=ACTIONS)
        with self.assertRaisesRegex(MissingActionsError, "whether the split of 2"):
            equity(live, 5)

    def test_a_log_without_times_and_an_older_split(self):
        """Two splits, one of them applied by the log's rows: only the other is still to come."""
        table = pd.concat([ACTIONS, ACTIONS.assign(known_at=T[4], effective=T[5], split=4.0)])
        want = hold.backtest(BARS, actions=table).bars["equity"].tolist()
        for engine in ENGINES:
            for n in (4, 5, 6):
                with self.subTest(engine=engine, n=n):
                    old = hold.live(engine=engine)
                    old.event("actions", **PUSH)
                    old.event("actions", known_at=T[4], effective=T[5], split=4.0)
                    for i in range(n):
                        equity(old, i)
                    live = hold.live(engine=engine)
                    live.warmup(old.log, actions=table)
                    self.assertEqual([equity(live, i) for i in range(n, 7)], want[n:])


    def test_a_split_from_before_an_untimed_log_is_asked_about(self):
        """Pushed after the replay: the log's first row absorbs it, or it is late, and the log can't tell which."""
        for engine in ENGINES:
            with self.subTest(engine=engine):
                old = hold.live(engine=engine)
                old.event("actions", **PUSH)
                for i in range(4):
                    equity(old, i)
                live = hold.live(engine=engine)
                live.warmup(old.log.reset_index(drop=True), actions=ACTIONS)
                live.event("actions", known_at=T[4], effective=T[0], split=4.0)
                with self.assertRaisesRegex(MissingActionsError, "whether the split of 4"):
                    equity(live, 4)
                want = hold.backtest(BARS, actions=ACTIONS).bars["equity"].tolist()
                self.assertEqual([equity(live, 4, _split=1.0), equity(live, 5), equity(live, 6)], want[4:])


class SplitsGivenThenPushed(unittest.TestCase):
    """A row that gave its `_split` applied it: pushing that split afterwards doesn't apply it again."""

    def test_the_row_gave_it(self):
        for program in (hold, adjusts):
            want = program.backtest(BARS, actions=ACTIONS).bars["equity"].tolist()
            for engine in ENGINES:
                for start in (4, 5):
                    for restore in (False, True):
                        with self.subTest(program=program.name, engine=engine, start=start, restore=restore):
                            live = program.live(engine=engine, clock=lambda: 0.0)
                            for i in range(start):
                                equity(live, i, _split=2.0 if i == 3 else 1.0)
                            if restore:
                                live = weir.load_state(program, live.state_bytes(), engine=engine, clock=lambda: 0.0)
                            live.event("actions", **PUSH)
                            self.assertEqual([equity(live, i) for i in range(start, 7)], want[start:])
                            if program is adjusts:
                                self.assertEqual(price_factor(live), 2.0)

    def test_two_splits_on_a_row(self):
        table = pd.concat([ACTIONS, ACTIONS.assign(split=3.0)])
        want = hold.backtest(BARS, actions=table).bars["equity"].tolist()
        for engine in ENGINES:
            with self.subTest(engine=engine):
                live = hold.live(engine=engine)
                for i in range(5):
                    equity(live, i, _split=6.0 if i == 3 else 1.0)
                live.event("actions", **PUSH)
                live.event("actions", **{**PUSH, "split": 3.0})
                self.assertEqual([equity(live, i) for i in (5, 6)], want[5:])

    def test_a_split_of_another_row(self):
        """One of the ratio given later may be the one given, applied late: asked. Any other is late."""
        for q in (2.0, 0.5):
            live = hold.live()
            for i in range(5):
                equity(live, i, _split=2.0 if i == 3 else 1.0)
            if q == 2.0:
                live.event("actions", **{**PUSH, "effective": T[2]})
                with self.assertRaisesRegex(MissingActionsError, "whether the split of 2"):
                    equity(live, 5)
                continue
            with self.assertWarnsRegex(weir.WeirWarning, "W0917"):
                live.event("actions", **{**PUSH, "effective": T[2], "split": q})
            equity(live, 5)
            self.assertEqual(live.log["_split"].tolist()[-1], q)

    def test_a_log_warmed_up_without_its_actions(self):
        want = hold.backtest(BARS, actions=ACTIONS).bars["equity"].tolist()
        for engine in ENGINES:
            with self.subTest(engine=engine):
                old = hold.live(engine=engine)
                old.event("actions", **PUSH)
                for i in range(5):
                    equity(old, i)
                live = hold.live(engine=engine)
                live.warmup(old.log.set_axis(T[:5]))
                live.event("actions", **PUSH)
                self.assertEqual([equity(live, i) for i in (5, 6)], want[5:])

    def test_a_panel(self):
        for program in (hold_panel, adjusts_panel):
            for engine in ENGINES:
                with self.subTest(program=program.name, engine=engine):
                    live = program.live(universe=["A", "B"], engine=engine, clock=lambda: 0.0)
                    for i in range(5):
                        live.update(T[i], {n: {**row(i), "_split": 2.0 if (i, n) == (3, "B") else 1.0} for n in "AB"})
                    live.event("actions", "B", **PUSH)
                    live.update(T[5], {n: row(5) for n in "AB"})
                    self.assertEqual(live.log["_split"].unstack()["B"].tolist(), [1.0, 1.0, 1.0, 2.0, 1.0, 1.0])

    def test_a_split_before_the_first_row(self):
        """Pushed after the first row, it is absorbed as in a backtest, whatever the program."""
        for program in (hold, adjusts):
            for engine in ENGINES:
                with self.subTest(program=program.name, engine=engine):
                    live = program.live(engine=engine, clock=lambda: 0.0)
                    for i in range(3):
                        equity(live, i)
                    live.event("actions", known_at=T[0] - pd.Timedelta("9D"), effective=T[0] - pd.Timedelta("5D"),
                               split=7.0)
                    equity(live, 3)
                    self.assertEqual(live.log["_split"].tolist(), [1.0] * 4)


class WholeTablesAgain(unittest.TestCase):
    """A warmup of a live object that has run already, given the whole actions table: each action reaches the adjusted
    prices once."""

    TABLE = pd.concat([ACTIONS.assign(known_at=T[0], effective=T[0], split=5.0), ACTIONS,
                       ACTIONS.assign(known_at=T[2], effective=T[4], split=1.0, cash=0.5),
                       ACTIONS.assign(known_at=T[4], effective=T[6], split=3.0)], ignore_index=True)

    def test_chunks(self):
        want = adjusts.backtest(BARS, actions=self.TABLE).bars["equity"].tolist()
        for engine in ENGINES:
            for a in range(1, 6):
                with self.subTest(engine=engine, a=a):
                    live = adjusts.live(engine=engine, clock=lambda: 0.0)
                    live.warmup(BARS.iloc[:a], actions=self.TABLE)
                    live.warmup(BARS.iloc[a:6], actions=self.TABLE)
                    self.assertEqual(equity(live, 6), want[6])
                    self.assertEqual(price_factor(live), 6.0)

    def test_after_rust(self):
        want = adjusts.backtest(BARS, actions=self.TABLE).bars["equity"].tolist()
        for engine in ENGINES:
            for told in (True, False):
                for a in (2, 4, 5):
                    with self.subTest(engine=engine, told=told, a=a):
                        first = adjusts.live(engine=engine, clock=lambda: 0.0)
                        if told:
                            raw(first, 0, T[1], T[3], 2.0)
                        state = AdjustingPrograms().rust(first, range(a), {3: 2.0})
                        live = weir.load_state(adjusts, state, engine=engine, clock=lambda: 0.0)
                        if not told and a > 3:  # Rust may have been given the split's `_split`, or not
                            with self.assertRaisesRegex(MissingActionsError, "Feed this row first"):
                                live.warmup(BARS.iloc[a:6], actions=self.TABLE)
                            equity(live, a, _split=1.0)
                            live.warmup(BARS.iloc[a + 1:6], actions=self.TABLE)
                        else:
                            live.warmup(BARS.iloc[a:6], actions=self.TABLE)
                        self.assertEqual(equity(live, 6), want[6])
                        self.assertEqual(price_factor(live), 6.0)

    def test_a_table_that_disagrees_is_refused(self):
        for engine in ENGINES:
            with self.subTest(engine=engine):
                first = adjusts.live(engine=engine, clock=lambda: 0.0)
                raw(first, 0, T[1], T[3], 2.0)
                live = weir.load_state(adjusts, AdjustingPrograms().rust(first, range(5), {3: 2.0}), engine=engine,
                                       clock=lambda: 0.0)
                before = live.state_bytes()
                with self.assertRaisesRegex(ValueError, "already applied splits of 2 in total"):
                    live.warmup(BARS.iloc[5:6], actions=ACTIONS.assign(split=10.0))
                self.assertEqual(live.state_bytes(), before)

    def test_a_panel(self):
        long = pd.concat([BARS.assign(instrument=n) for n in ("A", "B")]).set_index("instrument", append=True)
        long = long.sort_index()
        table = pd.concat([self.TABLE.assign(instrument="A"), ACTIONS.assign(instrument="B", split=0.5)])
        want = adjusts_panel.backtest(long, actions=table).bars["account_equity"].iloc[-1]
        for engine in ENGINES:
            for a in range(1, 6):
                with self.subTest(engine=engine, a=a):
                    live = adjusts_panel.live(universe=["A", "B"], engine=engine, clock=lambda: 0.0)
                    live.warmup(long[long.index.get_level_values(0) < T[a]], actions=table)
                    live.warmup(long[(long.index.get_level_values(0) >= T[a])
                                     & (long.index.get_level_values(0) < T[6])], actions=table)
                    self.assertEqual(live.update(T[6], {n: row(6) for n in "AB"}).equity, want)
                    stream = weir.live._python_stream(live)[0]
                    self.assertEqual([stream.adjust_state(k).q for k in (0, 1)], [6.0, 0.5])


class TheEngineHasASplitTwice(unittest.TestCase):
    """State saved before the engine was kept from a second copy: a later split, held twice there and once here."""

    def test_a_row_in_rust_then_python(self):
        late = {**PUSH, "effective": T[5]}
        for engine in ENGINES:
            for start in (3, 4, 5):
                with self.subTest(engine=engine, start=start):
                    first = adjusts.live(engine=engine, clock=lambda: 0.0)
                    for i in range(2):
                        equity(first, i)
                    first.event("actions", **late)
                    raw(first, 0, T[1], T[5], 2.0)
                    state = AdjustingPrograms().rust(first, range(2, start), {})
                    live = weir.load_state(adjusts, state, engine=engine, clock=lambda: 0.0)
                    for i in range(start, 7):
                        equity(live, i)
                    self.assertEqual(live.log["_split"].tolist(), [1.0] * (5 - start) + [2.0, 1.0])

    def test_a_split_really_given_twice(self):
        """A table with the row twice splits twice, as in a backtest, also across a restore."""
        table = pd.concat([ACTIONS, ACTIONS])
        want = adjusts.backtest(BARS, actions=table).bars["equity"].tolist()
        for engine in ENGINES:
            with self.subTest(engine=engine):
                first = adjusts.live(engine=engine, clock=lambda: 0.0)
                first.warmup(BARS.iloc[:2], actions=table)
                state = AdjustingPrograms().rust(first, range(2, 3), {})
                live = weir.load_state(adjusts, state, engine=engine, clock=lambda: 0.0)
                self.assertEqual([equity(live, i) for i in range(3, 7)], want[3:])

    def test_a_log_with_its_table_then_saved(self):
        """The same rows with and without a save in between."""
        for engine in ENGINES:
            with self.subTest(engine=engine):
                live = adjusts.live(engine=engine, clock=lambda: 0.0)
                live.warmup(BARS.iloc[:3].assign(_split=1.0), actions=ACTIONS)
                saved = weir.load_state(adjusts, live.state_bytes(), engine=engine, clock=lambda: 0.0)
                self.assertEqual([equity(live, i) for i in range(3, 7)], [equity(saved, i) for i in range(3, 7)])
                self.assertEqual(live.log["_split"].tolist()[-4:], [2.0, 1.0, 1.0, 1.0])


HOUR = pd.Timedelta("1h")
DAYS = pd.date_range("2024-06-03", periods=10, freq="1D", tz="UTC")


class WhatTheLogSays(unittest.TestCase):
    """A log names the splits each row applied, and a single instrument's has its rows' times, so a replay goes on as
    the process that wrote it would have. Prices are flat: only the position tells."""

    def step(self, live, i, **more):
        row_ = {c: 100.0 for c in ("open", "high", "low", "close")}
        return live.update(t=DAYS[i], **row_, **more).values["position"]

    def push(self, live, q, eff, known):
        live.event("actions", known_at=known, effective=DAYS[0] + eff * pd.Timedelta("1D"), split=q)

    def table(self, *acts):
        return pd.DataFrame({"known_at": [a[2] for a in acts], "effective": [DAYS[0] + a[1] * pd.Timedelta("1D")
                                                                             for a in acts],
                             "split": [a[0] for a in acts], "cash": 0.0, "roll": 1.0})

    def old_logs(self, log):
        """The log as written now, and as before: without `_split_of`, and without times too."""
        old = log.drop(columns="_split_of", errors="ignore")
        return {"now": log, "old": old, "untimed": old.reset_index(drop=True)}

    def each(self, *programs):
        for program in programs or (hold, adjusts):
            for engine in ENGINES:
                yield program, engine, program.live(engine=engine, clock=lambda: 0.0)

    def on(self, program, engine, log, *acts):
        live = program.live(engine=engine, clock=lambda: 0.0)
        live.warmup(log, **({"actions": self.table(*acts)} if acts or program is adjusts else {}))
        return live

    def test_a_split_and_its_reverse(self):
        for program, engine, old in self.each():
            acts = (2.0, 2, DAYS[3] + HOUR), (0.5, 2, DAYS[4] + HOUR)
            for i in range(4):
                self.step(old, i)
            self.push(old, *acts[0])
            self.step(old, 4)
            self.push(old, *acts[1])
            for how, log in self.old_logs(old.log).items():
                with self.subTest(program=program.name, engine=engine, log=how):
                    if how == "untimed" and program is hold:
                        with self.assertRaises(MissingActionsError):
                            self.step(self.on(program, engine, log, *acts), 5)
                    else:
                        self.assertEqual(self.step(self.on(program, engine, log, *acts), 5), 10.0)

    def test_a_late_split_older_than_the_last_one(self):
        for program, engine, old in self.each():
            acts = (2.0, 4, DAYS[1]), (3.0, 2, DAYS[5] + HOUR)
            self.push(old, *acts[0])
            for i in range(6):
                self.step(old, i)
            self.push(old, *acts[1])
            for how, log in self.old_logs(old.log).items():
                with self.subTest(program=program.name, engine=engine, log=how):
                    live = self.on(program, engine, log, *acts)
                    if how == "untimed" and program is hold:
                        with self.assertRaises(MissingActionsError):
                            self.step(live, 6)
                    else:
                        self.assertEqual(self.step(live, 6), 60.0)

    def test_a_split_given_and_another_to_come(self):
        """The same ratio, but not the same split."""
        for program, engine, old in self.each():
            for i in range(4):
                self.step(old, i, _split=2.0 if i == 2 else 1.0)
            future = 2.0, 7, DAYS[3] + HOUR
            for how, log in self.old_logs(old.log).items():
                with self.subTest(program=program.name, engine=engine, log=how):
                    live = self.on(program, engine, log, future)
                    n = 20.0 if program is hold else 10.0  # `adjusts` buys a bar later, after the split
                    self.assertEqual([self.step(live, i) for i in range(4, 9)], [n, n, n, 2.0 * n, 2.0 * n])

    def test_a_log_warmed_up_without_a_split_it_applied_late(self):
        for program, engine, old in self.each():
            act = 2.0, 3, DAYS[4] + HOUR
            for i in range(5):
                self.step(old, i)
            self.push(old, *act)
            self.step(old, 5)
            for how, log in self.old_logs(old.log).items():
                with self.subTest(program=program.name, engine=engine, log=how):
                    live = self.on(program, engine, log)
                    self.push(live, *act)
                    if how == "now":
                        self.assertEqual(self.step(live, 6), 20.0)
                    else:
                        with self.assertRaisesRegex(MissingActionsError, "whether the split of 2"):
                            self.step(live, 6)

    def test_a_push_that_contradicts_the_split_given(self):
        for program, engine, live in self.each():
            with self.subTest(program=program.name, engine=engine):
                for i in range(5):
                    self.step(live, i, _split=6.0 if i == 3 else 1.0)
                self.push(live, 2.0, 3, DAYS[1])  # part of it
                before = live.state_bytes()
                for q in (2.0 / 7.0, 5.0):
                    with self.assertRaisesRegex(ValueError, "contradicts the `_split` given on its row"):
                        self.push(live, q, 3, DAYS[2])
                self.assertEqual(live.state_bytes(), before)
                self.push(live, 3.0, 3, DAYS[2])
                self.assertEqual(self.step(live, 5), 60.0)
                if program is adjusts:
                    self.assertEqual(price_factor(live), 6.0)

    def test_an_old_split_in_the_table_needs_no_answer(self):
        """A split from years before the log: every restart asked for `_split`."""
        for program, engine, old in self.each():
            with self.subTest(program=program.name, engine=engine):
                acts = (4.0, -5000, DAYS[0] - pd.Timedelta("5000D")), (2.0, 6, DAYS[1])
                for i in range(4):
                    self.step(old, i)
                live = self.on(program, engine, old.log, *acts)
                self.assertEqual([self.step(live, i) for i in range(4, 8)], [10.0, 10.0, 20.0, 20.0])

    def test_the_table_given_with_the_last_part_only(self):
        for program, engine, old in self.each():
            with self.subTest(program=program.name, engine=engine):
                act = 2.0, 1, DAYS[4] + HOUR
                for i in range(5):
                    self.step(old, i)
                live = self.on(program, engine, old.log.iloc[:3])
                live.warmup(old.log.iloc[3:], actions=self.table(act))
                self.assertEqual(self.step(live, 5), 20.0)
                if program is adjusts:
                    self.assertEqual(price_factor(live), 2.0)

    def test_the_event_log_has_what_is_still_queued(self):
        for act, rows in (((2.0, 3, DAYS[2] + HOUR), 3), ((2.0, 6, DAYS[1]), 1), ((2.0, 2, DAYS[4]), 5)):
            for program, engine, old in self.each(adjusts):
                with self.subTest(act=act, engine=engine):
                    for i in range(rows):
                        self.step(old, i)
                    self.push(old, *act)
                    self.assertEqual(old.event_log["actions"]["split"].tolist(), [2.0])
                    live = adjusts.live(engine=engine, clock=lambda: 0.0)
                    live.warmup(old.log, **old.event_log)
                    got = [self.step(live, i) for i in range(rows, 8)]
                    self.assertEqual(got, [self.step(old, i) for i in range(rows, 8)])
                    self.assertEqual((got[-1], price_factor(live)), (20.0, 2.0))
                    self.assertEqual(len(live.event_log["actions"]), 1)
                    self.assertEqual(adjusts.backtest(old.log, **old.event_log).bars["position"].tolist()[-1], 20.0)

    def test_the_first_update_after_a_restore_gives_the_split(self):
        for program, engine, old in self.each():
            with self.subTest(program=program.name, engine=engine):
                for i in range(3):
                    self.step(old, i)
                live = weir.load_state(program, old.state_bytes(), engine=engine, clock=lambda: 0.0)
                self.step(live, 3, _split=2.0)
                self.push(live, 2.0, 3, DAYS[1])
                self.assertEqual([self.step(live, 4), self.step(live, 5)], [20.0, 20.0])

    def test_a_push_beside_one_still_asked_about(self):
        """Its prices have the first split, and the account asks for it: the second isn't taken for one Rust applied."""
        for program, engine, old in self.each(adjusts):
            with self.subTest(engine=engine):
                acts = (4.0, 2, DAYS[4]), (0.5, 5, DAYS[7])
                for i in range(7):
                    self.step(old, i, **({"_split": 3.0} if i == 4 else {}))
                live = self.on(program, engine, self.old_logs(old.log)["old"], acts[0])
                self.push(live, *acts[1])
                with self.assertRaisesRegex(MissingActionsError, "which of the splits"):
                    self.step(live, 7)

    def test_an_answer_is_not_a_second_split(self):
        """An old log leaves a doubt, the answer is that the split was applied; the new log then says so once."""
        for program, engine, old in self.each():
            with self.subTest(program=program.name, engine=engine):
                act = 0.5, 3, DAYS[4]
                for i in range(5):
                    self.step(old, i, **({"_split": 0.5} if i == 3 else {}))
                live = self.on(program, engine, self.old_logs(old.log)["old"], act)
                with self.assertRaises(MissingActionsError):
                    self.step(live, 5)
                self.step(live, 5, _split=1.0)
                live = self.on(program, engine, live.log, act)
                self.assertEqual(live._splits.applied, {None: [((DAYS[3] - pd.Timestamp(0, tz="UTC"))
                                                                / pd.Timedelta("1us"), 0.5)]})
                for i in (6, 7, 8):
                    self.step(live, i)
                self.push(live, 2.0, 7, DAYS[8])  # late, and not a repeat
                self.assertEqual(self.step(live, 9), 10.0)

    def test_a_doubt_of_an_old_log_is_kept(self):
        """No guess goes past it, and a second restart, from the new log, still asks."""
        for program, engine, old in self.each():
            for how in ("old", "untimed"):
                with self.subTest(program=program.name, engine=engine, log=how):
                    old = program.live(engine=engine, clock=lambda: 0.0)
                    act = 0.5, 3, DAYS[1]
                    for i in range(6):  # 2 was given where 0.5 was due, then a 0.5 that is another split's
                        self.step(old, i, **({"_split": {3: 2.0, 4: 0.5}[i]} if i in (3, 4) else {}))
                    live = self.on(program, engine, self.old_logs(old.log)[how], act)
                    live = self.on(program, engine, live.log, act)
                    with self.assertRaisesRegex(MissingActionsError, "whether the split of 0.5"):
                        self.step(live, 6)
                    self.step(live, 6, _split=1.0)
                    live = self.on(program, engine, live.log, act)
                    self.step(live, 7)
                    self.assertEqual(live.log["_split"].tolist()[-1], 1.0)

    def test_an_answer_that_fits_two_splits(self):
        """Asked about one split, 2 is given; then another 2 is pushed for that row: the answer may have been for it."""
        for program, engine, old in self.each():
            with self.subTest(program=program.name, engine=engine):
                act = 2.0, 1, DAYS[2]
                for i in range(4):  # an old log, whose table says that a split known early was never applied
                    self.step(old, i)
                live = self.on(program, engine, self.old_logs(old.log)["old"], act)
                with self.assertRaises(MissingActionsError):
                    self.step(live, 4)
                self.step(live, 4, _split=2.0)
                self.push(live, 2.0, 4, DAYS[5])
                with self.assertRaisesRegex(MissingActionsError, "whether the split of 2"):
                    self.step(live, 5)

    def test_a_split_and_its_reverse_on_one_row_of_an_old_log(self):
        """Their product is 1 and shows nothing, and it makes no difference: they are done."""
        for program, engine, old in self.each():
            with self.subTest(program=program.name, engine=engine):
                acts = (4.0, 1, DAYS[0]), (0.25, 1, DAYS[1])
                for i in range(3):
                    self.step(old, i)
                live = self.on(program, engine, self.old_logs(old.log)["old"], *acts)
                self.assertEqual(live._splits.pending.get(None), [])
                self.assertEqual(self.step(live, 3), 10.0)

    def test_an_older_log_joined_to_a_new_one(self):
        """Its rows have a blank `_split_of`: they don't say what they applied."""
        for program, engine, old in self.each():
            acts = (3.0, 1, DAYS[3] + HOUR), (3.0, 4, DAYS[5] + HOUR)
            for i in range(7):
                self.step(old, i, **({"_split": 3.0} if i == 1 else {}))
                for act, bar in zip(acts, (3, 5)):
                    if i == bar:
                        self.push(old, *act)
            want = self.step(old, 7)
            log = old.log.iloc[:7]
            for blank in (float("nan"), None, "", pd.NA):
                for n in (2, 4, 7):  # how many rows come from the older log
                    with self.subTest(program=program.name, engine=engine, blank=blank, n=n):
                        both = log.assign(_split_of=[blank] * n + log["_split_of"].tolist()[n:])
                        live = self.on(program, engine, both, *acts)
                        try:
                            got = self.step(live, 7)
                        except MissingActionsError:
                            continue
                        self.assertEqual(got, want)
            joined = pd.concat([log.iloc[:4].drop(columns="_split_of"), log.iloc[4:]])
            with self.assertRaises(MissingActionsError):
                self.step(self.on(program, engine, joined, *acts), 7)

    def test_two_splits_of_one_ratio(self):
        """One of them is the `_split` given; which, the later row that names the other tells."""
        for program, engine, old in self.each():
            acts = (2.0, 3, DAYS[3] + HOUR), (2.0, 2.5, DAYS[3] + 2 * HOUR)
            for i in range(4):
                self.step(old, i, **({"_split": 2.0} if i == 3 else {}))
            self.push(old, *acts[0])
            self.push(old, *acts[1])
            self.step(old, 4)
            self.assertEqual(old.log["_split"].tolist(), [1.0, 1.0, 1.0, 2.0, 2.0])
            for parts in ((5,), (4, 5), (2, 4, 5)):
                with self.subTest(program=program.name, engine=engine, parts=parts):
                    live, a = program.live(engine=engine, clock=lambda: 0.0), 0
                    for b in parts:
                        live.warmup(old.log.iloc[a:b], actions=self.table(*acts))
                        a = b
                    self.assertEqual(self.step(live, 5), 40.0)

    def test_two_splits_of_one_ratio_in_an_older_log(self):
        """The answer about one is kept beside the guess of the other, over a second restart."""
        for program, engine, old in self.each():
            with self.subTest(program=program.name, engine=engine):
                acts = (3.0, 2, DAYS[1]), (3.0, 1.5, DAYS[1])
                for i in range(4):
                    self.step(old, i, **({"_split": 3.0} if i == 2 else {}))
                live = self.on(program, engine, self.old_logs(old.log)["old"], *acts)
                with self.assertRaises(MissingActionsError):
                    self.step(live, 4)
                n = self.step(live, 4, _split=1.0)
                live = self.on(program, engine, live.log, *acts)
                self.assertEqual([self.step(live, 5), self.step(live, 6)], [n, n])
                self.assertEqual(live._splits.pending.get(None), [])

    def test_a_split_given_against_the_one_known(self):
        """1 was given where 2 was due: a reverse split pushed for that row may be why."""
        for program, engine, old in self.each():
            acts = (2.0, 3, DAYS[1]), (0.5, 3, DAYS[3] + HOUR)
            self.push(old, *acts[0])
            for i in range(4):
                self.step(old, i, **({"_split": 1.0} if i == 3 else {}))
            again = self.on(program, engine, old.log, acts[0])
            for how, live in (("live", old), ("restarted", again)):
                with self.subTest(program=program.name, engine=engine, how=how):
                    self.push(live, *acts[1])
                    with self.assertRaisesRegex(MissingActionsError, "whether the split of 0.5"):
                        self.step(live, 4)
                    self.assertEqual(self.step(live, 4, _split=1.0), 10.0)

    def test_names_that_are_tuples(self):
        """A table with as many rows as a name has parts: numpy compared the parts, and no split was found."""
        names = [("X", 1), ("Y", 2)]
        flat = {c: 100.0 for c in ("open", "high", "low", "close")}
        table = self.table((2.0, 4, DAYS[1]), (2.0, 4, DAYS[1]))
        table["instrument"] = pd.Series(names, dtype=object)
        for engine in ENGINES:
            old, live = (hold_panel.live(universe=names, engine=engine) for _ in range(2))
            for i in range(3):
                old.update(DAYS[i], {n: flat for n in names})
            live.warmup(old.log, actions=table)
            for i in range(3, 6):
                step = live.update(DAYS[i], {n: flat for n in names})
            self.assertEqual([step[n].values["position"] for n in names], [20.0, 20.0])

    def test_the_name_of_the_column_is_reserved(self):
        def rules(open: Price, high: Price, low: Price, close: Price, _split_of: Price) -> Orders:
            return Orders(1.0)

        def held(open: Price, close: Price, _split_of: Price) -> Weights:
            return Weights(where(close > 0.0 * close, 0.5, 0.0))
        for make in (lambda: strategy(size=units(1), splits=True)(rules), lambda: portfolio(splits=True)(held)):
            with self.assertRaisesRegex(ValueError, "input named `_split_of`.* Rename the input"):
                make()
        strategy(size=units(1))(rules)  # one that doesn't apply splits may have it

    def test_other_text_in_the_column(self):
        for bad in ("2-for-1", "x:2.0", 2.0, "1717632000000000:"):
            live = hold.live()
            log = BARS.iloc[:3].assign(_split=1.0, _split_of=["-", bad, "-"])
            with self.assertRaisesRegex(ValueError, "names the splits each row applied"):
                live.warmup(log, actions=ACTIONS)
            panel = hold_panel.live(universe=["A"])
            with self.assertRaisesRegex(ValueError, "names the splits each row applied"):
                panel.warmup(log.assign(instrument="A").set_index("instrument", append=True))

    def test_the_times_are_as_they_were_given(self):
        for zone in (None, "UTC", "America/New_York"):
            with self.subTest(zone=zone):
                days = DAYS.tz_convert(zone) if zone else DAYS.tz_localize(None)
                live = hold.live()
                live.warmup(BARS.iloc[:2].set_axis(days[:2]).assign(_split=1.0))
                for i in (2, 3):
                    live.update(t=days[i], **row(i))
                self.assertEqual(list(live.log.index), list(days[:4]))
                self.assertEqual(str(live.log.index.tz), str(days.tz))
        live = hold.live()
        for t in (DAYS[0], DAYS.tz_localize(None)[1], DAYS[2].value // 1000):  # of different kinds: UTC
            live.update(t=t, **row(0))
        self.assertEqual(list(live.log.index), list(DAYS[:3]))

        @strategy(size=units(10))
        def plain(t: Time, open: Price, high: Price, low: Price, close: Price, e: Events(x=Price, bar="1D")) -> Orders:
            return Orders(1.0)
        live = plain.live(clock=lambda: 0.0)
        live.update(t=DAYS[0], **row(0))
        self.assertEqual(list(live.log.index), [0])  # it applies no splits
        self.assertNotIn("_split_of", live.log)

    def test_a_split_given_for_two_with_one_not_pushed_yet(self):
        for program, engine, old in self.each():
            acts = (2.0, 3, DAYS[1]), (3.0, 3, DAYS[4] + HOUR)
            self.push(old, *acts[0])
            for i in range(5):
                self.step(old, i, **({"_split": 6.0} if i == 3 else {}))
            self.push(old, *acts[1])
            with self.subTest(program=program.name, engine=engine):
                self.assertEqual(old.log["_split_of"].tolist()[3], f"{DAYS[3].value // 1000}:2.0 ?:3.0"
                                 if DAYS.unit == "ns" else old.log["_split_of"].tolist()[3])
                live = self.on(program, engine, old.log, *acts)
                self.assertEqual([self.step(live, 5), self.step(old, 5)], [60.0, 60.0])

    def test_many_splits_waiting(self):
        """An old log's `_split` is matched with sets of the splits due: not with every set of many."""
        acts = [(1.0 + k / 7.0, 1, DAYS[0]) for k in range(1, 25)]
        n = 2000
        t = pd.date_range("2024-06-03", periods=n, freq="1D", tz="UTC")
        log = pd.DataFrame({c: 100.0 for c in ("open", "high", "low", "close")}, index=t).assign(_split=1.0)
        log.iloc[5::50, 4] = 1.25
        start = time.perf_counter()
        hold.live().warmup(log, actions=self.table(*acts))
        self.assertLess(time.perf_counter() - start, 5.0)

    def test_the_log_replays_and_its_columns(self):
        live = hold.live()
        for i in range(3):
            self.step(live, i)
        self.assertEqual(list(live.log.columns), ["open", "high", "low", "close", "_split", "_split_of"])
        self.assertEqual(list(live.log.index), list(DAYS[:3]))
        self.push(live, 2.0, 3, DAYS[1])
        self.step(live, 3)
        self.assertEqual(hold.backtest(live.log).bars["position"].tolist()[-1], 20.0)

    def test_a_panel(self):
        for program in (hold_panel, adjusts_panel):
            for engine in ENGINES:
                with self.subTest(program=program.name, engine=engine):
                    flat = {n: {c: 100.0 for c in ("open", "high", "low", "close")} for n in "AB"}
                    old = program.live(universe=["A", "B"], engine=engine, clock=lambda: 0.0)
                    acts = (2.0, 2, DAYS[3] + HOUR), (0.5, 2, DAYS[4] + HOUR)
                    push = lambda live, q, eff, known: live.event(  # noqa: E731
                        "actions", "B", known_at=known, effective=DAYS[eff], split=q)
                    for i in range(4):
                        old.update(DAYS[i], flat)
                    push(old, *acts[0])
                    old.update(DAYS[4], flat)
                    push(old, *acts[1])
                    live = program.live(universe=["A", "B"], engine=engine, clock=lambda: 0.0)
                    live.warmup(old.log, actions=self.table(*acts).assign(instrument="B"))
                    step = live.update(DAYS[5], flat)
                    self.assertEqual([step[n].values["position"] for n in "AB"], [10.0, 10.0])
                    self.assertEqual(live.log["_split"].unstack()["B"].tolist(), [1.0, 1.0, 1.0, 1.0, 2.0, 0.5])


class SeveralSplits(unittest.TestCase):
    def test_all_due_are_named_and_their_product_is_right(self):
        table = pd.concat([ACTIONS, ACTIONS.assign(split=3.0)], ignore_index=True)
        want = hold.backtest(BARS, actions=table).bars["position"].tolist()
        for engine in ENGINES:
            live = weir.load_state(hold, elsewhere(hold, engine, [[*BARS.iloc[i], 1.0] for i in range(3)]),
                                   engine=engine)
            live.event("actions", **PUSH)
            live.event("actions", **{**PUSH, "split": 3.0})
            with self.assertRaisesRegex(MissingActionsError, "which of the splits of 2 .* and 3 .* the product of "):
                equity(live, 3)
            got = [live.update(t=T[i], **row(i), **({"_split": 6.0} if i == 3 else {})).values["position"]
                   for i in range(3, 7)]
            self.assertEqual(got, want[3:])

    def test_a_split_pushed_after_the_first_row(self):
        """Rust applied it and ran to bar 4, Python ran bar 5: pushed then, it may not be applied again."""
        want = hold.backtest(BARS, actions=ACTIONS).bars["equity"].tolist()
        for engine in ENGINES:
            rows = [[*BARS.iloc[i], 2.0 if i == 3 else 1.0] for i in range(5)]
            live = weir.load_state(hold, elsewhere(hold, engine, rows), engine=engine)
            self.assertEqual(equity(live, 5), want[5])
            live = weir.load_state(hold, live.state_bytes(), engine=engine)
            live.event("actions", **PUSH)
            with self.assertRaisesRegex(MissingActionsError, "still due"):
                equity(live, 6)
            self.assertEqual(equity(live, 6, _split=1.0), want[6])


class TimesAndText(unittest.TestCase):
    def test_positional_values_give_the_time(self):
        for engine in ENGINES:
            live = adjusts.live(engine=engine, clock=lambda: 0.0)
            for i in range(3):
                v = {**row(i), "t": T[i], "_split": 1.0}
                live.update(*[v[n] for n, _ in adjusts.inputs])
            self.assertEqual((live._splits.rows, dict(live._splits.unsure)), (3, {}))
            live.event("actions", **PUSH)
            self.assertEqual(live.update(t=T[3], **row(3)).values["position"], 20.0)

    def test_a_warmup_says_to_feed_the_row_first(self):
        want = hold.backtest(BARS, actions=ACTIONS).bars["equity"].tolist()
        for engine in ENGINES:
            state = elsewhere(hold, engine, [[*BARS.iloc[i], 1.0] for i in range(3)])
            live = weir.load_state(hold, state, engine=engine)
            with self.assertRaisesRegex(MissingActionsError, "Feed this row first, .* through `update`"):
                live.warmup(BARS.iloc[3:], actions=ACTIONS)
            self.assertEqual(live.state_bytes(), state)
            self.assertEqual(equity(live, 3, _split=2.0), want[3])
            res = live.warmup(BARS.iloc[4:], actions=ACTIONS)
            self.assertEqual(res.bars["equity"].tolist(), want[4:])

    def test_the_memo_is_in_lane_order(self):
        names = [f"I{i}" for i in range(9, -1, -1)]

        @strategy(size=units(1), splits=True, sleeves=10)
        def ten(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(1.0)
        live = ten.live(universe=names)
        live.update(T[0], {n: {**row(0), "_split": 1.0} for n in names})
        live._stream.split_memo = b""
        live = weir.load_state(ten, live.state_bytes(), universe=names, instruments=live.instruments, t=T[0])
        live.update(T[1], {"I3": row(1)})
        self.assertEqual(json.loads(live._stream.split_memo)["unsure"], [n for n in live.instruments if n != "I3"])


class ManyInstruments(unittest.TestCase):
    def test_add_checks_only_the_new_name(self):
        live = half.live(universe=[f"I{i}" for i in range(50)])
        seen = []
        check = live._check_names
        live._check_names = lambda names: (seen.append(list(names)), check(names))
        for i in range(50, 60):
            live.add(f"I{i}")
        self.assertEqual(seen, [[f"I{i}"] for i in range(50, 60)])


class AssemblersAfterAHandover(unittest.TestCase):
    def live(self, engine):
        live = hold_panel.live(universe=["A", "B"], engine=engine)
        for i in range(3):
            live.update(T[i], {n: {**row(i), "_split": 1.0} for n in "AB"})
        live._stream.split_memo = b""
        live = weir.load_state(hold_panel, live.state_bytes(), universe=["A", "B"], instruments=["A", "B"], t=T[2],
                               engine=engine)
        live.event("actions", "A", **PUSH)
        return live

    def test_the_row_can_be_pushed_again_with_its_split(self):
        for engine in ENGINES:
            for how in ("complete", "watermark", "deadline"):
                with self.subTest(engine=engine, how=how):
                    now = [0.0]
                    live = self.live(engine)
                    asm = live.assembler(deadline="2s", clock=lambda: now[0])
                    self.assertEqual(asm.push("A", T[3], row(3)), [])
                    with self.assertRaises(MissingActionsError):
                        if how == "complete":
                            asm.push("B", T[3], row(3))
                        elif how == "watermark":
                            asm.push("B", T[4], row(4))
                        else:
                            now[0] = 5.0
                            asm.poll()
                    self.assertEqual((asm.closes, asm.poll()), ([], []))
                    closed, = asm.push("A", T[3], {**row(3), "_split": 2.0})
                    self.assertEqual((closed.reason, closed.values["A"].values["position"]), (how, 20.0))
                    asm.push("B", T[4], row(4))
                    closed, = asm.push("A", T[4], row(4))
                    self.assertEqual((closed.reason, closed.late), ("complete", []))

    def test_a_row_is_not_refused_for_what_the_open_one_settles(self):
        for engine in ENGINES:
            asm = self.live(engine).assembler()
            asm.push("A", T[3], {**row(3), "_split": 2.0})
            closed, = asm.push("A", T[4], row(4))
            self.assertEqual((closed.reason, closed.values["A"].values["position"]), ("watermark", 20.0))

    def test_a_tick_reported_twice_is_still_an_error(self):
        asm = self.live(ENGINES[-1]).assembler()
        asm.push("B", T[3], row(3))
        with self.assertRaisesRegex(ValueError, "twice"):
            asm.push("B", T[3], row(3))


class RandomHandovers(unittest.TestCase):
    """Random splits, several on a bar too, and random handovers between Python and an engine stream run alone: every
    step is the backtest's, or the row is refused and is the backtest's once told its ``_split``."""

    def test_every_step_is_the_backtests(self):
        asked = checked = 0
        for seed in range(150):
            r = random.Random(seed)
            program, engine = r.choice([hold, adjusts]), r.choice(ENGINES)
            acts = sorted((r.randrange(1, 7), r.choice([2.0, 3.0, 0.5, 4.0])) for _ in range(r.randint(1, 4)))
            acts = list(dict.fromkeys(acts))  # the same split twice is a repeat, live
            table = pd.DataFrame({"known_at": [T[0]] * len(acts), "effective": [T[i] for i, _ in acts],
                                  "split": [q for _, q in acts], "cash": 0.0, "roll": 1.0})
            res = program.backtest(BARS, actions=table)
            want, given = res.bars["position"].tolist(), {i: 1.0 for i in range(7)}
            for i, q in acts:
                given[i] *= q
            kw = {"clock": lambda: 0.0} if program is adjusts else {}
            live = program.live(engine=engine, **kw)
            told = r.random() < 0.7  # Python hears of the splits at the start, or after the first handover
            todo = [(T[i], q) for i, q in acts]

            def tell(live):
                for eff, q in todo:
                    live.event("actions", known_at=T[0], effective=eff, split=q)
                todo.clear()
            if told or program is adjusts:
                tell(live)
            i = 0
            while i < 7:
                n = r.randint(1, 3)
                if r.random() < 0.5:  # Rust
                    for j in range(i, min(7, i + n)):
                        v = {**row(j), "t": float(T[j].as_unit("us").value // 1000), "_split": given[j]}
                        out = live._stream.update_all([float(v[c]) for c, _ in program.inputs])
                        self.assertEqual(out[0], want[j])
                    engine = r.choice(ENGINES)
                    live = weir.load_state(program, live._stream.snapshot(), engine=engine, **kw)
                else:
                    tell(live)
                    for j in range(i, min(7, i + n)):
                        try:
                            got = live.update(t=T[j], **row(j))
                        except MissingActionsError:
                            self.assertIs(program, hold)
                            asked += 1
                            got = live.update(t=T[j], **row(j), _split=given[j])
                        self.assertEqual(got.values["position"], want[j], (seed, program.name, j, acts))
                        checked += 1
                i += n
        self.assertGreater(checked, 300)
        self.assertGreater(asked, 20)


# `adjusted()` is computed and nothing uses it: the program has an actions table, but only `_split` reads it
@strategy(size=units(10), splits=True)
def unused(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
    a = adjusted(close)  # noqa: F841
    return Orders(1.0)


@strategy(size=units(10), splits=True, sleeves=2)
def unused_panel(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
    a = adjusted(close)  # noqa: F841
    return Orders(1.0)


@portfolio(splits=True)
def unused_half(t: Time, open: Price, close: Price) -> Weights:
    a = adjusted(close)  # noqa: F841
    return Weights(0.5)


class AnAdjustedPriceNothingUses(unittest.TestCase):
    """``event_log`` lists each action of such a program once, pushed or from a table, so that a restart by replay goes
    on like the run that never stopped. A push was missing from it, and a table given to two warmups was in it twice."""

    def both(self, program, check):
        for engine in ENGINES:
            with self.subTest(engine=engine):
                check(Runs(program, engine))

    def restarts(self, run):
        for after in range(6):  # pushed before the split's bar, on it, or late
            live = run.new()
            for i in range(6):
                if i == after:
                    run.push(live)
                run.step(live, i)
            log = live.event_log["actions"]
            self.assertEqual(len(log), len(run.names))
            again = run.new()
            again.warmup(live.log, **live.event_log)
            pd.testing.assert_frame_equal(again.event_log["actions"], log)
            self.assertEqual(run.held(again, 6), run.held(live, 6), after)
            if after <= 3:
                self.assertEqual(run.bars(live.log, live.event_log["actions"]), run.bars(run.data(0, 7), run.table()))

    def before_the_split(self, run):
        """The reviewed case: the split is announced, the run restarts, then the split's bar comes."""
        live = run.new()
        run.push(live)
        for i in range(3):
            run.step(live, i)
        again = run.new()
        again.warmup(live.log, **live.event_log)
        for i in (3, 4):
            self.assertEqual(run.held(again, i), run.held(live, i))

    def tables(self, run):
        """The whole table with each part of the history, and pushed before too: once in the log."""
        for pushed in (False, True):
            live = run.new()
            if pushed:
                run.push(live)
            live.warmup(run.data(0, 2), actions=run.table())
            live.warmup(run.data(2, 5), actions=run.table())
            self.assertEqual(len(live.event_log["actions"]), len(run.names))
            again = run.new()
            again.warmup(live.log, **live.event_log)
            self.assertEqual(run.held(again, 5), run.held(live, 5))

    def refused(self, run):
        """A push that is refused, and a warmup that is, leave the log as it was."""
        live = run.new()
        run.step(live, 0)
        run.step(live, 1)
        with self.assertRaises(ValueError):
            run.push(live, split=-2.0)
        with self.assertRaises(ValueError):
            live.warmup(run.data(0, 2), actions=run.table())  # it goes back in time
        self.assertEqual(len(live.event_log["actions"]), 0)

    def test_a_strategy(self):
        for check in (self.restarts, self.before_the_split, self.tables, self.refused):
            self.both(unused, check)

    def test_a_panel(self):
        for check in (self.restarts, self.before_the_split, self.tables, self.refused):
            self.both(unused_panel, check)

    def test_a_portfolio(self):
        for check in (self.restarts, self.before_the_split, self.tables, self.refused):
            self.both(unused_half, check)

    def test_room_for_actions(self):
        """As a backtest takes ``reserve_actions=``."""
        for engine in ENGINES:
            unused.backtest(BARS, actions=ACTIONS, reserve_actions=9, engine=engine)
            live = unused.live(engine=engine)
            live.reserve_actions(9)
            live.warmup(BARS.iloc[:3], actions=ACTIONS)
            with self.assertRaisesRegex(TypeError, "doesn't adjust prices"):
                hold.live(engine=engine).reserve_actions(9)

    def test_random_restarts(self):
        """Two runs with the same rows and pushes, one restarted at random from its logs or its saved state."""
        for seed in range(60):
            r = random.Random(seed)
            run = Runs(r.choice([unused, unused_panel, unused_half]), r.choice(ENGINES))
            acts = sorted({(r.randrange(1, 7), r.choice([2.0, 3.0, 0.5])) for _ in range(r.randint(1, 3))})
            told = {q: r.randrange(0, 7) for q in acts}
            live, other, whole = run.new(), run.new(), True
            for i in range(7):
                for (at, q), when in told.items():
                    if when == i:
                        for x in (live, other):
                            run.push(x, effective=T[at], split=q)
                if r.random() < 0.4 and i:
                    if whole and r.random() < 0.7:
                        again = run.new()
                        again.warmup(other.log, **other.event_log)
                        other = again
                    else:
                        other, whole = run.restored(other), False
                self.assertEqual(run.held(other, i), run.held(live, i), (seed, i, acts, told))


class Runs:
    """One program on ``BARS`` (each of a panel's instruments), whatever its kind."""

    def __init__(self, program, engine):
        self.program, self.engine = program, engine
        self.names = (None,) if program is unused else ("A", "B")

    def new(self):
        more = {} if self.program is unused else {"universe": ["A", "B"]}
        return self.program.live(engine=self.engine, **more)

    def restored(self, live):
        more = {} if self.program is unused else {"universe": ["A", "B"], "instruments": list(live._lanes)}
        return weir.load_state(self.program, live.state_bytes(), engine=self.engine, **more)

    def push(self, live, **more):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # W0917: late
            for name in self.names:
                live.event("actions", *([] if name is None else [name]), **{**PUSH, **more})

    def step(self, live, i):
        return live.update(t=T[i], **row(i)) if self.program is unused else live.update(T[i], {n: row(i) for n in "AB"})

    def held(self, live, i):
        """The position of each instrument after bar ``i``."""
        out = self.step(live, i)
        if self.program is unused:
            return out.values["position"]
        return [out.values[n]["units"] if self.program is unused_half else out.steps[n].values["position"] for n in "AB"]

    def data(self, a, b):
        bars = BARS.iloc[a:b]
        return bars if self.program is unused else pd.concat(
            {n: bars for n in "AB"}, names=["i", "t"]).swaplevel().sort_index()

    def table(self):
        return ACTIONS if self.program is unused else pd.concat(
            [ACTIONS.assign(instrument=n) for n in "AB"], ignore_index=True)

    def bars(self, data, table):
        bars = self.program.backtest(data, actions=table, engine=self.engine).bars
        return bars["units" if self.program is unused_half else "position"].tolist()


if __name__ == "__main__":
    unittest.main()
