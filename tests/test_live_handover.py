"""A live object that goes on from rows it didn't see: state that Rust or C ran on (they give ``_split`` themselves and
don't write the splits memo), and updates without the bar's time.

A split is applied once or the row is refused, never skipped or applied twice in silence."""

import json
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import Orders, Price, Weights, portfolio, strategy, units, where  # noqa: E402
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


if __name__ == "__main__":
    unittest.main()
