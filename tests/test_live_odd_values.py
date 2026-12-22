"""Live refuses the input values a backtest refuses, and takes the ones it takes.

Every input kind (prices with and without a tick, times, categories, flags, ratios, volumes, cost and margin series,
``_entry``, ``_split``, ``_delist``) of signals, strategies, panels and portfolios is given odd values (blank, None,
infinite, zero, negative, fractional, huge), on a program's first bar and on a later one, on both engines. The
backtest of the whole history is the reference:

* what it refuses, ``update`` refuses on that bar, in the same words where the words can be the same, and the live
  object is then exactly as before the bar (state, log, universe, pending splits): fed a good bar instead, it goes on
  to the backtest's outputs;
* what it takes, ``update`` and ``warmup`` take, with the same outputs bit for bit.

``_delist`` other than blank or 0 is left out of the panel sweep: live, it takes the instrument out of the universe.
"""

from __future__ import annotations

import math
import os
import struct
import sys
import unittest
import warnings
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd

os.environ["NO_COLOR"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

from weir import (Bool, Capacity, Category, Costs, Events, Margin, Orders, Price, Ratio, Time, Volume,  # noqa: E402
                  Weights, adjusted, clock, cs_rank, ema, engine_rust, hour, portfolio, rolling_mean, signal, strategy,
                  where, zscore)

ENGINES = ["python", "rust"] if engine_rust.available() else ["python"]
NAN, INF = math.nan, math.inf
N, LATER = 10, 5
T0 = pd.Timestamp("2024-01-02")
STAMPS = [T0 + pd.Timedelta(hours=i) for i in range(N)]
INSTRUMENTS = ("A", "B")
SPLIT_RULE = "a split is q new shares per old, finite and above 0, and 1 on a bar without one"

VALUES = [None, NAN, INF, -INF, -0.0, 0.0, -1.0, -3.0, 2.0, 0.5, 1e16, 1e300, 5e-324, True, np.True_, 2,
          np.float32(1.1), np.array(1.0)]


def times(i) -> list:
    us = STAMPS[i].value // 1000
    return [None, NAN, INF, pd.NaT, us + 0.5, int(us), 1e17, STAMPS[i].tz_localize("UTC"), STAMPS[i].to_pydatetime(),
            np.datetime64("2500-01-01T00:00:00", "us")]


# --- programs: one per input kind and object ---------------------------------------------------------------------
@signal
def plain(close: Price, x: Ratio, flag: Bool, volume: Volume) -> Ratio:
    return zscore(close, 5) + where(flag, x, 0.0) + rolling_mean(volume, 3) / volume


@signal
def ticked(t: Time, close: Price(tick=0.25), x: Ratio) -> Price:
    return where(x > 0, ema(close, 4), close)


@signal
def clocked(t: Time, close: Price) -> Ratio:
    return where(hour(t, tz="America/New_York") > 2, zscore(close, 5), 1.0)


@signal
def grouped(close: Price, cat: Category) -> Ratio:
    return where(cat == 1, cs_rank(close, by=cat), 0.5)


def entries(x):
    return where(x > 0.3, 1, where(x < -0.8, -1, 0))


def ticks_and_splits(open: Price(tick=0.25), high: Price(tick=0.25), low: Price(tick=0.25), close: Price(tick=0.25),
                     x: Ratio) -> Orders:
    return Orders(entry=entries(x), exit=x > 1)


def sleeves_and_splits(open: Price, high: Price, low: Price, close: Price, x: Ratio, cat: Category) -> Orders:
    return Orders(entry=where(cat == 1, entries(x), 0), exit=x > 1)


def with_volume(open: Price, high: Price, low: Price, close: Price, volume: Volume, x: Ratio) -> Orders:
    return Orders(entry=entries(x), exit=x > 1, stop=close * 0.98)


def with_costs(open: Price, high: Price, low: Price, close: Price, x: Ratio, cost: Price) -> Orders:
    return Orders(entry=entries(x), exit=x > 1, costs=Costs(slippage=cost, half_spread=cost))


def with_financing(t: Time, open: Price, high: Price, low: Price, close: Price, x: Ratio, borrow: Ratio,
                   funding: Price, margin: Ratio) -> Orders:
    return Orders(entry=entries(x), exit=x > 1, borrow=borrow, funding=funding, initial_margin=margin,
                  maintenance_margin=margin / 2)


def weights(open: Price, close: Price, x: Ratio, flag: Bool, cat: Category) -> Weights:
    return Weights(w=where(cat == 1, x / 10, 0.0), rebalance=flag)


def programs() -> dict:
    """``{name: (program, runs on one instrument, runs on a panel)}``."""
    out = {f.name: (f, True, True) for f in (plain, ticked, clocked, grouped)}
    out["ticks_and_splits"] = strategy(ticks_and_splits, splits=True), True, False
    for f, kw in ((sleeves_and_splits, {"splits": True}), (with_volume, {"capacity": Capacity(0.1)}), (with_costs, {}),
                  (with_financing, {"bar": "1h", "borrow_pct": 2.0,
                                    "margin": Margin(initial=0.5, maintenance=0.25, liquidation_fee_pct=0.5)})):
        out[f.__name__] = strategy(f, sleeves=2, **kw), True, True
    out["given_entries"] = strategy(with_volume, sleeves=2).with_entries(), True, True
    out["weights"] = portfolio(weights, splits=True, borrow_pct=3.0), False, True
    return out


def columns(prog, seed) -> dict:
    """``{input: list of N good values}``, a hidden clock left out (it is the bar's time)."""
    r = np.random.default_rng(seed)
    close = 100 + np.cumsum(r.integers(-3, 4, N)) * 0.25
    open_ = close + r.integers(-2, 3, N) * 0.25
    good = {"open": open_, "close": close, "high": np.maximum(open_, close) + 0.5,
            "low": np.minimum(open_, close) - 0.5, "volume": r.integers(1000, 5000, N), "x": r.normal(size=N),
            "flag": r.integers(0, 2, N), "cat": r.integers(0, 3, N), "cost": np.full(N, 0.01),
            "borrow": np.full(N, 0.05), "funding": np.full(N, 0.01), "margin": np.full(N, 0.5),
            "_entry": r.integers(-1, 2, N), "_split": np.ones(N), "_delist": np.zeros(N)}
    return {n: list(STAMPS) if ty.is_time else [float(v) for v in good[n]] for n, ty in prog.inputs if n != "_t"}


def quiet(f, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*args, **kw)


def refusal(f, *args, **kw):
    """``(result, None)`` or ``(None, the exception)``."""
    try:
        return quiet(f, *args, **kw), None
    except Exception as e:  # noqa: BLE001 - whatever is refused, however
        return None, e


def table(res) -> list:
    """A result as one ``{output: value}`` per row."""
    bars = getattr(res, "bars", res)
    if isinstance(bars, (np.ndarray, pd.Series)):
        return [{"": float(v)} for v in np.asarray(bars)]
    return bars.to_dict("records")


def step(out) -> dict:
    return {"": out} if isinstance(out, float) else out if isinstance(out, dict) else out.values


def bits(v) -> bytes:
    return b"nan" if math.isnan(v) else struct.pack("<d", v)


def equal(live: dict, backtest: dict) -> bool:
    return all(bits(v) == bits(backtest[k]) for k, v in live.items())


def state(live) -> tuple:
    """Everything a refused bar must leave alone."""
    splits = getattr(live, "_splits", None)
    return (live.state_bytes(), getattr(live, "_row", None), repr(getattr(live, "_log", None)),
            repr(getattr(live, "_log_cols", None)), getattr(live, "universe", None),
            splits and repr((splits.pending, splits.applied, splits.prev)))


class One:
    """One instrument: the backtest of ``cols``, and its live rows."""

    def __init__(self, prog, engine):
        self.prog, self.engine, self.clean = prog, engine, None

    def frame(self, cols):
        return pd.DataFrame(cols, index=pd.DatetimeIndex(STAMPS))

    def good(self, cols) -> list:
        """The backtest without an odd value, run once."""
        if self.clean is None:
            self.clean = table(quiet(self.prog.backtest, self.frame(cols), engine=self.engine))
        return self.clean

    def live(self):
        return self.prog.live(engine=self.engine)

    def update(self, live, cols, i) -> list:
        return [step(live.update(**{n: v[i] for n, v in cols.items()}))]


class Panel(One):
    """Two instruments, the odd value in ``B``'s rows."""

    def frame(self, cols):
        rows = {n: [c[n][i] for i in range(N) for c in cols] for n in cols[0]}
        return pd.DataFrame(rows, index=pd.MultiIndex.from_product([STAMPS, INSTRUMENTS]))

    def live(self):
        return self.prog.live(universe=list(INSTRUMENTS), engine=self.engine)

    def update(self, live, cols, i) -> list:
        out = live.update(STAMPS[i], {inst: {n: v[i] for n, v in c.items()} for inst, c in zip(INSTRUMENTS, cols)})
        out = out if isinstance(out, dict) else out.values
        return [step(out[inst]) for inst in INSTRUMENTS]


def words(e) -> str:
    """A refusal without what names its place: the row of a backtest, the instrument of a live panel."""
    import re
    return re.sub(r"( at row \d+| of `B`|; row \d+)", "", str(e))


class Sweep(unittest.TestCase):
    def check(self, run, good, name, i, value):
        """One odd ``value`` of input ``name`` on bar ``i``, against the backtest."""
        panel = isinstance(run, Panel)
        cols = [dict(c) for c in good] if panel else dict(good)
        mine = cols[1] if panel else cols
        mine[name] = mine[name][:i] + [value] + mine[name][i + 1:]
        want, refused = refusal(run.prog.backtest, run.frame(cols), engine=run.engine)
        live, width = run.live(), 2 if panel else 1
        if refused is None:
            want = table(want)
        for r in range(i):
            quiet(run.update, live, cols, r)
        before = state(live)
        out, live_refused = refusal(run.update, live, cols, i)
        self.assertEqual(refused is None, live_refused is None, f"backtest {refused!r}, live {live_refused!r}")
        if refused is not None:
            self.assertEqual(before, state(live), "a refused bar changed the live object")
            if name in ("_split", "close", "open") or (name == "cat" and not panel):  # a panel names the instrument
                self.assertEqual(words(refused), words(live_refused))
            want, cols = run.good(good), good
            out = quiet(run.update, live, cols, i)
        for r in range(i, N):
            if r > i:
                out = quiet(run.update, live, cols, r)
            for j, o in enumerate(out):
                self.assertTrue(equal(o, want[r * width + j]), f"bar {r}: live {o}, backtest {want[r * width + j]}")

    def sweep(self, kind, single):
        for name, (prog, one, many) in programs().items():
            if not (one if single else many):
                continue
            good = columns(prog, 1) if single else [columns(prog, 1), columns(prog, 2)]
            for engine in ENGINES:
                run = kind(prog, engine)
                for col, ty in prog.inputs:
                    if col == "_t":
                        continue
                    # a time is odd on the last bar only: later bars would go back from it
                    for i in (N - 1,) if ty.is_time else (0, LATER):
                        for value in times(i) if ty.is_time else VALUES:
                            if col == "_delist" and not single and value is not None and value and value == value:
                                continue
                            if name == "weights" and col in ("open", "close") and value is not None and abs(value) < 1:
                                continue  # a price of 0: the Python portfolio divides by it, in both schedules
                            if name == "ticks_and_splits" and col == "_split" and value == 5e-324:
                                continue  # a tick count over it overflows the Python broker, in both schedules
                            with self.subTest(program=name, engine=engine, input=col, bar=i, value=value):
                                self.check(run, good, col, i, value)

    def test_one_instrument(self):
        self.sweep(One, True)

    def test_panels(self):
        self.sweep(Panel, False)


class Messages(unittest.TestCase):
    """The refusals written out."""

    def bar(self, prog, **odd):
        return {**{n: v[0] for n, v in columns(prog, 1).items()}, **odd}

    def test_split(self):
        prog = programs()["sleeves_and_splits"][0]
        for engine in ENGINES:
            for value, shown in ((None, "nan"), (NAN, "nan"), (0.0, "0.0"), (-2.0, "-2.0"), (INF, "inf")):
                with self.subTest(engine=engine, value=value):
                    live = prog.live(engine=engine)
                    live.update(**self.bar(prog))
                    with self.assertRaises(ValueError) as e:
                        live.update(**self.bar(prog, _split=value))
                    self.assertEqual(str(e.exception), f"`_split` at row 1 is {shown}: {SPLIT_RULE}")
                    with self.assertRaises(ValueError) as e:  # by position, as by name
                        live.update(*[self.bar(prog, _split=value)[n] for n, _ in prog.inputs])
                    self.assertEqual(str(e.exception), f"`_split` at row 1 is {shown}: {SPLIT_RULE}")
                    panel = prog.live(universe=["A"], engine=engine)
                    with self.assertRaises(ValueError) as e:
                        panel.update(T0, {"A": self.bar(prog, _split=value)})
                    self.assertEqual(str(e.exception), f"`_split` of `A` is {shown}: {SPLIT_RULE}")

    def test_an_assembler_refuses_a_bad_split_at_its_tick(self):
        prog = programs()["sleeves_and_splits"][0]
        live = prog.live(universe=["A", "B"])
        asm = live.assembler()
        with self.assertRaisesRegex(ValueError, "`_split` of `A` is 0.0"):
            asm.push("A", T0, self.bar(prog, _split=0.0))
        self.assertIsNone(asm.open)

    def test_category(self):
        for engine in ENGINES:
            live = grouped.live(engine=engine)
            live.update(1.0, 1)
            with self.assertRaises(ValueError) as e:
                live.update(1.0, 0.5)
            with self.assertRaises(ValueError) as b:
                grouped.backtest({"close": [1.0, 1.0], "cat": [1.0, 0.5]}, engine=engine)
            self.assertEqual(str(e.exception), str(b.exception))
            for label in ("tech", "1"):
                before = live.state_bytes()
                with self.assertRaisesRegex(TypeError, "Category input `cat` is the label .*fixed codes"):
                    live.update(1.0, label)
                self.assertEqual(before, live.state_bytes())


class Refusals(unittest.TestCase):
    """A refusal comes before anything changes."""

    def test_a_value_that_is_not_a_number(self):
        good = {"close": 1.0, "x": 1.0, "flag": True, "volume": 1.0}
        for engine in ENGINES:
            for bad in ("abc", 1j, pd.NaT, [1.0], 10**400):
                for name in good:
                    with self.subTest(engine=engine, value=bad, input=name):
                        live = plain.live(engine=engine)
                        live.update(**good)
                        before = live.state_bytes()
                        with self.assertRaises((TypeError, ValueError, OverflowError)):
                            live.update(**{**good, name: bad})
                        self.assertEqual(before, live.state_bytes())

    def test_a_logged_value_is_checked_before_the_engine_runs(self):
        prog = programs()["ticks_and_splits"][0]
        for engine in ENGINES:
            live = prog.live(engine=engine)
            bar = {n: v[0] for n, v in columns(prog, 1).items()}
            live.update(**bar)
            before = state(live)
            with self.assertRaises(TypeError):
                live.update(**{**bar, "close": np.datetime64("2024-01-01")})  # a number to the tick check only
            self.assertEqual(before, state(live))

    def test_a_refused_warmup(self):
        """A bad ``_split``, or a bad price after it, leaves a warmup's live object, pending splits included."""
        prog = programs()["ticks_and_splits"][0]
        for engine in ENGINES:
            for name, value in (("_split", 0.0), ("_split", NAN), ("close", 0.1)):
                for given in ((True, False) if name == "close" else (True,)):
                    with self.subTest(engine=engine, input=name, value=value, split_given=given):
                        cols = columns(prog, 1)
                        cols[name][LATER] = value
                        frame, kw = pd.DataFrame(cols, index=pd.DatetimeIndex(STAMPS)), {}
                        if not given:
                            frame = frame.drop(columns="_split")
                            kw["actions"] = {"effective": [STAMPS[3]], "kind": ["split"], "value": [2.0]}
                        _, refused = refusal(prog.backtest, frame, engine=engine, **kw)
                        live = prog.live(engine=engine)
                        quiet(live.event, "actions", known_at=T0, effective=STAMPS[4], split=3.0)
                        before = state(live)
                        _, live_refused = refusal(live.warmup, frame, **kw)
                        self.assertIsNotNone(refused)
                        self.assertEqual(str(refused), str(live_refused))
                        self.assertEqual(before, state(live))

    def test_a_refused_action(self):
        """An action a live strategy that adjusts prices refuses isn't queued for its prices either."""
        def rules(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=where(adjusted(close) > 0, 1, 0))
        prog = strategy(rules, sleeves=1)
        for engine in ENGINES:
            for kw, args in (({}, ()), ({"universe": ["A"]}, ("A",))):
                live = prog.live(engine=engine, **kw)
                before = live.state_bytes()
                with self.assertRaises(ValueError):
                    live.event("actions", *args, known_at=T0, effective="5", split=2.0)
                self.assertEqual(before, live.state_bytes())


class Times(unittest.TestCase):
    def test_a_time_past_the_nanosecond_range(self):
        far = np.datetime64("2500-01-01T00:00:00.000007", "us")
        want = float(clock.to_us(np.array([far]))[0])
        self.assertEqual(clock.scalar_us(far), want)
        self.assertEqual(clock.scalar_us(pd.Timestamp(far)), want)
        self.assertEqual(clock.scalar_us(pd.Timestamp(far).to_pydatetime()), want)


class ActionsTableTimes(unittest.TestCase):
    """A table in the event input's form splits on the same bar whatever the unit of its ``effective`` column."""

    def test_every_unit(self):
        def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=where(close > 0, 1, 0))
        prog = strategy(rules, splits=True, sleeves=1)
        px = np.where(np.arange(10) < 5, 100.0, 50.0)
        days = pd.date_range("2024-01-01", periods=10, freq="D")
        bars = pd.DataFrame({n: px for n in ("open", "high", "low", "close")}, index=days)
        long = pd.concat({"A": bars}).swaplevel()
        us = [days[5].value // 1000]
        base = {"known_at": us, "split": [2.0], "cash": [0.0], "roll": [1.0]}
        want = np.where(np.arange(10) == 5, 2.0, 1.0)
        for unit in ("s", "ms", "us", "ns"):
            for tz in (None, "UTC", "America/New_York"):
                stamps = pd.Series([days[5]]).astype(f"datetime64[{unit}]")
                if tz is not None:
                    stamps = stamps.dt.tz_localize("UTC").dt.tz_convert(tz)
                actions = pd.DataFrame({**base, "effective": stamps})
                for engine in ENGINES:
                    with self.subTest(unit=unit, tz=tz, engine=engine):
                        self.check(prog, bars, long, actions, want, engine)
                    ints = pd.DataFrame({**base, "effective": us})
                    self.check(prog, bars, long, ints, want, engine)

    def check(self, prog, bars, long, actions, want, engine):
        single = quiet(prog.backtest, bars, actions=actions, engine=engine).bars["position"]
        self.assertEqual(single.iloc[5], 2 * single.iloc[4])
        self.assertEqual(single.iloc[4], single.iloc[1])
        panel_actions = actions.assign(instrument="A")
        for res in (quiet(prog.backtest, long, actions=panel_actions, engine=engine),
                    quiet(prog.live(universe=["A"], engine=engine).warmup, long, actions=panel_actions),
                    quiet(prog.live(engine=engine).warmup, bars, actions=actions)):
            np.testing.assert_array_equal(res.bars["position"].to_numpy(), single.to_numpy())
        from weir.actions import split_column, unadjust
        np.testing.assert_array_equal(split_column(bars, actions).to_numpy(), want)
        back = unadjust(bars * 0 + 50.0, actions, bars.index[-1])
        np.testing.assert_array_equal(back["close"].to_numpy(), np.where(np.arange(10) < 5, 100.0, 50.0))


class Delisting(unittest.TestCase):
    """A blank ``_delist`` isn't a delisting: the engines hold the position, so live keeps the instrument."""

    def test_a_blank(self):
        for name in ("sleeves_and_splits", "weights"):
            prog = programs()[name][0]
            for engine in ENGINES:
                for value, stays in ((None, True), (NAN, True), (0.0, True), (False, True), (True, False)):
                    with self.subTest(program=name, engine=engine, value=value):
                        live = prog.live(universe=["A", "B"], engine=engine)
                        rows = {i: {n: v[0] for n, v in columns(prog, 1).items()} for i in "AB"}
                        rows["B"]["_delist"] = value
                        live.update(T0, rows)
                        self.assertEqual(live.universe, ["A", "B"] if stays else ["A"])


class CategoryColumns(unittest.TestCase):
    """An object column of numbers and blanks holds those codes, as a float column, a wide panel and live read them."""

    NUMBERS = {
        "ints": [7, 1, None, 0], "floats": [7.0, 1.0, NAN, 0.0], "NA": [7, 1, pd.NA, 0], "NaT": [7, 1, pd.NaT, 0],
        "bools": [True, False, None, True], "a bool among numbers": [7, True, None, 0.0],
        "Decimal": [Decimal(7), Decimal(1), None, Decimal(0)], "Fraction": [Fraction(7), Fraction(1), None, 0],
        "numpy scalars": [np.int64(7), np.float32(1), None, np.bool_(False)], "blanks": [None] * 4}
    LABELS = {"numeric text": (["7", "1", None, "0"], [2, 1, NAN, 0]),
              "a label among numbers": ([7, "tech", None, 1], [1, 2, NAN, 0])}

    @staticmethod
    def program():
        @signal
        def code(close: Price, cat: Category):
            return {f"is_{k}": where(cat == k, 1.0, 0.0) for k in (0, 1, 2, 7)}
        return code

    def codes(self, out) -> list:
        """The code of each row (NaN for a blank), from ``program``'s outputs."""
        rows = [list(map(float, r)) for r in np.asarray(out)]
        return [NAN if math.isnan(r[0]) else dict(zip(map(tuple, np.eye(4)), (0, 1, 2, 7)))[tuple(r)] for r in rows]

    def backtests(self, values):
        cat = np.empty(len(values), dtype=object)
        cat[:] = values
        close, days = [1.0] * len(values), pd.date_range("2024-01-01", periods=len(values))
        long = pd.MultiIndex.from_product([days, ["A"]])
        prog = self.program()
        for engine in ENGINES:
            yield prog.backtest(pd.DataFrame({"close": close, "cat": pd.Series(cat, dtype=object)}), engine=engine)
            yield prog.backtest(pd.DataFrame({"close": close, "cat": cat}, index=long), engine=engine)

    def test_numbers(self):
        for what, values in self.NUMBERS.items():
            with self.subTest(what):
                want = [NAN if pd.isna(v) else float(v) for v in values]
                for out in self.backtests(values):
                    np.testing.assert_array_equal(self.codes(out), want)
                live = self.program().live()
                got = [list(live.update(1.0, None if pd.isna(v) else v).values()) for v in values]
                np.testing.assert_array_equal(self.codes(got), want)

    def test_labels_are_numbered_as_before(self):
        for what, (values, want) in self.LABELS.items():
            with self.subTest(what):
                for out in self.backtests(values):
                    np.testing.assert_array_equal(self.codes(out), want)

    def test_a_number_that_is_not_a_code_is_refused(self):
        for bad in (0.5, INF, Decimal("1.5")):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, "whole-number codes or labels; row 1 is"):
                list(self.backtests([7, bad, None, 1]))

    def test_an_event_field(self):
        @signal
        def code(t: Time, close: Price, e: Events(kind=Category, bar="1h")):
            return {f"is_{k}": where(e.kind == k, 1.0, 0.0) for k in (0, 1, 2, 7)}
        bars = pd.DataFrame({"close": [1.0] * 4}, index=pd.DatetimeIndex(STAMPS[:4]))
        for values, want in (([7, 1, None, 0], [7, 1, NAN, 0]), (["b", "a", None, "b"], [0, 1, NAN, 0])):
            table_ = pd.DataFrame({"known_at": [s + pd.Timedelta(minutes=30) for s in STAMPS[:4]],
                                   "kind": pd.Series(values, dtype=object)})
            for engine in ENGINES:
                np.testing.assert_array_equal(self.codes(code.backtest(bars, e=table_, engine=engine)), want)


class Revisions(unittest.TestCase):
    """An event's ``revision`` is a whole number: a backtest's table and a live push refuse the same ones."""

    def test_what_is_refused(self):
        @signal
        def latest(t: Time, close: Price, e: Events(px=Price, bar="1h", period=True, revision=True, vintage="pit")):
            return e.latest(e.px)
        bars = pd.DataFrame({"close": [1.0] * 4}, index=pd.DatetimeIndex(STAMPS[:4]))
        for engine in ENGINES:
            for value, taken in ((0.0, True), (2.0, True), (-1.0, True), (0.5, False), (NAN, False), (INF, False),
                                 (-INF, False)):
                with self.subTest(engine=engine, value=value):
                    event = {"known_at": STAMPS[1], "px": 1.0, "period": T0, "revision": value}
                    _, refused = refusal(latest.backtest, bars, e=pd.DataFrame([event]), engine=engine)
                    live = latest.live(engine=engine)
                    before = live.state_bytes()
                    _, live_refused = refusal(live.event, "e", **event)
                    self.assertEqual((refused is None, live_refused is None), (taken, taken))
                    if not taken:
                        self.assertRegex(str(refused), "`revision` of `e` must be whole numbers; row 0 is")
                        self.assertEqual(before, live.state_bytes())


if __name__ == "__main__":
    unittest.main()
