"""The live update's fast paths (audit 0.8, S1, S2, S4 and S5) against the code they bypass.

Each fast path must give the same result as the column code it replaces, bit for bit, and fall back to that code,
with its exact error, for anything it doesn't settle itself. The references below are the old code, kept verbatim:
``tick_counts`` / ``to_us`` on a one-element array, the strategy's names re-derived from its IR, and the stream's
``weir_stream_update`` with its second call for a NaN output. Inputs are built from integers only, so the expected
values are the same on every platform.
"""

from __future__ import annotations

import datetime as dt
import importlib
import os
import sys
import math
import struct
import unittest
from fractions import Fraction
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from weir import Orders, Price, Ratio, Time, Volume, clock, ema, engine_rust, rolling_mean, rolling_std, signal, strategy, ticks, where, zscore
from weir import engine_py, lag, fillna
from weir.compiler import LiveSignal
from weir.orders import BROKER_OUTPUTS, COLUMN_EMPTY, OWN_COLUMNS, Strategy

ENGINES = ["python", "rust"] if engine_rust.available() else ["python"]
TICKS = [Fraction(1, 100), Fraction(1, 4), Fraction(5), Fraction(1, 3), Fraction(3, 8), Fraction(1, 2**20),
         Fraction(1, 10**8), Fraction(25, 2)]


def bits(x):
    return struct.pack("<d", x)


def outcome(fn, *args, **kw):
    """``("ok", bits)`` or ``(exception type, message)``: equal outcomes mean the same float or the same error."""
    try:
        v = fn(*args, **kw)
    except Exception as e:  # noqa: BLE001 (the type and text are what is compared)
        return type(e).__name__, str(e)
    return "ok", bits(v)


def old_tick_count(value, tick, name, row=0):
    """The live path before S1: the column check on a one-element array."""
    return float(ticks.tick_counts(np.array([value], dtype=np.float64), tick, name, start=row)[0])


def old_scalar_us(v, name="t"):
    """The live path before S2: integer microseconds through the column check on a one-element array."""
    if isinstance(v, (dt.datetime, np.datetime64, pd.Timestamp)):
        return clock.scalar_us(v, name)  # unchanged: the fast path doesn't take these
    return float(clock.to_us(np.array([v], dtype=np.float64), name)[0])


def price_cases(tick: Fraction) -> list:
    """Prices on, near and off the grid, at the rounding and range edges, as several Python and numpy types."""
    p, q = tick.numerator, tick.denominator
    rng = np.random.default_rng(20261219)
    grid = [float(int(k) * p / q) for k in rng.integers(-10**6, 10**6, 400)]
    grid += [float(int(k) * p / q) for k in rng.integers(-2**49, 2**49, 100)]
    out = list(grid)
    for g in grid[:150]:
        for frac in (Fraction(1, 2), Fraction(1, 8), Fraction(1, 10**6), Fraction(9, 10**7), Fraction(11, 10**7),
                     Fraction(3, 25)):
            d = float(frac * tick)
            out += [g + d, g - d, float(np.nextafter(g + d, math.inf)), float(np.nextafter(g - d, -math.inf))]
    for j in range(-40, 41):  # around the 2^48 switch to exact arithmetic, and the 2^53 limit
        for base in (2**48, 2**53):
            out += [float(base + j) * p / q, -float(base + j) * p / q]
    out += [0.0, -0.0, math.nan, -math.nan, math.inf, -math.inf, 1e-7, -1e-7, -3e-7, 5e-324, -5e-324,
            float(p) / q / 2, -float(p) / q / 2, 1.5 * p / q, 2.5 * p / q, -2.5 * p / q, 1e308, -1e308]
    out += [np.float64(-0.0), np.float32(0.25), np.float16(-0.5), np.longdouble(0.25), np.int64(3), np.int8(-1),
            np.uint64(2**63), 7, -12, True, False, 2**60, -(2**60), 2**70, "0.25", "-0.0", None, [1.0]]
    return out


class TickCount(unittest.TestCase):
    """S1: ``ticks.tick_count`` is ``tick_counts`` on one value."""

    def test_same_count_or_error_as_the_column(self):
        for tick in TICKS:
            for v in price_cases(tick):
                with self.subTest(tick=tick, value=repr(v)):
                    self.assertEqual(outcome(ticks.tick_count, v, tick, "close", row=17),
                                     outcome(old_tick_count, v, tick, "close", 17))

    def test_negative_zero_keeps_its_sign(self):
        for tick in TICKS:
            for v in (-0.0, -1e-7 * float(tick), np.float64(-0.0)):
                with self.subTest(tick=tick, value=v):
                    c = ticks.tick_count(v, tick, "x")
                    self.assertEqual(c, 0.0)
                    self.assertEqual(math.copysign(1.0, c), -1.0)
        self.assertEqual(math.copysign(1.0, ticks.tick_count(0.0, Fraction(1, 100), "x")), 1.0)

    def test_near_grid_points_round_like_rint(self):
        # values a hair off each grid point, where round() and np.rint must pick the same count and sign
        tick = Fraction(1, 4)
        for k in range(-20, 21):
            v = (k + 1e-7) / 4
            self.assertEqual(bits(ticks.tick_count(v, tick, "x")), bits(old_tick_count(v, tick, "x")))

    def test_errors_name_the_live_row(self):
        @signal
        def f(close: Price(tick=0.01)) -> Price(tick=0.01):
            return close

        for engine in ENGINES:
            with self.subTest(engine=engine):
                live = f.live(engine=engine)
                live.update(1.0)
                live.update(1.01)
                with self.assertRaises(ValueError) as e:
                    live.update(1.005)
                self.assertEqual(str(e.exception), "input `close` at row 2: 1.005 is off the tick grid for tick 0.01")
                with self.assertRaises(ValueError) as e:
                    live.update(2.0 ** 60)
                self.assertIn("at row 2: 1.152921504606847e+18 is outside ±2^53 ticks", str(e.exception))

    def test_live_equals_backtest_on_both_engines(self):
        @signal
        def g(close: Price(tick=0.25), vol: Volume) -> {"c": Price(tick=0.25), "z": Ratio}:
            return {"c": close, "z": zscore(close, 5)}

        k = np.arange(-300, 300)
        close = np.concatenate([k / 4, [-0.0, np.nan, 2.0 ** 50, -(2.0 ** 50) + 0.25, (2**51 + 1) / 4, 1e-7, -1e-7]])
        vol = np.ones(len(close))
        for engine in ENGINES:
            with self.subTest(engine=engine):
                hist = g.backtest(close=close, vol=vol, engine=engine)
                live = g.live(engine=engine)
                rows = [live.update(c, v) for c, v in zip(close.tolist(), vol.tolist())]
                for name in ("c", "z"):
                    a = np.array([r[name] for r in rows])
                    b = np.asarray(hist[name], dtype=np.float64)
                    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
                    ok = ~np.isnan(b)
                    np.testing.assert_array_equal(a[ok].view(np.uint64), b[ok].view(np.uint64))
                # numpy scalars and ints give the same outputs as floats
                live2 = g.live(engine=engine)
                for c, v, r in zip(close, vol, rows):
                    self.assertEqual({n: bits(x) for n, x in live2.update(np.float64(c), int(v)).items()},
                                     {n: bits(x) for n, x in r.items()})


def time_cases() -> list:
    """Timestamps as integer microseconds of several types, at the edges of ``to_us``'s check, and as datetimes."""
    m = 2**53
    out = [0, -0.0, 0.0, 1_700_000_000_000_000, 1.7e15, -1, 1, m, -m, float(m), -float(m), m + 1, -(m + 1),
           float(m) + 2, 2**63, 2**80, 0.5, -0.5, 1e15 + 0.5, float(np.nextafter(2.0**52, 0)), 2.0**52 + 1,
           math.nan, math.inf, -math.inf, True, False, np.int64(1_700_000_000_000_000), np.int32(-5),
           np.uint64(2**63), np.float64(1.7e15), np.float32(16_777_216.0), np.float32(0.5), np.float16(2.0),
           np.longdouble(3.0), np.timedelta64(5, "us"), "17", None, [1.0]]
    rng = np.random.default_rng(3)
    out += [int(k) for k in rng.integers(-2**53, 2**53, 300)] + [float(k) for k in rng.integers(0, 2**62, 50)]
    utc, ny = dt.timezone.utc, ZoneInfo("America/New_York")
    out += [dt.datetime(2024, 3, 10, 6, 59, 59, 999_999), dt.datetime(2024, 3, 10, 7, 0, tzinfo=utc),
            dt.datetime(2024, 3, 10, 3, 0, tzinfo=ny), dt.datetime(2024, 11, 3, 1, 30, tzinfo=ny, fold=1),
            dt.datetime(1969, 12, 31, 23, 59, 59, 999_999), pd.Timestamp("2024-01-01 00:00:00.000001"),
            pd.Timestamp("2024-01-01", tz="Asia/Tokyo"), pd.Timestamp("2024-01-01 00:00:00.0000005"),
            np.datetime64("2024-01-01T00:00:00.123456789"), np.datetime64("NaT", "ns"), pd.NaT]
    return out


class TimeInput(unittest.TestCase):
    """S2: ``clock.scalar_us`` takes integer microseconds without the column check."""

    def test_same_float_or_error_as_the_column(self):
        for v in time_cases():
            with self.subTest(value=repr(v)):
                self.assertEqual(outcome(clock.scalar_us, v, "t"), outcome(old_scalar_us, v, "t"))

    def test_negative_zero(self):
        self.assertEqual(bits(clock.scalar_us(-0.0)), bits(old_scalar_us(-0.0)))

    def test_live_equals_backtest_on_both_engines(self):
        @signal
        def gap(t: Time, close: Price) -> Ratio:
            return (close - rolling_mean(close, "5min")) / rolling_std(close, "7min")

        us = 1_700_000_000_000_000 + np.arange(40) * 60_000_000
        close = np.arange(40, dtype=np.float64) % 7
        naive = [dt.datetime(2023, 11, 14, 22, 13, 20) + dt.timedelta(minutes=i) for i in range(40)]
        aware = [(d.replace(tzinfo=dt.timezone.utc)).astimezone(ZoneInfo("Europe/London")) for d in naive]
        feeds = {"int": us.tolist(), "float": us.astype(np.float64).tolist(), "np.int64": list(us),
                 "np.float64": list(us.astype(np.float64)), "naive": naive, "aware": aware}
        for engine in ENGINES:
            hist = np.asarray(gap.backtest(t=us, close=close, engine=engine), dtype=np.float64)
            for kind, ts in feeds.items():
                with self.subTest(engine=engine, kind=kind):
                    live = gap.live(engine=engine)
                    a = np.array([live.update(t, c) for t, c in zip(ts, close.tolist())])
                    np.testing.assert_array_equal(np.isnan(a), np.isnan(hist))
                    ok = ~np.isnan(hist)
                    np.testing.assert_array_equal(a[ok].view(np.uint64), hist[ok].view(np.uint64))

    def test_errors_are_unchanged(self):
        @signal
        def s(t: Time, close: Price) -> Price:
            return close

        for engine in ENGINES:
            with self.subTest(engine=engine):
                live = s.live(engine=engine)
                live.update(10, 1.0)
                for bad in (math.nan, 1.5, math.inf, 2.0**54):
                    with self.assertRaises(ValueError) as e:
                        live.update(bad, 1.0)
                    self.assertEqual(str(e.exception), outcome(old_scalar_us, bad, "t")[1])
                with self.assertRaises(ValueError) as e:
                    live.update(9, 1.0)
                self.assertIn("went backwards", str(e.exception))
                self.assertEqual(live.update(10.0, 2.0), 2.0)


def old_layout(s):
    """The broker's names and the base columns, derived from the IR as every live bar did before S4."""
    node = next(n for n in s.ir.nodes if n.op == "broker")
    names = engine_py.broker_output_names(node.params)
    return names, list(BROKER_OUTPUTS) + [n for n in names if n in OWN_COLUMNS]


def old_pad_values(s, v):
    names, base = old_layout(s)
    k = len(names)
    if list(names) == base:
        return v
    items = list(v.items())
    return {**{n: v[n] if n in v else COLUMN_EMPTY[n] for n in base}, **dict(items[k:])}


GOLDEN = ["account_rules", "calendar_fields", "capacity", "cost_series", "entry_orders", "margin", "percent_costs",
          "splits", "trade_management"]


def golden_strategies():
    """``(label, module, strategy)`` for every golden program's strategies: brokers with every column set."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    out = []
    for g in GOLDEN:
        m = importlib.import_module(f"{g}_golden_program")
        for fn in ("strategy", "panel_strategy", "eod_strategy", "worst_strategy", "cases_strategy"):
            if hasattr(m, fn):
                out.append((f"{g}.{fn}", m, getattr(m, fn)()))
    return out


@strategy
def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
    m = rolling_mean(close, 5)
    return Orders(entry=close > m, exit=close < m)


class StrategyColumns(unittest.TestCase):
    """S4: a strategy's broker names are derived once per IR, with the same values and order as before."""

    def test_layout_matches_the_ir_on_every_broker(self):
        for label, _, s in golden_strategies():
            with self.subTest(strategy=label):
                names, base = old_layout(s)
                self.assertEqual(s._broker_names, names)
                self.assertEqual(s._base_columns, base)
                self.assertEqual(s._broker_outputs, len(names))
                self.assertEqual(s.bar_columns, base + list(s.output_names[len(names):]))
                v = {n: float(i) for i, n in enumerate(s.output_names)}
                self.assertEqual(list(s._pad_values(dict(v)).items()), list(old_pad_values(s, dict(v)).items()))

    def test_a_new_ir_is_never_read_from_the_cache(self):
        _, _, a = golden_strategies()[0]
        b = trend
        a._broker_layout()
        state = a.__dict__.copy()
        try:
            a.ir = b.ir  # as Strategy.__init__ does when it compiles a second time
            self.assertEqual(a._broker_names, old_layout(b)[0])
            self.assertEqual(a._base_columns, old_layout(b)[1])
        finally:
            a.__dict__.clear()
            a.__dict__.update(state)

    def test_pickle_leaves_the_cache_out(self):
        trend._broker_layout()
        self.assertIn("_layout", trend.__dict__)
        state = trend.__getstate__()
        self.assertNotIn("_layout", state)
        self.assertEqual(set(state), set(trend.__dict__) - {"_layout", "_made_at"})

    def test_live_steps_are_unchanged_on_both_engines(self):
        k = np.arange(300)
        close = 100.0 + (k * 7 % 23) - (k * 3 % 11) * 0.5
        cols = dict(open=close - 0.25, high=close + 1.0, low=close - 1.0, close=close)
        for engine in ENGINES:
            with self.subTest(engine=engine):
                hist = trend.backtest(pd.DataFrame(cols), engine=engine).bars
                fast, raw = trend.live(engine=engine), trend.live(engine=engine)
                for i in range(len(close)):
                    row = {n: float(c[i]) for n, c in cols.items()}
                    step = fast.update(**row)
                    ref = old_pad_values(trend, LiveSignal.update(raw, **row))
                    self.assertEqual(list(step.values), list(ref))
                    self.assertEqual([bits(x) for x in step.values.values()], [bits(x) for x in ref.values()])
                    self.assertEqual(list(step.values), list(hist.columns))
                    np.testing.assert_array_equal(np.array(list(step.values.values())), hist.iloc[i].to_numpy())


def old_update(stream, values):
    """``RustStream.update`` before S5: fill one by one, ``weir_stream_update``, and a second call on NaN."""
    buf = stream._buf
    for i, v in enumerate(values):
        buf[i] = v
    lib, h = stream._lib, stream._h
    v = lib.weir_stream_update(h, buf, stream._n)
    if v != v and lib.weir_stream_last_error(h, None, None, 0):
        raise stream._error("updating")
    stream._taken()
    return v


def old_update_all(stream, values):
    buf = stream._buf
    for i, v in enumerate(values):
        buf[i] = v
    if stream._lib.weir_stream_update_into(stream._h, buf, stream._n, stream._out, stream._n_out) != 0:
        raise stream._error("updating")
    stream._taken()
    return list(stream._out)


@signal
def mean_rev(close: Price, vol: Volume) -> Ratio:
    z = (close - ema(close, 20)) / rolling_std(close, 20)
    return z.where(vol > rolling_mean(vol, 50))


@signal
def cross(close: Price) -> Ratio:
    f, s = ema(close, 3), ema(close, 7)
    return fillna(where((f > s) & (lag(f, 1) <= lag(s, 1)), 1.0, 0.0), 0.0)


@signal
def stamped(t: Time, close: Price) -> {"z": Ratio, "m": Price}:
    return {"z": (close - rolling_mean(close, "3min")) / rolling_std(close, "3min"), "m": rolling_mean(close, 4)}


def tape(n=400):
    k = np.arange(n)
    close = 100.0 + (k * 13 % 29) * 0.25 - (k * 5 % 17) * 0.5
    close[::37] = np.nan
    vol = 1.0 + (k * 7 % 11)
    return close, vol


@unittest.skipUnless(engine_rust.available(), "the Rust engine isn't built")
class Binding(unittest.TestCase):
    """S5: the tick calls through ``weir_stream_update_checked`` with arguments built once."""

    def pair(self, sig):
        return sig.live(engine="rust")._stream, sig.live(engine="rust")._stream

    def test_same_outputs_and_state_as_the_old_call(self):
        close, vol = tape()
        k = np.arange(len(close))
        t = 1_700_000_000_000_000 + k * 30_000_000
        for sig, rows in [(mean_rev, list(zip(close.tolist(), vol.tolist()))),
                          (mean_rev, [(np.float64(c), int(v)) for c, v in zip(close, vol)]),
                          (cross, [(c,) for c in close.tolist()]), (cross, [[c] for c in close]),
                          (stamped, list(zip(t.astype(float).tolist(), close.tolist())))]:
            with self.subTest(signal=sig.name, kind=type(rows[0][0]).__name__):
                new, old = self.pair(sig)
                for row in rows:
                    if sig.output_names is None:
                        self.assertEqual(bits(new.update(row)), bits(old_update(old, row)))
                    else:
                        self.assertEqual([bits(x) for x in new.update_all(row)],
                                         [bits(x) for x in old_update_all(old, row)])
                self.assertEqual(new.snapshot(), old.snapshot())

    def test_nan_outputs_are_values_not_errors(self):
        new, _ = self.pair(mean_rev)
        out = [new.update((math.nan, 1.0)) for _ in range(5)]
        self.assertTrue(all(math.isnan(x) for x in out))

    def test_a_rejected_tick_raises_the_same_error_and_changes_nothing(self):
        new, old = self.pair(stamped)
        for row in [(100.0, 1.0), (160_000_000.0, 2.0)]:
            new.update_all(row), old_update_all(old, row)
        before = new.snapshot()
        for bad in [(50.0, 3.0), (math.nan, 3.0)]:
            with self.assertRaises(ValueError) as a:
                new.update_all(bad)
            with self.assertRaises(ValueError) as b:
                old_update_all(old, bad)
            self.assertEqual(str(a.exception), str(b.exception))
            self.assertEqual(new.snapshot(), before)
        self.assertEqual([bits(x) for x in new.update_all((200_000_000.0, 4.0))],
                         [bits(x) for x in old_update_all(old, (200_000_000.0, 4.0))])

        @signal
        def one(t: Time, close: Price) -> Price:
            return close

        new, old = one.live(engine="rust")._stream, one.live(engine="rust")._stream
        new.update((10.0, 1.0)), old_update(old, (10.0, 1.0))
        with self.assertRaises(ValueError) as a:
            new.update((5.0, 2.0))
        with self.assertRaises(ValueError) as b:
            old_update(old, (5.0, 2.0))
        self.assertEqual(str(a.exception), str(b.exception))
        self.assertEqual(new.snapshot(), old.snapshot())
        self.assertEqual(bits(new.update((11.0, math.nan))), bits(old_update(old, (11.0, math.nan))))

    def test_values_the_slice_refuses_are_filled_as_before(self):
        new, old = self.pair(mean_rev)
        for row in [[1.0, 2.0], [1.5, 2.0], [2.0, 3.0]]:
            self.assertEqual(bits(new.update(iter(row))), bits(old_update(old, iter(row))))
            self.assertEqual(bits(new.update(x for x in row)), bits(old_update(old, (x for x in row))))
        for bad in [(1.0, "x"), (1.0, None)]:
            with self.assertRaises(TypeError) as a:
                new.update(bad)
            with self.assertRaises(TypeError) as b:
                old_update(old, bad)
            self.assertEqual(str(a.exception), str(b.exception))

    def test_a_restored_handle_is_rebound(self):
        # as RustStream._feed_events does when a history fails: a restored handle replaces ``_h``, then ``_bind``
        close, vol = tape(60)
        s, ref = self.pair(mean_rev)
        for c, v in zip(close[:30].tolist(), vol[:30].tolist()):
            s.update((c, v)), old_update(ref, (c, v))
        lib = s._lib
        fresh = engine_rust._restore(lib, lib.weir_stream_restore, s._program._h, s.snapshot())
        lib.weir_stream_free(s._h)
        s._h = fresh
        s._bind()
        for c, v in zip(close[30:].tolist(), vol[30:].tolist()):
            self.assertEqual(bits(s.update((c, v))), bits(old_update(ref, (c, v))))
        self.assertEqual(s.snapshot(), ref.snapshot())

    def test_live_equals_backtest_on_both_engines(self):
        close, vol = tape()
        for engine in ENGINES:
            with self.subTest(engine=engine):
                hist = np.asarray(mean_rev.backtest(close=close, vol=vol, engine=engine), dtype=np.float64)
                live = mean_rev.live(engine=engine)
                a = np.array([live.update(c, v) for c, v in zip(close.tolist(), vol.tolist())])
                np.testing.assert_array_equal(np.isnan(a), np.isnan(hist))
                ok = ~np.isnan(hist)
                np.testing.assert_array_equal(a[ok].view(np.uint64), hist[ok].view(np.uint64))


class FuturesChainGrid(unittest.TestCase):
    """S1 at ``futures.py``'s live chain: a contract bar's prices are on the spec's grid exactly when
    ``tick_counts`` on a one-element array says so, and an off-grid price is refused with the same message."""

    def test_the_chain_accepts_and_refuses_as_the_column_does(self):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from test_futures import table, us
        from test_futures_roll import long_from_entry

        from weir import futures as wf

        spec = wf.NQ
        t = us("2026-12-10 04:30")
        cases = price_cases(spec.tick)[::7] + [-0.0, 0.0, math.nan, 21000.25, 21000.1]
        cases = [v for v in cases if isinstance(v, (float, np.floating))]
        for engine in ENGINES:
            lv = long_from_entry().live(contracts=table(), engine=engine)
            for v in cases:
                with self.subTest(engine=engine, value=repr(v)):
                    old = outcome(old_tick_count, v, spec.tick, "close")
                    bar = {"open": 1.0, "high": 1.0, "low": 1.0, "close": v, "volume": 1.0}
                    try:
                        lv._parse(t, {"NQZ26": bar})
                        got = "ok"
                    except ValueError as e:
                        got = str(e)
                    if old[0] == "ok":
                        self.assertEqual(got, "ok")
                    else:
                        self.assertEqual(got, f"chain bars: the close of NQZ26 at {wf._iso(t)} is {float(v)!r}, "
                                              f"off NQ's tick grid ({float(spec.tick)})")
            self.assertEqual(lv.stage.row, -1)  # nothing was fed


if __name__ == "__main__":
    unittest.main()
