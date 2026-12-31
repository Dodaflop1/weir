"""W0949, a `stop=` that a trade never had, and W0957, an entry that can never buy without a position (design 0036, §18)."""

import math
import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import (Orders, Price, Ratio, Trade, both, either, engine_py, from_entry, lag, limit, order_checks,  # noqa: E402
                  part, risk, rolling_mean, trail, units, where)
from weir.orders import Strategy  # noqa: E402

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
nan = math.nan


def frame(sig, lvl=nan, px=100.0, exit_=0.0):
    n = len(sig)
    c = np.broadcast_to(np.asarray(px, dtype=float), n)
    return pd.DataFrame({"open": c, "high": c + 0.5, "low": c - 0.5, "close": c, "sig": np.asarray(sig, dtype=float),
                         "lvl": np.broadcast_to(lvl, n), "out": np.broadcast_to(exit_, n)})


def out(n):
    """An exit asked for at the last close but one, so that every trade is closed."""
    return [0.0] * (n - 2) + [1.0, 0.0]


def make(orders, **kw):
    kw.setdefault("size", units(1))

    def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio, lvl: Price, out: Ratio,
              trade: Trade) -> Orders:
        return orders(close, sig, lvl, out, trade)
    return Strategy(rules, "checked", **kw)


def told(s, df, engine=None):
    """The two codes' messages, on one engine or the same on both."""
    out = []
    for e in ENGINES if engine is None else [engine]:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            s.backtest(df, engine=e)
        out.append([str(x.message) for x in w if str(x.message)[:5] in ("W0949", "W0957")])
    assert all(o == out[0] for o in out)
    return out[0]


class NoStop(unittest.TestCase):
    def one(self, lvl, sig=(1, 0, 0, 0, 0), exit_=(0, 0, 0, 1, 0), **kw):
        return told(make(lambda c, s, lv, x, t: Orders(entry=s, exit=x > 0.0, stop=lv, **kw)), frame(sig, lvl, exit_=exit_))

    def test_a_trade_that_never_had_one(self):
        self.assertEqual(self.one([nan] * 5), [
            "W0949: `checked` sets `stop=`, but 1 of its 1 closed trades never had one (the first opened at 1): at every close "
            "of the trade the stop was NaN, or the target beside it was. Give both a value at every close from the one that "
            "decides the entry on, or use `frozen=True`, or leave `stop=` out"])

    def test_no_false_alarm_for_a_stop_missing_on_some_bars(self):
        for bars in ((1,), (2,), (3,), (1, 2, 3)):
            self.assertEqual(self.one([90.0 if i in bars else nan for i in range(5)]), [], bars)
        self.assertEqual(self.one([90.0, nan, nan, nan, nan], frozen=True), [])  # read once, with the entry

    def test_a_frozen_stop_that_comes_too_late(self):
        self.assertEqual(len(self.one([nan, 90.0, 90.0, 90.0, 90.0], frozen=True)), 1)

    def test_a_blank_target_keeps_the_stop_out(self):
        s = make(lambda c, sg, lv, x, t: Orders(entry=sg, stop=c * 0.9, target=lv, exit=x > 0.0))
        self.assertEqual(len(told(s, frame([1, 0, 0, 0], exit_=out(4)))), 1)
        self.assertEqual(told(s, frame([1, 0, 0, 0], 120.0, exit_=out(4))), [])

    def test_an_open_trade_does_not_count(self):
        """Not yet: the stop may be due later, as this one from the trade's fifth bar on. Once closed, a trade counts."""
        self.assertEqual(self.one([nan] * 5, exit_=0.0), [])

        def late(c, s, lv, x, t):
            return Orders(entry=s, exit=x > 0.0, stop=where(t.bars >= 5.0, c * 0.9, nan))
        for bars, out, told_ in ((4, nan, 0), (12, nan, 0), (12, 3, 1), (12, 9, 0)):
            df = frame([1.0] + [0.0] * (bars - 1), exit_=[float(i == out) for i in range(bars)])
            self.assertEqual(len(told(make(late), df)), told_, (bars, out))
        # an open trade after a closed one that never had a stop: 1 of 1, not of 2
        got = told(make(late), frame([1, 0, 0, 1, 0, 0], exit_=[0, 0, 1, 0, 0, 0]))
        self.assertIn("1 of its 1 closed trades", got[0])

    def test_each_trade_by_itself(self):
        """Two trades with a stop and one without, a reversal between them."""
        lvl = [90.0, 90.0, nan, nan, nan, 90.0, 90.0, 90.0]
        got = told(make(lambda c, s, lv, x, t: Orders(entry=s, stop=lv, exit=x > 0.0, when_in_position="reverse")),
                   frame([1, 0, -1, 0, 1, 0, 0, 0], [v if v != v or i > 4 or i < 2 else 110.0 for i, v in enumerate(lvl)], exit_=out(8)))
        self.assertEqual(len(got), 1)
        self.assertIn("1 of its 3 closed trades never had one (the first opened at 3)", got[0])

    def test_what_is_left_out(self):
        """No `stop=`; a trail that waits for its activation; a trade that a close never saw; a breakeven's floor."""
        df = frame([1, 0, 0, 0, 0], exit_=out(5))
        for orders in (lambda c, s, lv, x, t: Orders(entry=s, exit=x > 0.0),
                       lambda c, s, lv, x, t: Orders(entry=s, exit=x > 0.0, stop=trail(from_entry(0.01), activate=from_entry(0.5))),
                       lambda c, s, lv, x, t: Orders(entry=s, exit=x > 0.0, stop=lv, exit_on_close=lag(s, 1) > 0.0),
                       lambda c, s, lv, x, t: Orders(entry=s, exit=x > 0.0, stop=from_entry(-0.1))):
            self.assertEqual(told(make(orders), df), [])
        self.assertEqual(len(told(make(lambda c, s, lv, x, t: Orders(entry=s, exit=x > 0.0, stop=trail(lv))), df)), 1)

    def test_rows_without_prices_say_nothing(self):
        """The entry fills, and no close with prices comes before the data ends: the stop had no close to be read at."""
        df = frame([1, 0, 0], [nan, 90.0, 90.0])  # (and it is still open)
        df.loc[2, ["open", "high", "low", "close"]] = nan
        self.assertEqual(told(make(lambda c, s, lv, x, t: Orders(entry=s, stop=lv)), df), [])

    def test_an_add_belongs_to_its_trade(self):
        got = told(make(lambda c, s, lv, x, t: Orders(entry=s, stop=lv, pyramiding=3, exit=part(x))),
                   frame([1, 1, 1, 0, 0, 0], [nan, 90.0, nan, nan, nan, nan], exit_=out(6)))
        self.assertEqual(got, [])
        got = told(make(lambda c, s, lv, x, t: Orders(entry=s, stop=lv, pyramiding=3, exit=part(x))), frame([1, 1, 1, 0, 0], exit_=out(5)))
        self.assertIn("1 of its 1 closed trades", got[0])

    def test_a_panel(self):
        s = make(lambda c, sg, lv, x, t: Orders(entry=sg, stop=lv, exit=x > 0.0), sleeves=2)
        t = pd.date_range("2024-01-01", periods=5, freq="1h", tz="UTC")
        a, b = frame([1, 0, 0, 0, 0], 90.0, exit_=out(5)).set_index(t), frame([0, 1, 0, 0, 0], exit_=out(5)).set_index(t)
        df = pd.concat({"A": a, "B": b}, names=["inst", "t"]).swaplevel().sort_index()
        got = told(s, df)
        self.assertEqual(len(got), 1)
        self.assertIn("1 of its 2 closed trades never had one (the first opened at 2024-01-01 02:00:00+00:00)", got[0])

    def test_the_stop_that_reads_open_r(self):
        got = told(make(lambda c, s, lv, x, t: Orders(entry=s, exit=x > 0.0, stop=where(t.open_r > 1.0, c * 0.95, c * 0.9))),
                   frame([1, 0, 0, 0], exit_=out(4)))
        self.assertIn("1 of its 1 closed trades", got[0])
        self.assertEqual(told(make(lambda c, s, lv, x, t: Orders(
            entry=s, exit=x > 0.0, stop=where(both(t.in_position, t.open_r > 1.0), c * 0.95, c * 0.9))), frame([1, 0, 0, 0], exit_=out(4))), [])


    def test_against_a_bar_by_bar_count(self):
        """``without_stop`` on random columns, with and without a close that held a trade without a stop."""
        from weir.order_checks import without_stop
        rng, bare = np.random.default_rng(7), set()
        for k in range(400):
            n = int(rng.integers(0, 40))
            col = {"position": np.zeros(n), "entry_price": np.full(n, nan), "entries": np.zeros(n), "equity": np.full(n, 1.0),
                   "stop": np.full(n, nan), "next_exit": rng.integers(0, 2, n).astype(float)}
            trades, now = [], None  # each: its first bar, whether a close counted, whether one had a stop, still held
            scaled, capped, gaps = bool(k % 2), bool(k % 3 == 0), [0.0, 0.3][k % 4 // 2]
            for t in range(n):
                if now is None and rng.random() < 0.3 or now is not None and scaled and rng.random() < 0.2:
                    col["entry_price"][t] = 1.0
                    if now is None:
                        now = [t, False, False]
                        trades.append(now)
                    col["entries"][t] = 1.0 if now[0] == t else 2.0
                if now is not None:
                    if rng.random() < 0.05:
                        col["equity"][t] = nan
                    if rng.random() >= gaps:
                        col["stop"][t], now[2] = 0.5, True
                    else:
                        bare.add(k)
                    col["position"][t] = 1.0
                    if col["equity"][t] == 1.0 and not (capped and col["next_exit"][t] == 1.0):
                        now[1] = True
                    if rng.random() < 0.3 and t + 1 < n:
                        now = None
            closed = trades[:-1] if now is not None else trades
            at, none = without_stop(col.__getitem__, scaled, capped)
            self.assertEqual(at.tolist(), [x[0] for x in closed])
            self.assertEqual(none.tolist(), [x[1] and not x[2] for x in closed])
        self.assertTrue(100 < len(bare) < 300)

class DeadEntry(unittest.TestCase):
    DEAD = {
        "a comparison": (lambda c, s, t: Orders(entry=~(t.bars >= 3.0)), "`entry=`"),
        "a where on NaN": (lambda c, s, t: Orders(entry=where(t.in_position & (t.open_profit < 0.0), 0.0, 1.0)), "`entry=`"),
        "only in a position": (lambda c, s, t: Orders(entry=where(t.in_position, s, 0.0)), "`entry=`"),
        "and": (lambda c, s, t: Orders(entry=(s > 0.0) & (t.open_pnl > 0.0)), "`entry=`"),
        "and with a false": (lambda c, s, t: Orders(entry=(s > 0.0) & t.in_position), "`entry=`"),
        "times 0": (lambda c, s, t: Orders(entry=s * t.side), "`entry=`"),
        "a window": (lambda c, s, t: Orders(entry=rolling_mean(t.open_pnl, 3) < 0.0), "`entry=`"),
        "a lag": (lambda c, s, t: Orders(entry=where(lag(t.bars, 2) > 1.0, 1.0, 0.0)), "`entry=`"),
        "a size": (lambda c, s, t: Orders(entry=1.0, size=units(where(t.open_pnl > 0.0, 2.0, 1.0))), "`size=`"),
        "a level": (lambda c, s, t: Orders(entry=1.0, entry_type=limit(where(t.best > c, c, c * 0.99))), "price is NaN"),
    }
    ALIVE = {
        "either": lambda c, s, t: Orders(entry=either(~t.in_position, t.bars < 3.0)),
        "both": lambda c, s, t: Orders(entry=where(both(t.in_position, t.open_profit < 0.0), 0.0, 1.0)),
        "not in a position": lambda c, s, t: Orders(entry=~t.in_position),
        "after no exit": lambda c, s, t: Orders(entry=where(t.exited, 0.0, s)),
        "a lagged flag": lambda c, s, t: Orders(entry=lag(t.position, 1) == 0.0),
        "nothing pending": lambda c, s, t: Orders(entry=where(t.pending == 0.0, s, 0.0)),
        "no trade read by the entry": lambda c, s, t: Orders(entry=s, exit=t.bars > 2.0),
    }

    def test_each(self):
        df = frame([1.0] * 12)
        for name, (orders, why) in self.DEAD.items():
            kw = {"size": None} if name == "a size" else {}
            with self.subTest(name):
                got = told(make(lambda c, s, lv, x, t: orders(c, s, t), **kw), df)
                self.assertEqual(len(got), 1)
                self.assertRegex(got[0], f"W0957: `checked` can never open a trade: .*{why}")
        for name, orders in self.ALIVE.items():
            with self.subTest(name):
                s = make(lambda c, sg, lv, x, t: orders(c, sg, t))
                self.assertEqual(told(s, df), [])
                self.assertGreater(s.backtest(df).bars["entry_price"].count(), 0)  # it does buy

    def test_risk_without_a_stop_to_size_from(self):
        got = told(make(lambda c, s, lv, x, t: Orders(entry=s, stop=where(t.open_r > 1.0, c * 0.95, c * 0.9)), size=risk(10)),
                   frame([1, 0, 0, 0]))
        self.assertEqual(len(got), 1)
        self.assertIn("`size=risk(...)` works out the size from the stop, which is NaN while there is no position", got[0])

    def test_no_trades_for_another_reason(self):
        """Quiet data, too short a history, a signal that never comes: not this warning."""
        s = make(lambda c, sg, lv, x, t: Orders(entry=where(t.exited, 0.0, sg)))
        self.assertEqual(told(s, frame([0.0] * 6)), [])
        s = make(lambda c, sg, lv, x, t: Orders(entry=where(t.exited, 0.0, rolling_mean(sg, 50))))
        self.assertEqual(told(s, frame([1.0] * 6)), [])
        s = make(lambda c, sg, lv, x, t: Orders(entry=0.0, exit=t.bars > 1.0))  # asked for, without reading the trade
        self.assertEqual(told(s, frame([1.0] * 6)), [])

    def test_what_is_called_dead_never_buys(self):
        """Random conditions of a few terms, some with the trade: one called dead buys on no data, both engines. And
        most of those that never buy although their other terms do hold are found."""
        found = alive = 0
        for seed in range(300):
            rng = np.random.default_rng(seed)

            def term(s, c, t):
                k = int(rng.integers(12))
                return [lambda: s > 0.0, lambda: c > 100.0, lambda: t.bars < 3.0, lambda: t.in_position,
                        lambda: ~t.in_position, lambda: t.open_pnl > 0.0, lambda: lag(t.side, 1) == 0.0,
                        lambda: t.exited, lambda: t.entries < 1.0, lambda: rolling_mean(t.best, 2) > c,
                        lambda: t.entry_price < c, lambda: t.pending == 0.0][k]()

            def build(s, c, t):
                e = term(s, c, t)
                for _ in range(int(rng.integers(1, 4))):
                    f, k = term(s, c, t), int(rng.integers(6))
                    e = [lambda: e & f, lambda: e | f, lambda: both(e, f), lambda: either(e, f),
                         lambda: where(e, f, s > 0.0), lambda: ~e & f][k]()
                return e
            s = make(lambda c, sg, lv, x, t: Orders(entry=build(sg, c, t), exit=t.bars >= 2.0))
            if not s.ir.trade_state:
                continue
            k = next(i for i, n in enumerate(s.ir.nodes) if n.op == "broker")
            why = order_checks.dead_entry(s.ir.nodes, k, engine_py.Broker(s.ir.nodes[k].params, engine_py._Overflow()))
            n = 60
            px = 100.0 + np.cumsum(rng.integers(-2, 3, n)) / 4.0
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                bought = [s.backtest(frame(rng.choice([1.0, 0.0], n), px=px), engine=e).bars["entry_price"].count()
                          for e in ENGINES]
            if why is not None:
                self.assertEqual(max(bought), 0, seed)
                found += 1
            alive += why is None and max(bought) > 0
        self.assertGreater(found, 60)
        self.assertGreater(alive, 60)

    def test_operators_that_keep_nan(self):
        """What ``KEEP_NAN`` says of the kernels, from the kernels."""
        params = {"lag": (3.0,), "rwsum": (1.0, 2.0), "ema": (5.0,)}
        from weir.compiler import ARITY
        for op in order_checks.KEEP_NAN:
            f = engine_py._node_fn(op, params.get(op, (4.0,)))
            for i in range(30):
                self.assertTrue(math.isnan(f(nan) if ARITY[op] == 1 else f(nan, i * 1e6)), op)


if __name__ == "__main__":
    unittest.main()
