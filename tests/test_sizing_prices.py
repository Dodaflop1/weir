"""LUC-111: ``notional()`` and ``percent_of_equity()`` at a price at or below 0.

Both sizes divide by the entry's price before impact (times the point
value). At a price of 0 Python raised ``ZeroDivisionError`` and Rust sized an
infinite position (its cash and equity NaN for the rest of the run); at a
negative price both flipped the side (a long entered short); at a subnormal
price (5e-324) the division overflowed to an infinite position on both. Both
engines now size NaN there, as the tick grid already did at 0: no entry.

- Hand cases on both engines: an open of 0, a short whose open equals its
  slippage, an open of 5e-324, a negative open (long and short), a limit at
  0, on and off a tick grid, with and without margin, each with
  ``notional()`` and ``percent_of_equity()``. Nothing is entered, cash and
  equity stay put, and the next entry at a price above 0 sizes as usual.
- Rust == Python bit for bit, and batch == live (the stream's values, its
  intents and expected fills) on both engines.
- ``units()`` doesn't divide: it still enters at such prices, as before.
- ``risk()`` divides by the stop's distance and already refused one at or
  below 0, but a subnormal one overflowed the same way: no entry now either.
- Programs that never see such a price keep their exact outputs: a random
  corpus (``notional()``, ``percent_of_equity()`` and ``risk()``), with the
  old division patched back in, gives the same bits.

The Rust hand case and its planted bug (the old division) are in
``engine/src/broker.rs`` (``sizing_at_non_positive_prices``).
"""

import math
import os
import sys
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import test_margin as tm  # noqa: E402
from test_guarantees import same  # noqa: E402
import weir  # noqa: E402
from weir import Costs, engine_py, from_entry, notional, percent_of_equity, risk, units  # noqa: E402

RUST = weir.engine() == "rust"
ENGINES = ["python", "rust"] if RUST else ["python"]
bar, quiet = tm.bar, tm.quiet

SIZES = [("notional", notional(1_000)), ("percent_of_equity", percent_of_equity(10))]

# (what, rows, keywords): the entry is decided on bar 0 and fills (or not) on bar 1's open, or at its limit;
# bar 2 decides a long that bar 3 fills at 100, to show the run goes on
AFTER = [bar(100, sig=1), bar(100)]
AFTER_LIMIT = [bar(100, sig=1, lim_=100.0), bar(100)]  # a limit long at 100 that fills at bar 3's open
CASES = [
    ("open of 0", [bar(100, sig=1), bar(0.0, 1.0, 0.0, 0.5)] + AFTER, {}),
    ("short at its slippage", [bar(100, sig=-1), bar(0.5, 1.0, 0.5, 0.75)] + AFTER, {"costs": Costs(slippage=0.5)}),
    ("subnormal open", [bar(100, sig=1), bar(5e-324, 1.0, 5e-324, 0.5)] + AFTER, {}),
    ("negative long", [bar(100, sig=1), bar(-2.0, -1.0, -3.0, -1.0)] + AFTER, {}),
    ("negative short", [bar(100, sig=-1), bar(-2.0, -1.0, -3.0, -1.0)] + AFTER, {}),
    ("limit at 0", [bar(100, sig=1, lim_=0.0), bar(1.0, 1.0, 0.0, 0.5, lim_=0.0)] + AFTER_LIMIT, {}),
    ("open of 0 on a grid", [bar(100, sig=1), bar(0.0, 1.0, 0.0, 0.5)] + AFTER, {"tick": 0.25}),
    ("negative long on a grid", [bar(100, sig=1), bar(-2.0, -1.0, -3.0, -1.0)] + AFTER, {"tick": 0.25}),
    ("limit at 0 on a grid", [bar(100, sig=1, lim_=0.0), bar(1.0, 1.0, 0.0, 0.5, lim_=0.0)] + AFTER_LIMIT,
     {"tick": 0.25}),
]
MARGINS = [("no margin", None), ("margin", tm.M(0.5, 0.1))]


def old_size(self, side, px, stop):
    """``Broker._size`` before LUC-111: the plain division (NaN only at 0 on a tick grid)."""
    m = self.size_mode
    if m == 1.0 or m == 2.0:
        value = self.size_value if m == 1.0 else self.size_value * self.cash
        denom = self._price(px) * self.pv
        return math.nan if self.tick and denom == 0.0 else side * (value / denom)
    if m == 3.0:
        delta = (int(px) - int(stop)) if self.tick and not math.isnan(stop) else px - stop
        dist = self._price(abs(delta)) * self.pv
        return side * (self.size_value / dist) if dist > 0.0 else math.nan
    return NEW_SIZE(self, side, px, stop)


NEW_SIZE = engine_py.Broker._size


def all_cases():
    for size_name, size in SIZES:
        for margin_name, margin in MARGINS:
            for what, rows, kw in CASES:
                yield f"{size_name}, {margin_name}, {what}", rows, dict(kw, size=size, margin=margin)


def live_matrix(s, df, engine):
    live = s.live(engine=engine)
    steps = [live.update(**r) for r in tm.live_rows(s, df)]
    return steps, np.array([[st.values[c] for c in s.bar_columns] for st in steps])


class Hand(unittest.TestCase):
    def test_no_entry_at_a_price_at_or_below_zero(self):
        for name, rows, kw in all_cases():
            s, df, _ = tm.hand(rows, **kw)
            for engine in ENGINES:
                with self.subTest(case=name, engine=engine):
                    b = quiet(s.backtest, df, engine=engine).bars
                    self.assertTrue(np.isnan(b["entry_price"].iat[1]))
                    self.assertEqual(list(b["position"].iloc[:3]), [0.0, 0.0, 0.0])
                    self.assertEqual(list(b["cash"].iloc[:3]), [10_000.0] * 3)
                    self.assertEqual(list(b["equity"].iloc[:3]), [10_000.0] * 3)
                    if kw["margin"] is not None:  # no size, so no margin cut either: not counted
                        self.assertEqual(b["margin_capped"].iat[1], 0.0)
                    # the run goes on: the next long fills at 100 (plus slippage), sized as usual
                    px = 100.0 + (0.5 if "slippage" in name else 0.0)
                    self.assertEqual(b["entry_price"].iat[3], px)
                    self.assertEqual(b["position"].iat[3], 1_000.0 / px)

    def test_units_still_enter(self):
        """``units()`` doesn't divide by the price: it enters at 0 and below, with its side, as before."""
        for what, rows, kw in CASES:
            if "grid" in what and "open of 0" not in what:
                continue
            for engine in ENGINES:
                with self.subTest(case=what, engine=engine):
                    s, df, _ = tm.hand(rows, size=units(10), **kw)
                    b = quiet(s.backtest, df, engine=engine).bars
                    side = 1.0 if rows[0]["sig"] > 0 else -1.0
                    self.assertEqual(b["position"].iat[1], 10.0 * side)

    def test_risk_at_a_subnormal_price(self):
        """``risk()`` divides by the stop's distance: at an open of 1e-310 with a stop half of it away, the
        division overflowed to an infinite position (cash NaN) on both engines. Now no entry, and the next long
        at 100 with its stop at 50 sizes 100 / 50."""
        for engine in ENGINES:
            for side in (1, -1):
                with self.subTest(engine=engine, side=side):
                    rows = [bar(100, sig=side), bar(1e-310, 1.0, 1e-310, 0.5)] + AFTER
                    s, df, _ = tm.hand(rows, size=risk(100), stop=from_entry(-0.5))
                    b = quiet(s.backtest, df, engine=engine).bars
                    self.assertTrue(np.isnan(b["entry_price"].iat[1]))
                    self.assertEqual(list(b["position"].iloc[:3]), [0.0, 0.0, 0.0])
                    self.assertEqual(list(b["cash"].iloc[:3]), [10_000.0] * 3)
                    self.assertEqual(b["position"].iat[3], 2.0)

    def test_the_old_division_fails_these_cases(self):
        """The cases see the bug: with the old division Python raises, sizes infinite, or flips the side (all but
        the open of 0 and the limit at 0 on a grid, which it already refused)."""
        seen = 0
        with mock.patch.object(engine_py.Broker, "_size", old_size):
            for name, rows, kw in all_cases():
                if name.endswith("0 on a grid"):
                    continue
                try:
                    _, _, r = tm.hand(rows, **kw)
                except ZeroDivisionError:
                    seen += 1
                    continue
                b = r.bars
                if not (b["position"].iat[1] == 0.0 and b["cash"].iat[1] == 10_000.0
                        and (kw["margin"] is None or b["margin_capped"].iat[1] == 0.0)):
                    seen += 1
        self.assertEqual(seen, 2 * 2 * 7)


@unittest.skipUnless(RUST, "the Rust engine is not built")
class Guarantees(unittest.TestCase):
    def test_rust_equals_python(self):
        for name, rows, kw in all_cases():
            s, df, py = tm.hand(rows, **kw)
            rs = quiet(s.backtest, df, engine="rust")
            with self.subTest(case=name):
                self.assertEqual(list(rs.bars.columns), list(py.bars.columns))
                self.assertTrue(same(rs.bars.to_numpy(), py.bars.to_numpy()))
                self.assertTrue(rs.trades.equals(py.trades))

    def test_batch_equals_live(self):
        """The stream's values equal the backtest's on both engines, and both streams give the same intents and
        expected fills (none on the bar at or below 0)."""
        for name, rows, kw in all_cases():
            s, df, res = tm.hand(rows, **kw)
            batch = tm.matrix(res)
            steps = {}
            for engine in ENGINES:
                with self.subTest(case=name, engine=engine):
                    steps[engine], live = quiet(live_matrix, s, df, engine)
                    self.assertTrue(same(live, batch))
                    self.assertEqual(steps[engine][1].expected_fills, [])
            with self.subTest(case=name, what="intents"):
                py, rs = steps["python"], steps["rust"]
                self.assertEqual([st.intents for st in py], [st.intents for st in rs])
                self.assertEqual([st.expected_fills for st in py], [st.expected_fills for st in rs])


class Compatibility(unittest.TestCase):
    """Programs that never see a price at or below 0 keep their bits: a random corpus with the old division
    patched back in (Python) gives the same bars and trades, and Rust gives Python's."""

    @staticmethod
    def corpus():
        rng = np.random.default_rng(111)
        out = []
        for k in range(24):
            n = 120
            tick = 0.25 if k % 4 == 0 else None
            c = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.03, n)))
            o = np.concatenate([[c[0]], c[:-1]]) * (1.0 + rng.normal(0.0, 0.01, n))
            h = np.maximum(o, c) * (1.0 + 0.02 * rng.random(n))
            lo = np.minimum(o, c) * (1.0 - 0.02 * rng.random(n))
            if tick:
                o, h, lo, c = (np.round(x / tick) * tick for x in (o, h, lo, c))
                h, lo = np.maximum.reduce([o, h, c]), np.minimum.reduce([o, lo, c])
            sig = rng.choice([-1.0, 0.0, 0.0, 0.0, 1.0], n)
            lim = np.where(rng.random(n) < 0.3, c * (1.0 - 0.01 * rng.random(n)), math.nan) if k % 4 == 1 else None
            if lim is not None and tick:
                lim = np.round(lim / tick) * tick
            rows = [bar(o[t], h[t], lo[t], c[t], sig=sig[t], **({} if lim is None else {"lim_": lim[t]}))
                    for t in range(n)]
            size = [notional(1_000), percent_of_equity(10), risk(100)][k % 3]
            kw = {"size": size, "stop": from_entry(-0.05) if k % 3 == 2 else None, "margin": tm.M(0.3, 0.1) if k % 5 == 2 else None,
                  "policy": ["ignore", "reverse"][k % 2 == 0 and k % 4 != 1],
                  "costs": Costs(slippage=(tick or 0.01) * (k % 3), commission_pct=0.05 * (k % 2)), "tick": tick}
            out.append((k, rows, kw))
        return out

    def test_the_old_division_gives_the_same_bits(self):
        entries = 0
        for k, rows, kw in self.corpus():
            _, _, new = tm.hand(rows, **kw)
            with mock.patch.object(engine_py.Broker, "_size", old_size):
                _, _, old = tm.hand(rows, **kw)
            with self.subTest(seed=k):
                self.assertTrue(same(new.bars.to_numpy(), old.bars.to_numpy()))
                self.assertTrue(new.trades.equals(old.trades))
            entries += int(new.bars["entry_price"].notna().sum())
        self.assertGreater(entries, 200)  # not vacuous

    @unittest.skipUnless(RUST, "the Rust engine is not built")
    def test_rust_equals_python_on_the_corpus(self):
        for k, rows, kw in self.corpus():
            s, df, py = tm.hand(rows, **kw)
            rs = quiet(s.backtest, df, engine="rust")
            with self.subTest(seed=k):
                self.assertTrue(same(rs.bars.to_numpy(), py.bars.to_numpy()))


if __name__ == "__main__":
    unittest.main()
