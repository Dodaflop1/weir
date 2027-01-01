"""LUC-173: prices at or below 0 in a portfolio.

- A rebalance at a price that isn't above 0, or so small that the size overflows. Python raised
  ``ZeroDivisionError`` at 0 (in live, after the state had changed); Rust skipped the whole rebalance, or gave a NaN
  order for a close; below 0 both turned a long into a short. The rule, on both engines, backtest and live: a target
  that isn't 0 has no size there, so the instrument gets no order and is held aside, as an absent one is with ``absent="hold"``; a target of
  0 closes it, even with nothing left to size the others with; the others rebalance as usual, sized on the account's
  equity at most. Hand cases with exact numbers; random portfolios on panels with such
  prices planted (Rust == Python, live == backtest, the account replayed from the fills, snapshots restored on the
  other engine); and portfolios whose prices stay above 0 never take the new paths.

- An account whose equity is exactly 0 while it holds units (a book whose only instrument closes at 0, or a gain and
  a loss that cancel): the drifted ``weight`` divides by it. Python raised ``ZeroDivisionError``, in a backtest and,
  after the portfolio's state had changed, in live; the Rust engine carries on. Both now carry on: the weight is what
  IEEE division gives, the account is stopped and what it holds is closed at the next open.
"""

import math
import os
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from lost_ids import restarted  # noqa: E402
from test_guarantees import same  # noqa: E402
from test_portfolio import invariants, quiet, random_portfolio  # noqa: E402
from test_portfolio_live import feed, first_universe, sections, step_mismatch  # noqa: E402
from test_portfolio_lots import lot_portfolio  # noqa: E402
from weir import Costs, Price, Ratio, Weights, engine_py, portfolio  # noqa: E402

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
DAYS = pd.date_range("2024-01-01", periods=5, freq="D")


def book(**kw):
    @portfolio(name="book", capital=100_000.0, cash_buffer=0.0, **kw)
    def pf(open: Price, close: Price, w: Ratio) -> Weights:
        return Weights(w)
    return pf


def panel(**lanes):
    """``name=(closes, weights)`` or ``name=(closes, weights, opens)``, one value a day; opens are 10 by default."""
    out = {}
    for name, (c, w, *o) in lanes.items():
        n = len(c)
        out[name] = pd.DataFrame({"open": o[0] if o else [10.0] * n, "close": c, "w": w}, index=DAYS[:n], dtype=float)
    return pd.concat(out, names=["instrument", "time"]).swaplevel().sort_index()


def live(pf, df, engine, restore=None):
    """The portfolio fed one cross-section at a time: each step's values and account, as one list."""
    lv = pf.live(universe=list(df.index.unique(1)), engine=engine)
    out = []
    for i, (t, g) in enumerate(df.groupby(level=0, sort=True)):
        if restore is not None and i:
            lv = weir.load_state(pf, lv.state_bytes(), universe=lv.universe, instruments=lv.instruments,
                                engine=restore[i % len(restore)])
        step = quiet(lv.update, t, {name: dict(row) for (_, name), row in g.iterrows()})
        out.append({name: {**v, **step.account} for name, v in step.values.items()})
    return out


NAN = float("nan")
TINY = 5e-324
SEEDS = range(40)


class HandCases(unittest.TestCase):
    """A and B at 10, half the account each: 5,000 units of each from day 2, when B closes at the odd price."""

    def run_all(self, pf, df):
        """The backtest's bars: the same on every engine, and live's, with and without restores."""
        ref = None
        for engine in ENGINES:
            bars = quiet(pf.backtest, df, engine=engine).bars
            ref = bars if ref is None else ref
            for c in bars.columns:
                self.assertTrue(same(bars[c].to_numpy(), ref[c].to_numpy()), (engine, c))
            for restore in (None, ENGINES):
                for t, step in zip(DAYS, live(pf, df, engine, restore)):
                    for inst, values in step.items():
                        for c, v in values.items():
                            self.assertTrue(same(np.array([v]), ref.loc[(t, inst), [c]].to_numpy()), (t, inst, c))
        return ref.xs("A", level=1), ref.xs("B", level=1)

    def test_no_size_no_order_and_the_others_rebalance(self):
        # A closes at 20 on day 2. B is held aside at its value; A goes to half of what is left, its own
        # 100,000, or of the equity where that is less (75,000 at -5)
        for price in (0.0, -0.0, -5.0, TINY):
            left = 1_875.0 if price == -5.0 else 2_500.0
            with self.subTest(price=price):
                a, b = self.run_all(book(), panel(A=([10, 20, 20], [.5] * 3, [10, 10, 20]),
                                                  B=([10, price, 10], [.5] * 3)))
                self.assertEqual(a["order"].iloc[1], left - 5_000.0)
                self.assertEqual(a["units"].tolist(), [0.0, 5_000.0, left])
                self.assertEqual(b["order"].iloc[1], 0.0)
                self.assertTrue(math.isnan(b["target"].iloc[1]))
                self.assertEqual(b["units"].tolist(), [0.0, 5_000.0, 5_000.0])
                self.assertEqual(b["missed"].tolist(), [0.0] * 3)
                # 100,000 in A, then 100,000 in A and cash and 50,000 in B: back to half each
                self.assertEqual(a["equity"].tolist(), [100_000.0, 100_000.0 + 5_000.0 * price, 150_000.0])
                self.assertEqual((a["order"].iloc[2], b["order"].iloc[2]), (3_750.0 - left, 2_500.0))

    def test_a_target_of_zero_closes(self):
        for price in (0.0, -5.0, TINY):
            for lot in (None, 1.0):
                for w in (0.0, NAN):
                    with self.subTest(price=price, lot=lot, w=w):
                        @portfolio(name="lots", capital=100_000.0, cash_buffer=0.0)
                        def pf(open: Price, close: Price, w: Ratio) -> Weights:
                            return Weights(w, lot=lot)
                        a, b = self.run_all(pf, panel(A=([10, 10, 10], [.5] * 3), B=([10, price, 10], [.5, w, w])))
                        self.assertEqual(b["order"].iloc[1], -5_000.0)
                        self.assertEqual(b["target"].iloc[1], 0.0)
                        self.assertEqual(b["units"].tolist(), [0.0, 5_000.0, 0.0])
                        self.assertEqual(b["fill_price"].iloc[2], 10.0)
                        self.assertEqual(b["fill_qty"].iloc[2], -5_000.0)

    def test_the_cost_of_closing_is_per_unit(self):
        """The solve sets aside what the close will cost, counted on its units: 5,000 at 1 each, at 0 and below."""
        costs = Costs(commission_per_unit=1.0)
        for price, equity in ((0.0, 45_000.0), (-5.0, 20_000.0)):
            for basis in ("solve", "pre_trade"):
                with self.subTest(price=price, basis=basis):
                    pf = book(costs=costs, cost_basis=basis)
                    df = panel(A=([10, 10, 10], [0, 0, 0]), B=([10, price, price], [.5, 0, 0], [10, 10, price]))
                    a, b = self.run_all(pf, df)
                    units = b["units"].iloc[1]
                    self.assertEqual(b["order"].iloc[1], -units)
                    self.assertEqual(b["fill_cost"].iloc[2], units)
                    self.assertEqual(b["units"].iloc[2], 0.0)
        # the others are sized on the equity left after that cost: A's target is all of it
        pf = book(costs=Costs(commission_per_order=1_000.0))
        a, b = self.run_all(pf, panel(A=([10, 10, 10], [0, 1, 1]), B=([10, 0, 0], [.5, 0, 0], [10, 10, 0])))
        # day 2: 99,000 less B's 49,500 and its order's 1,000 is what A and B's close share
        left = a["equity"].iloc[1] - 2_000.0
        self.assertEqual(a["order"].iloc[1], left / 10.0)

    def test_a_short_at_a_negative_price(self):
        a, b = self.run_all(book(long_only=False), panel(A=([10, 10, 10], [.5] * 3),
                                                         B=([10, -5, 10], [-.5, -.5, -.5])))
        self.assertEqual(b["units"].tolist(), [0.0, -5_000.0, -5_000.0])
        self.assertEqual(b["order"].iloc[1], 0.0)
        a, b = self.run_all(book(long_only=False), panel(A=([10, 10, 10], [.5] * 3), B=([10, -5, 10], [-.5, 0, 0])))
        self.assertEqual(b["units"].tolist(), [0.0, -5_000.0, 0.0])

    def test_a_price_too_small_for_what_the_targets_are_sized_on(self):
        """The check covers the equity plus every holding's size, the most a target can be sized on: C's size at 1e-304
        fits a float on the equity of 43,000, but not on that. C gets no order and B still trades."""
        df = panel(A=([10, -9], [.3] * 2), B=([10, 10], [.3] * 2), C=([10, 1e-304], [0, .3]))
        a, b = self.run_all(book(), df)
        c = quiet(book().backtest, df).bars.xs("C", level=1)
        self.assertEqual(b["equity"].iloc[1], 43_000.0)
        self.assertTrue(math.isfinite(0.3 * 43_000.0 / 1e-304))
        self.assertFalse(math.isfinite(0.3 * 70_000.0 / 1e-304))
        self.assertEqual((a["order"].iloc[1], b["order"].iloc[1], c["order"].iloc[1]), (0.0, 1_290.0 - 3_000.0, 0.0))
        self.assertTrue(math.isnan(c["target"].iloc[1]))

    def test_nothing_left_to_size_with_still_closes(self):
        """A short at -30 is worth 150,000 of an equity of 147,000: held aside, it leaves nothing for the others, but
        B's target is 0, so B is closed. C's isn't, so it keeps its units."""
        for fee in (None, Costs(commission_per_unit=0.01)):
            for basis in ("solve", "pre_trade"):
                with self.subTest(fee=fee, basis=basis):
                    pf = book(long_only=False, max_gross=4.0, costs=fee, cost_basis=basis)
                    a, b = self.run_all(pf, panel(A=([10, -30, 10], [-.5] * 3), B=([10, 4.9, 10], [3, 0, 0]),
                                                  C=([10, 10, 10], [.1, .1, 0])))
                    held = b["units"].iloc[1]
                    self.assertGreater(held, 29_000.0)
                    self.assertEqual((a["order"].iloc[1], b["order"].iloc[1]), (0.0, -held))
                    self.assertEqual(b["units"].iloc[2], 0.0)
                    self.assertEqual(b["turnover"].iloc[1], held * 4.9 / b["equity"].iloc[1])
        c = quiet(pf.backtest, panel(A=([10, -30], [-.5] * 2), B=([10, 4.9], [3, 0]), C=([10, 10], [.1] * 2))).bars
        self.assertEqual(c.xs("C", level=1)["order"].iloc[1], 0.0)

    def test_the_others_are_never_sized_on_more_than_the_equity(self):
        """A long at -9.9 is worth -49,500: the account is worth 500, so B, at 50,000, goes down to that."""
        a, b = self.run_all(book(), panel(A=([10, -9.9, 10], [.5] * 3), B=([10, 10, 10], [.5, 1, 1])))
        self.assertEqual(b["equity"].iloc[1], 500.0)
        self.assertEqual((a["order"].iloc[1], b["order"].iloc[1]), (0.0, -4_950.0))
        self.assertEqual(b["units"].tolist(), [0.0, 5_000.0, 50.0])

    def test_a_holding_below_zero_doesnt_cancel_one_above(self):
        """Equity 80,000: 50,000 of cash, A worth -50,000 and C, without a bar, 80,000. C alone takes up the whole
        equity, so B, whose target is all of it, buys nothing. D's target is 0, so it is closed all the same."""
        @portfolio(name="abc", capital=100_000.0, cash_buffer=0.0)
        def pf(open: Price, close: Price, w: Ratio, go: Ratio) -> Weights:
            return Weights(w, rebalance=go > 0.0)
        for d in (0.0, 0.025):
            df = panel(A=([10, 10, -20, 10], [.25] * 4), B=([10] * 4, [0, 0, 1, 1]), C=([10, 32, 32, 32], [.25] * 4),
                       D=([10] * 4, [d, d, 0, 0]))
            df["go"] = [float(t in (DAYS[0], DAYS[2])) for t in df.index.get_level_values(0)]
            df = df.drop((DAYS[2], "C"))
            ref = None
            for engine in ENGINES:
                with self.subTest(engine=engine, d=d):
                    b = quiet(pf.backtest, df, engine=engine).bars
                    ref = b if ref is None else ref
                    day = b.loc[DAYS[2]]
                    self.assertEqual(day["equity"].iloc[0], 80_000.0)
                    self.assertEqual(day["order"].to_dict(), {"A": 0.0, "B": 0.0, "D": -d * 10_000.0})
                    for c in b.columns:
                        self.assertTrue(same(b[c].to_numpy(), ref[c].to_numpy()), c)

    def test_a_last_close_below_zero_on_a_day_without_a_bar(self):
        """A has no bar on day 3 and is still valued at -9.9: B isn't sized on more than the equity then either."""
        df = panel(A=([10, -9.9, 10, 10], [.5] * 4), B=([10] * 4, [.5, .5, 1, 1])).drop((DAYS[2], "A"))
        for engine in ENGINES:
            with self.subTest(engine=engine):
                b = quiet(book().backtest, df, engine=engine).bars.xs("B", level=1)
                self.assertEqual(b["order"].tolist()[:3], [5_000.0, 25.0 - 5_000.0, 25.0])

    def test_ordinary_days_are_left_alone(self):
        """Every price above 0, in a portfolio saved before IR 27: an absent short still adds to what the others are
        sized on, and an absent long worth more than the equity still stops the rebalance (design 0015, D10), as
        before. (What a portfolio compiled since does there: LUC-176, ``test_corrections_ir27.py``.)"""
        from before_ir27 import before_ir27
        for engine in ENGINES:
            with self.subTest(engine=engine), before_ir27():
                pf = book(long_only=False, max_gross=4.0)
                b = quiet(pf.backtest, panel(A=([10] * 4, [-1] * 4), B=([10] * 4, [.5, .5, 1, 1])).drop((DAYS[2], "A")),
                          engine=engine).bars.xs("B", level=1)
                self.assertEqual(b["order"].tolist(), [5_000.0, 0.0, 15_000.0, -10_000.0])
                b = quiet(pf.backtest, panel(A=([10] * 4, [3] * 4), B=([10] * 4, [.5, .5, 0, 0])).drop((DAYS[2], "A")),
                          engine=engine).bars.xs("B", level=1)
                self.assertEqual(b["order"].tolist(), [5_000.0, 0.0, 0.0, -5_000.0])

    def test_min_notional_keeps_a_worthless_position(self):
        """With any `min_notional`, a position at a close of 0 is worth less than it, so a target of 0 leaves it."""
        a, b = self.run_all(book(min_notional=1.0), panel(A=([10] * 3, [.5] * 3), B=([10, 0, 10], [.5, 0, 0])))
        self.assertEqual(b["order"].tolist(), [5_000.0, 0.0, -5_000.0])

    def test_the_weights_of_the_others_are_not_scaled_for_it(self):
        """Weights of 1 and 1 are above max_gross only while both can be sized."""
        a, b = self.run_all(book(), panel(A=([10, 10, 10], [1] * 3), B=([10, 0, 10], [1] * 3)))
        self.assertEqual(a["scaled"].tolist(), [1.0, 1.0, 2.0])
        self.assertEqual(a["target"].tolist(), [0.5, 1.0, 0.5])

    def test_fills_at_the_close_and_absent_at_the_last_close(self):
        """The backtest-only settings: the rule is the same, and an absent lane is closed at a last close of 0."""
        for engine in ENGINES:
            with self.subTest(engine=engine):
                df = panel(A=([10, 20, 20], [.5] * 3), B=([10, 0, 10], [.5, .5, .5]))
                b = quiet(book(fills="close").backtest, df, engine=engine).bars
                self.assertEqual(b.xs("A", level=1)["units"].tolist(), [5_000.0, 2_500.0, 3_750.0])
                self.assertEqual(b.xs("B", level=1)["units"].tolist(), [5_000.0, 5_000.0, 7_500.0])
                df = panel(A=([10, 10, 10, 10], [.5] * 4), B=([10, 0, 10, 10], [.5] * 4))
                df = df.drop((DAYS[2], "B"))
                b = quiet(book(fills="close", absent="last_close").backtest, df, engine=engine).bars
                # day 3, B absent: closed at its last close, 0; day 4: 50,000 left, half in each
                self.assertEqual(b.xs("A", level=1)["units"].tolist(), [5_000.0, 2_500.0, 2_500.0, 2_500.0])
                self.assertEqual(b.xs("B", level=1)["units"].tolist(), [5_000.0, 5_000.0, 2_500.0])


# =====================================================================================================================
def odd_panel(seed, odd=(0.0, -0.0, -0.25, -7.5, TINY), share=0.12):
    """Up to 6 instruments on hourly bars, prices on a 0.25 grid from integer walks, with missing and NaN bars,
    late listings and delistings; ``share`` of the opens and closes are one of ``odd``."""
    rng = np.random.default_rng(seed + 173)
    n, T = int(rng.integers(1, 7)), 70
    times = pd.date_range("2024-01-02", periods=T, freq="1h")
    rows, keys = [], []
    for j in range(n):
        a = 0 if j == 0 else int(rng.integers(0, 20))
        b = T if rng.random() < 0.6 else int(rng.integers(40, T))
        c = 200 + np.cumsum(rng.integers(-6, 7, T))
        for i in range(a, b):
            if i > a and rng.random() < 0.05:
                continue
            o, cl = float(c[i] + rng.integers(-3, 4)) * 0.25, float(c[i]) * 0.25
            if rng.random() < share:
                cl = float(odd[int(rng.integers(len(odd)))])
            if rng.random() < share:
                o = float(odd[int(rng.integers(len(odd)))])
            if rng.random() < 0.02:
                o = NAN
            keys.append((times[i], f"X{j}"))
            rows.append([o, cl, float(rng.integers(-8, 9)) * 0.25, float(rng.random() < 0.4),
                         float([0.5, 1.0, 0.0][int(rng.integers(3))])])
    df = pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(keys, names=["time", "instrument"]),
                      columns=["open", "close", "x", "flag", "lot"])
    return df.sort_index()


GRID = (0.0, -0.25, -7.5)  # a price on a tick grid can't be 5e-324


def cases(**kw):
    for seed in SEEDS:
        yield seed, random_portfolio(seed, **kw), odd_panel(seed)
        yield seed, lot_portfolio(seed, **kw), odd_panel(seed, GRID)


class RandomPortfolios(unittest.TestCase):
    def test_rust_equals_python(self):
        if len(ENGINES) == 1:
            self.skipTest("the Rust engine isn't built")
        held = closed = sized = 0
        for seed, pf, df in cases():
            with self.subTest(pf.name):
                a, b = (quiet(pf.backtest, df, engine=e).bars for e in ENGINES)
                for c in a.columns:
                    self.assertTrue(same(a[c].to_numpy(), b[c].to_numpy()), c)
                self.assertFalse(a["order"].isna().any())
                low = (df["close"].reindex(a.index) <= 0.0) & (a["rebalanced"] == 1.0) & (a["units"] != 0.0)
                self.assertTrue((a["order"][low & a["target"].isna()] == 0.0).all())
                held += int((low & a["target"].isna()).sum())
                closed += int((low & (a["order"] == -a["units"])).sum())
                # on a row with a price at or below 0: a target of 0 is closed, others are sized on the equity at most
                for t, g in a[a["rebalanced"] == 1.0].groupby(level=0):
                    px = df.loc[t].reindex(g.index.get_level_values(1))
                    if not ((px["close"] <= 0.0) & px["open"].notna()).any() or g["equity"].iloc[0] <= 0.0:
                        continue
                    zero = (g["target"] == 0.0) & (g["units"] != 0.0)
                    if pf.min_notional == 0.0:
                        self.assertTrue((g["order"][zero] == -g["units"][zero]).all(), t)
                    other = (g["target"].fillna(0.0) != 0.0) & (g["order"] != 0.0) & (pf.fills == "tradingview")
                    value = (g["units"] + g["order"]).abs() * g["mark"]
                    top = g["target"].abs() * g["equity"] * (1 + 1e-9)
                    self.assertTrue((value[other] <= top[other]).all(), t)
                    sized += int(other.sum())
        self.assertGreater(sized, 200)
        self.assertGreater(held, 50)
        self.assertGreater(closed, 20)

    def test_live_is_the_backtest(self):
        for seed, pf, df in cases(fills="tradingview", absent="hold"):
            secs = sections(df)
            for engine in ENGINES:
                with self.subTest(pf.name, engine=engine):
                    lv = pf.live(universe=first_universe(secs), engine=engine)
                    half = len(secs) // 2
                    steps = quiet(feed, lv, secs[:half])
                    back = weir.load_state(pf, lv.state_bytes(), universe=lv.universe, instruments=lv.instruments,
                                           engine=ENGINES[ENGINES.index(engine) - 1])
                    more = quiet(feed, lv, secs[half:])
                    self.assertEqual(restarted(quiet(feed, back, secs[half:]), more), repr(more))
                    self.assertEqual(back.state_bytes(), lv.state_bytes())
                    self.assertIsNone(step_mismatch(steps + more, quiet(pf.backtest, df, engine=engine)))

    def test_the_account_is_its_fills(self):
        """Cash, units and equity replayed from the fills alone. (A cash account's floor isn't checked: a long at a
        negative price costs cash to hold and to close.)"""
        for seed in SEEDS:
            pf, df = random_portfolio(seed, max_gross=1.5, absent="hold"), odd_panel(seed)
            with self.subTest(seed=seed):
                self.assertIsNone(invariants(pf, df, quiet(pf.backtest, df, engine="python")))


class PositivePrices(unittest.TestCase):
    def test_the_new_paths_are_not_taken(self):
        """With no price at or below 0, every weight can be sized and no close is counted on its units, so the
        outputs are what they were."""
        for seed in SEEDS:
            for make, odd in ((random_portfolio, (1e-6, 1.0, 1e9)), (lot_portfolio, (0.25, 1.0, 1e9))):
                pf, df = make(seed), odd_panel(seed, odd)
                with self.subTest(pf.name):
                    now = quiet(pf.backtest, df, engine="python").bars
                    with mock.patch.object(engine_py.Portfolio, "_sizable", lambda *a: True), \
                            mock.patch.object(engine_py.Portfolio, "_closing", side_effect=AssertionError):
                        was = quiet(pf.backtest, df, engine="python").bars
                    for c in now.columns:
                        self.assertTrue(same(now[c].to_numpy(), was[c].to_numpy()), c)


class EquityOfZero(unittest.TestCase):
    CASES = {
        "one instrument at 0": (book(), panel(A=([10, 10, 0, 0, 10], [1] * 5))),
        "a gain and a loss that cancel": (book(long_only=False, max_gross=2.0),
                                          panel(A=([10, 10, 5, 5, 5], [1] * 5), B=([10, 10, 15, 15, 15], [-1] * 5))),
    }

    def test_both_engines_carry_on_and_live_is_the_backtest(self):
        for name, (pf, df) in self.CASES.items():
            ref = None
            for engine in ENGINES:
                with self.subTest(name, engine=engine):
                    bars = quiet(pf.backtest, df, engine=engine).bars
                    a = bars.xs("A", level=1)
                    self.assertEqual(a["equity"].tolist()[:3], [100_000.0, 100_000.0, 0.0])
                    self.assertEqual(a["stopped"].tolist(), [0.0, 0.0, 1.0, 1.0, 1.0])
                    self.assertEqual(a["units"].tolist(), [0.0, 10_000.0, 10_000.0, 0.0, 0.0])
                    w = a["weight"].iloc[2]
                    self.assertTrue(math.isnan(w) if name == "one instrument at 0" else w == math.inf, w)
                    if ref is None:
                        ref = bars
                    for c in bars.columns:
                        self.assertTrue(same(bars[c].to_numpy(), ref[c].to_numpy()), c)
                    for t, step in zip(DAYS, live(pf, df, engine)):
                        for inst, values in step.items():
                            for c, v in values.items():
                                self.assertTrue(same(np.array([v]), bars.loc[(t, inst), [c]].to_numpy()), (t, inst, c))


if __name__ == "__main__":
    unittest.main()
