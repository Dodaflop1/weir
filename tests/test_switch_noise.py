"""Where the pick changes between two settings that hold the same per unit of equity, nothing is traded and no
commission per order is charged (design 0017, §4.5), though the two accounts' floats differ in their last digits. Every
real difference is charged. The model here runs both accounts in exact fractions, so it knows which is which."""

import os
import sys
import unittest
import warnings
from fractions import Fraction as F

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

import weir  # noqa: E402
from weir import Bool, Costs, Orders, Price, Ratio, Weights, percent_of_equity, where  # noqa: E402
from weir.sweep import _Holdings  # noqa: E402

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
FEE = 5.0


def quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


def portfolio(k, costs=None):
    """Weights ``w``, times ``k`` on the rows with ``early``."""
    @weir.portfolio(name="pf", capital=10_000.0, cash_buffer=0.0, max_gross=9.0, fills="close",
                    long_only=False,
                    costs=costs or Costs(commission_per_order=FEE, commission_pct=0.05, slippage=0.01))
    def pf(open: Price, close: Price, w: Ratio, r: Bool, early: Bool) -> Weights:
        return Weights(where(early, w * k, w), rebalance=r)
    return pf


def plain_fee(k):
    return portfolio(k, Costs(commission_per_order=FEE))


def all_in(k, **costs):
    """All of the equity (what the margin allows) on the side ``e``; with ``k`` below 1, not on the rows with ``early``."""
    @weir.strategy(name="s", capital=10_000.0, size=percent_of_equity(150),
                   margin=weir.Margin(initial=1.0, maintenance=0.5, liquidation_fee_pct=0.0),
                   costs=Costs(commission_per_order=FEE, **costs))
    def s(open: Price, high: Price, low: Price, close: Price, e: Ratio, x: Bool, early: Bool, hs: Price) -> Orders:
        return Orders(entry=where(early & (k < 1.0), 0.0, e), exit=x)
    return s


def with_series(k):
    """The same with a half spread that is a column: its switches are priced leg by leg."""
    @weir.strategy(name="s", capital=10_000.0, size=percent_of_equity(150),
                   margin=weir.Margin(initial=1.0, maintenance=0.5, liquidation_fee_pct=0.0))
    def s(open: Price, high: Price, low: Price, close: Price, e: Ratio, x: Bool, early: Bool, hs: Price) -> Orders:
        return Orders(entry=where(early & (k < 1.0), 0.0, e), exit=x,
                      costs=Costs(commission_per_order=FEE, half_spread=hs))
    return s


def walked(make, df, ks, engine, workers=1):
    """A window a day from the second day on, the pick going round the settings; the windows and the sweep."""
    sw = quiet(weir.sweep, make, df, grid={"k": ks}, workers=workers, engine=engine, freq="D", periods=365)
    turn = iter(list(range(len(ks))) * 10_000)
    return quiet(sw.walk_forward, train=2, test=1, select=lambda frame: next(turn))["windows"], sw


class Account:
    """A portfolio that fills at the close, in exact fractions: units and cash, and a rebalance to weights of what is
    left after its costs."""

    def __init__(self, costs, n):
        self.cash, self.units = F(10_000), [F(0)] * n
        self.fee, self.adv = F(costs.commission_per_order), F(costs.slippage)
        self.rate = F(costs.commission_pct / 100.0)

    def equity(self, px):
        return self.cash + sum(u * p for u, p in zip(self.units, px))

    def cost(self, q, px):
        """What trading ``q`` units (signed) costs: the commission at the fill's price, the slippage, the fee."""
        side = 1 if q > 0 else -1
        return abs(q) * ((px + side * self.adv) * self.rate + self.adv) + self.fee if q else F(0)

    def rebalance(self, w, px):
        total, sides = self.equity(px), None
        left = total
        for _ in range(50):
            now = [(x := wi * left - u * p) and (1 if x > 0 else -1) for wi, u, p in zip(w, self.units, px)]
            if now == sides:
                break
            sides = now   # given which side each trades on, what is left is the solution of a linear equation
            per = [((p + s * self.adv) * self.rate + self.adv) / p * s for s, p in zip(sides, px)]
            fees = sum(self.fee for s in sides if s)
            left = total - fees + sum(c * u * p for c, u, p in zip(per, self.units, px))
            left /= 1 + sum(c * wi for c, wi in zip(per, w))
        else:
            raise AssertionError("no solution")
        for i, (wi, p) in enumerate(zip(w, px)):
            q = wi * left / p - self.units[i]
            self.cash -= q * p + self.cost(q, p)
            self.units[i] += q


class AgainstExactAccounts(unittest.TestCase):
    N = int(os.environ.get("WEIR_SWITCH_N", "40"))
    FIRST = int(os.environ.get("WEIR_SWITCH_FIRST", "0"))

    def case(self, seed):
        g = np.random.default_rng(seed)
        T, n = 24, int(g.integers(1, 4))
        px = 50.0 * np.exp(np.cumsum(g.normal(0, 0.01, (T, n)), 0))
        w = g.uniform(0.05, 1.0, (T, n)) * (np.where(g.random((T, n)) < 0.5, -1.0, 1.0) if seed % 2 else 1.0)
        w *= float(g.choice([0.3, 1.0, 2.0])) / np.abs(w).sum(1, keepdims=True)
        w = np.round(w, 6)   # weights that repeat are the same float
        w[g.random((T, n)) < 0.15] = 0.0
        w = np.where(g.random((T, n)) < 0.1, np.round(w * 1e-5, 9), w)
        r = g.random(T) < 0.5
        r[0] = True
        early = np.arange(T) < int(g.integers(3, 14))
        ks = [1.0, float(g.choice([0.5, -0.5, 1.0 - 1e-6])), 0.0]
        make = plain_fee if seed % 3 == 0 else portfolio
        idx = pd.MultiIndex.from_product([pd.date_range("2024-01-01", periods=T), list("ABC")[:n]],
                                         names=["timestamp", "instrument"])
        df = pd.DataFrame({"open": px.ravel(), "close": px.ravel(), "w": w.ravel(), "r": np.repeat(r, n) * 1.0,
                           "early": np.repeat(early, n) * 1.0}, index=idx)
        return make, df, ks, (px, w, r, early)

    def exact(self, costs, k, px, w, r, early):
        a, out = Account(costs, px.shape[1]), []
        for t in range(len(px)):
            p = [F(x) for x in px[t]]
            if r[t]:
                a.rebalance([F(float(x) * k if early[t] else float(x)) for x in w[t]], p)
            out.append((a.equity(p), list(a.units), p))
        return out

    def test_random_switches(self):
        seen = {"same": 0, "noise": 0, "traded": 0, "orders": 0}
        for seed in range(self.FIRST, self.FIRST + self.N):
            make, df, ks, data = self.case(seed)
            costs = make(1.0).costs
            runs = [self.exact(costs, k, *data) for k in ks]
            for e in ENGINES:
                with self.subTest(seed=seed, engine=e):
                    win, sw = walked(make, df, ks, e)
                    for j, k in enumerate(ks):
                        want = [float(x[0]) for x in runs[j]]
                        np.testing.assert_allclose(sw.result(j).equity.to_numpy(), want, rtol=1e-12)
                    self.check(win, df.index.levels[0], runs, costs, seen)
        self.assertGreater(min(seen.values()), 2 * self.N, seen)

    def check(self, win, days, runs, costs, seen):
        for i in range(1, len(win)):
            row = days.get_loc(win["test_start"].iloc[i]) - 1   # the boundary close
            old, new = runs[(i - 1) % len(runs)][row], runs[i % len(runs)][row]
            scale, a = old[0] / new[0], Account(costs, 0)
            q = [un * scale - uo for uo, un in zip(old[1], new[1])]
            # held on both sides, and worth less than a millionth of a millionth of the account: not traded either
            q = [F(0) if uo and un and abs(x) * p <= old[0] / 2 ** 40 else x
                 for x, uo, un, p in zip(q, old[1], new[1], old[2])]
            cost = sum(a.cost(x, p) for x, p in zip(q, old[2])) / old[0]
            orders = sum(1 for x in q if x)
            got = win.iloc[i]
            self.assertEqual(int(got["switch_orders"]), orders, i)
            self.assertAlmostEqual(got["switch_cost"], float(cost), delta=1e-12 + 1e-9 * float(cost))
            seen["same"] += not orders and any(new[1])
            seen["traded"] += bool(orders)
            seen["orders"] += orders
            f = [float(un) / float(new[0]) * float(old[0]) != float(uo) for uo, un in zip(old[1], new[1])]
            seen["noise"] += not orders and any(f)


def one(T=30, **cols):
    t = np.arange(T)
    px = 50.0 * np.exp(np.cumsum(np.random.default_rng(3).normal(0, 0.01, T)))
    df = pd.DataFrame({"open": px, "high": px * 1.001, "low": px * 0.999, "close": px, "w": 1.0, "r": 1.0,
                       "early": (t < 8) * 1.0, "hs": 0.02}, index=pd.date_range("2024-01-01", periods=T))
    return df.assign(**cols)


class OneInstrument(unittest.TestCase):
    def check(self, make, df, from_row, ks=(1.0, 0.5)):
        """After ``from_row`` both settings hold the same: no switch costs a thing; before it, they do."""
        for e in ENGINES:
            win, sw = walked(make, df, list(ks), e)
            late = win[win["test_start"] > df.index[from_row]]
            self.assertEqual(late[["switch_cost", "switch_orders", "switch_traded"]].abs().to_numpy().sum(), 0.0, e)
            self.assertGreater((win["switch_cost"] > 0.0).sum(), 2)
            self.assertNotEqual(sw.result(0).equity.iloc[-1], sw.result(1).equity.iloc[-1])   # the paths did differ
            a, b = (_Holdings(sw, j) for j in (0, 1))
            held = [(a.at(t), b.at(t)) for t in late["test_start"]]
            self.assertTrue(any(ua[0] != ub[0] * (ea / eb) for (ea, ua, _), (eb, ub, _) in held), "no noise here")

    def test_a_portfolio(self):
        for w in (1.0, 0.7, -0.7):
            self.check(plain_fee, one(w=w), 8)

    def strategy_data(self, side):
        t = np.arange(40)
        return one(40, e=np.where(np.isin(t, [1, 12, 25]), side, 0.0), x=np.isin(t, [5, 20]) * 1.0)

    def test_an_all_in_strategy(self):
        for side in (1.0, -1.0):
            self.check(all_in, self.strategy_data(side), 13)

    def test_with_a_cost_series(self):
        for side in (1.0, -1.0):
            self.check(with_series, self.strategy_data(side), 13)

    def test_with_workers(self):
        df = one()
        a, b = (walked(plain_fee, df, [1.0, 0.5], None, workers=n)[0] for n in (1, 2))
        pd.testing.assert_frame_equal(a, b, check_exact=True)


class PricesBelowZero(unittest.TestCase):
    """A holding whose price fell below 0 after it was bought still carries the rounding of the account."""

    def switches(self, last, k):
        """Two settings that differ only on the first rows, then are cut to the same ``[0.9, 1e-6]``; the second
        instrument's price goes to ``last`` after they were bought."""
        T, seen = 14, []
        for seed in range(6):
            g = np.random.default_rng(seed)
            px = 50.0 * np.exp(np.cumsum(g.normal(0, 0.02, (T, 2)), 0))
            px[9:, 1] = last * np.linspace(1.0, 1.4, T - 9)
            idx = pd.MultiIndex.from_product([pd.date_range("2024-01-01", periods=T), ["A", "B"]],
                                             names=["timestamp", "instrument"])
            day = np.repeat(np.arange(T), 2)
            w = np.where(day < 4, 0.45, np.tile([0.9, 1e-6], T))
            df = pd.DataFrame({"open": px.ravel(), "close": px.ravel(), "w": w, "r": (day < 5) * 1.0,
                               "early": (day < 4) * 1.0}, index=idx)
            for e in ENGINES:
                win = walked(plain_fee, df, [1.0, k], e)[0].iloc[1:]
                seen.append(win[win["test_start"] > idx.levels[0][9]])
        return pd.concat(seen)

    def test_rounding_is_not_charged(self):
        for last in (3.0, -3.0, -0.01, -40.0):
            win = self.switches(last, 0.5)
            self.assertGreater(len(win), 20)
            self.assertEqual(win["switch_orders"].tolist(), [0] * len(win), last)
            self.assertEqual(win["switch_cost"].tolist(), [0.0] * len(win), last)

    def test_a_real_difference_is(self):
        """Ten dollars or eleven of an instrument that then falls below 0."""
        for last in (3.0, -3.0, -40.0):
            df = one(14, w=1.0, early=1.0, r=np.r_[1.0, np.zeros(13)])
            df["open"] = df["close"] = np.r_[np.full(8, 50.0), np.full(6, last)]
            for e in ENGINES:
                win = walked(lambda k: plain_fee([1e-3, 1.1e-3][int(k)]), df, [0, 1], e)[0].iloc[1:]
                self.assertEqual(win["switch_orders"].tolist(), [1] * len(win), last)


class RealDifferences(unittest.TestCase):
    def orders(self, w0, w1, **kw):
        """The orders and costs of the switches between two settings that always hold ``w0`` and ``w1``."""
        df = one(12, w=1.0, early=1.0)

        def make(k):
            return plain_fee([w0, w1][int(k)])
        for e in ENGINES:
            win = walked(make, df, [0, 1], e)[0].iloc[1:]
            yield win["switch_orders"].tolist(), win["switch_cost"].to_numpy()

    def test_a_small_difference_is_charged(self):
        for w0, w1 in ((1.0, 1.0 - 1e-9), (0.5, 0.5 + 1e-10), (-0.5, -0.5 + 1e-10), (1e-6, 1.1e-6), (1e-9, -1e-9)):
            for orders, cost in self.orders(w0, w1):
                self.assertEqual(orders, [1] * len(orders), (w0, w1))
                self.assertTrue((cost > 0.9 * FEE / 10_000).all())

    def test_opening_and_closing_always_count(self):
        for w in (1.0, 1e-9, 1e-14, -1e-14):
            for orders, cost in self.orders(w, 0.0):
                self.assertEqual(orders, [1] * len(orders), w)
                self.assertTrue((cost > 0.9 * FEE / 10_000).all())


if __name__ == "__main__":
    unittest.main()
