"""With a commission per order, what is set aside for a rebalance's costs is what its orders are charged (design 0015,
§5.3 and §14). The model here decides and fills every row again, in 60-digit decimals, from the rules alone."""

import os
import sys
import unittest
import warnings
from decimal import ROUND_FLOOR, localcontext
from decimal import Decimal as D

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from test_portfolio_noise import ENGINES, frame  # noqa: E402
from weir import Costs, Price, Ratio, Weights, portfolio  # noqa: E402

LIMIT = D(2) ** -40
BASES = ("solve", "pre_trade")
SEEDS, FIRST = (int(os.environ.get(f"WEIR_LOT_FEES_{x}", d)) for x, d in (("N", "200"), ("FIRST", "0")))


class Model:
    """A portfolio that fills at the close. After ``row``: ``spare``, what was set aside less what the orders decided on
    were charged; ``cycle``, whether the solve found no answer."""

    def __init__(self, n, capital, fee, rate, slip, lot, basis, least=0.0, most=None, buffer=0.0):
        self.cash, self.units, self.fee, self.rate, self.slip = D(capital), [D(0)] * n, D(fee), D(rate) / 100, D(slip)
        self.lot, self.pre, self.least = None if lot is None else D(str(lot)), basis == "pre_trade", D(least)
        self.most, self.keep, self.cash_only = D(most or 1), 1 - D(buffer), most is None

    def whole(self, u):
        if self.lot is None:
            return u
        n = abs(u) / self.lot   # toward zero, but for the snap of 0002 §4.4
        near = n.to_integral_value()
        n = near if abs(n - near) < D(2) ** -36 * max(n, 1) else n.to_integral_value(rounding=ROUND_FLOOR)
        return (n * self.lot).copy_sign(u)

    def commission(self, q, px):
        return abs(q) * (px + self.slip.copy_sign(q)) * self.rate + self.fee if q else D(0)

    def row(self, px, w):
        px, w = [D(float(p)) for p in px], [D(float(x)) for x in w]
        lanes, held = range(len(px)), [u * p for u, p in zip(self.units, px)]
        gross, total = sum(map(abs, w)), self.cash + sum(held)
        w = [x * (self.most / gross if gross > self.most else 1) * self.keep for x in w]
        size = total + sum(map(abs, held))

        def order(j, x):
            """The units to trade in ``j`` where the weights apply to ``x``."""
            d = w[j] * x - held[j]
            if not w[j]:
                q = -self.units[j]
            elif self.lot is None:
                limit = LIMIT * size * (1 if held[j] and abs(w[j]) < 1 else abs(w[j]))
                q = D(0) if abs(d) <= limit else d / px[j]
            else:
                q = self.whole(w[j] * x / px[j]) - self.units[j]
            return q if abs(q * px[j]) >= self.least else D(0)
        before = [self.commission(order(j, total), px[j]) for j in lanes] if self.pre else [D(0)] * len(px)

        def charged(x):
            q = [order(j, x) for j in lanes]
            return [(b or self.commission(o, p)) if o else D(0) for o, b, p in zip(q, before, px)], q

        def left(x):
            c, q = charged(x)
            return total - sum(c) - sum(map(abs, q)) * self.slip
        same, last, x, self.cycle = D(10) ** -25 * total, None, total, False
        for _ in range(32):
            y = left(x)
            if abs(y - x) <= same:
                break
            if last is not None and abs(y - last) <= same:
                self.cycle = True
                break
            last, x = x, y
        else:
            self.cycle, y = True, last
        v = min(x, y) if self.cycle else y
        commission, q = charged(v)
        self.spare = float(total - v - sum(commission) - sum(map(abs, q)) * self.slip)
        buys = [j for j in lanes if q[j] > 0]
        need = sum(q[j] * (px[j] + self.slip) + commission[j] for j in buys)
        ready = self.cash - sum(q[j] * (px[j] - self.slip) + commission[j] for j in lanes if q[j] < 0)
        if self.cash_only and buys and need - ready > D("1e-12") * need:   # §4.1: the buys are scaled to the cash
            fees = D(0) if self.pre else self.fee * len(buys)   # an estimated commission is scaled whole
            k = max((ready - fees) / (need - fees), D(0))
            for j in buys:
                q[j] = self.whole(self.units[j] + q[j] * k) - self.units[j]
                q[j] = q[j] if q[j] > 0 and q[j] * px[j] >= self.least else D(0)
                commission[j] = commission[j] * k if self.pre else self.commission(q[j], px[j])
        fills = [(j, q[j], commission[j]) for j in lanes if q[j]]
        for j, o, cost in fills:
            self.units[j] += o
            self.cash -= o * px[j] + cost + abs(o) * self.slip
        return fills, self.cash + sum(u * p for u, p in zip(self.units, px))


def case(seed):
    g = np.random.default_rng(seed)
    T, n = 40, int(g.integers(1, 9)) if seed % 20 else 120
    c = 10.0 ** g.uniform(0, 2.5, n) * np.exp(np.cumsum(g.normal(0.0, (0.0, 0.001, 0.02)[seed % 3], (T, n)), axis=0))
    w = np.broadcast_to(g.dirichlet(np.ones(n)), (T, n)).copy()
    if g.random() < 0.5:   # the weights change now and then
        w = g.dirichlet(np.ones(n), T)[np.arange(T) // 10 * 10]
    short = g.random() < 0.4
    kw = dict(capital=float(10.0 ** g.integers(3, 6)) if n < 100 else 1e6, cost_basis=BASES[seed % len(BASES)],
              costs=Costs(commission_per_order=1.0, commission_pct=float(g.choice([0.0, 0.1, 0.5])),
                          slippage=float(g.choice([0.0, 0.0, 0.01]))),
              lot=[None, 1.0, 0.1, 0.01, 1e-4][int(g.integers(0, 5))],
              min_notional=float(g.choice([0.0, 0.0, 1.0, 20.0])), cash_buffer=float(g.choice([0.0, 0.01])))
    if short:
        w = w * np.where(g.random(n) < 0.5, -1.0, 1.0) * float(g.choice([1.0, 2.0, 4.0]))
        kw.update(long_only=False, max_gross=float(g.choice([1.0, 3.0])))
    if g.random() < 0.3:   # reversals
        w[15:30] *= -1.0 if short else 0.0
    return c, w, kw


def book(lot, **kw):
    @portfolio(**kw)
    def pf(open: Price, close: Price, w: Ratio) -> Weights:
        return Weights(w, lot=lot)
    return pf


class AgainstTheModel(unittest.TestCase):
    def test_every_order_and_cost(self):
        """What is set aside is what the orders are charged, to the last digits. Where an order's own cost undoes it,
        the solve has no answer: the smaller of its last two values is taken (§5.3), and the rest stays in cash."""
        days = no_answer = orders = 0
        for seed in range(FIRST, FIRST + SEEDS):
            c, w, kw = case(seed)
            k = kw["costs"]
            m = Model(c.shape[1], kw["capital"], k.commission_per_order, k.commission_pct, k.slippage, kw["lot"],
                      kw["cost_basis"], kw["min_notional"], kw.get("max_gross"), kw["cash_buffer"])
            want, equity = [], []
            with localcontext() as ctx:
                ctx.prec = 60
                for t in range(len(c)):
                    fills, left = m.row(c[t], w[t])
                    want += [(t, f"X{j}", float(q), float(cost)) for j, q, cost in fills]
                    equity.append(float(left))
                    days, no_answer, orders = days + 1, no_answer + m.cycle, orders + len(fills)
                    self.assertTrue(m.cycle or abs(m.spare) < 1e-15 * equity[-1], (seed, t, m.spare))
            for engine in ENGINES:
                with self.subTest(seed=seed, engine=engine):
                    res = book(fills="close", **kw).backtest(frame(c, c, w), engine=engine)
                    f = res.fills
                    day = (f["time"] - pd.Timestamp("2024-01-01")).dt.days
                    got = sorted(zip(day, f["instrument"], f["qty"], f["cost"]))
                    self.assertEqual([x[:2] for x in got], [x[:2] for x in sorted(want)])
                    np.testing.assert_allclose([x[2:] for x in got], [x[2:] for x in sorted(want)], rtol=1e-6)
                    np.testing.assert_allclose(res.equity, equity, rtol=1e-9)
        self.seen = dict(days=days, no_answer=no_answer, orders=orders)
        self.assertLess(no_answer, 0.03 * days, self.seen)
        if SEEDS >= 200:
            self.assertGreater(no_answer, 0)


class FlatPrices(unittest.TestCase):
    def test_nothing_is_traded_twice(self):
        """Prices and weights that don't change: the orders are on the first days, whatever the costs. Before, costs set
        aside for no order sold lots every day."""
        for seed in range(40):
            g = np.random.default_rng(seed)
            n, T = int(g.integers(1, 8)) if seed % 10 else 120, 60
            c = np.tile(10.0 ** g.uniform(0, 2.5, n), (T, 1))
            w = np.tile(g.dirichlet(np.ones(n)), (T, 1)) * np.where(g.random(n) < 0.3 * (seed % 2), -1.0, 1.0)
            for lot in (None, 1.0, 0.1, 0.01, 1e-4):
                for basis in BASES:
                    pf = book(lot, capital=1e4, cash_buffer=(0.0, 0.01)[seed // 2 % 2], cost_basis=basis,
                              long_only=not seed % 2, fills=("close", "tradingview")[seed // 4 % 2],
                              min_notional=(0.0, 0.0, 1.0)[seed % 3], costs=Costs(
                                  commission_per_order=1.0, commission_pct=(0.0, 0.5)[seed // 8 % 2],
                                  slippage=(0.0, 0.01)[seed // 16 % 2]))
                    res = [pf.backtest(frame(c, c, w), engine=e) for e in ENGINES]
                    for other in res[1:]:
                        pd.testing.assert_frame_equal(res[0].bars, other.bars, check_exact=True)
                    f = res[0].fills
                    day = (f["time"] - pd.Timestamp("2024-01-01")).dt.days
                    self.assertLess(day.max(), 10, (seed, lot, basis))
                    self.assertTrue((f["cost"] >= 0.7).all())   # a scaled buy's estimated commission is scaled too


class LotsThatCannotBeApplied(unittest.TestCase):
    def test_no_commission_is_set_aside(self):
        """More than 2^53 lots is no order, only a warning: nothing is set aside for one, so the other instrument, on
        flat prices, is bought once."""
        c = np.tile([1e-5, 50.0], (30, 1))
        for engine in ENGINES:
            for basis in BASES:
                pf = book(1e-8, capital=1e4, cash_buffer=0.0, fills="close", cost_basis=basis,
                          costs=Costs(commission_per_order=1.0))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    f = pf.backtest(frame(c, c, 0.5), engine=engine).fills
                self.assertEqual(f["instrument"].tolist(), ["X1"], (engine, basis))
                self.assertEqual(f["cost"].tolist(), [1.0])


class Live(unittest.TestCase):
    def test_live_and_restored(self):
        """Fills at the next open, whose moves scale some buys: live gives the backtest's equity, order for order,
        restored on either engine on the way."""
        for seed in range(40):
            c, w, kw = case(seed + 1)
            g = np.random.default_rng(seed)
            o = np.r_[c[:1], c[:-1]] * np.exp(g.normal(0.0, 0.004, c.shape))
            pf, names = book(**kw), [f"X{j}" for j in range(c.shape[1])]
            res = [pf.backtest(frame(o, c, w), engine=e) for e in ENGINES]
            for other in res[1:]:
                pd.testing.assert_frame_equal(res[0].bars, other.bars, check_exact=True)
            live, sent, equity = pf.live(universe=names, engine=ENGINES[0]), 0, []
            for t, day in enumerate(pd.date_range("2024-01-01", periods=len(c))):
                if t % 7 == 6:
                    live = weir.load_state(pf, live.state_bytes(), universe=names, instruments=live.instruments,
                                           engine=ENGINES[t % len(ENGINES)])
                step = live.update(day, {x: {"open": o[t, j], "close": c[t, j], "w": w[t, j]}
                                         for j, x in enumerate(names)})
                sent += len(step.intents)
                equity.append(step.account["equity"])
            np.testing.assert_array_equal(equity, res[0].equity)
            self.assertGreaterEqual(sent, len(res[0].fills))


if __name__ == "__main__":
    unittest.main()
