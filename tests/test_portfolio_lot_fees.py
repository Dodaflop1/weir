"""A commission per order is set aside for the orders that are sent (design 0015, §5.3 and §14), and each order pays its
own. The model here decides and fills every row again, in 60-digit decimals, from the rules alone, and counts both."""

import os
import sys
import unittest
from decimal import ROUND_FLOOR, localcontext
from decimal import Decimal as D

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from test_portfolio_noise import ENGINES, frame, make  # noqa: E402

LIMIT = D(2) ** -40
SEEDS, FIRST = (int(os.environ.get(f"WEIR_LOT_FEES_{x}", d)) for x, d in (("N", "200"), ("FIRST", "0")))


class Model:
    """A portfolio that fills at the close. After ``row``: ``sent`` orders, ``aside`` commissions set aside, ``steps``."""

    def __init__(self, n, capital, fee, rate, lot, basis, least=0.0, most=None, buffer=0.0):
        self.cash, self.units, self.fee, self.rate = D(capital), [D(0)] * n, D(fee), D(rate) / 100
        self.lot, self.pre, self.least = None if lot is None else D(str(lot)), basis == "pre_trade", D(least)
        self.most, self.keep, self.cash_only = D(most or 1), 1 - D(buffer), most is None

    def whole(self, u):
        if self.lot is None:
            return u
        n = abs(u) / self.lot   # toward zero, but for the snap of 0002 §4.4
        near = n.to_integral_value()
        n = near if abs(n - near) < D(2) ** -36 * max(n, 1) else n.to_integral_value(rounding=ROUND_FLOOR)
        return (n * self.lot).copy_sign(u)

    def row(self, px, w):
        px, w = [D(float(p)) for p in px], [D(float(x)) for x in w]
        lanes, held = range(len(px)), [u * p for u, p in zip(self.units, px)]
        gross, total = sum(map(abs, w)), self.cash + sum(held)
        w = [x * (self.most / gross if gross > self.most else 1) * self.keep for x in w]
        size = total + sum(map(abs, held))

        def order(j, x):
            """The units to trade in ``j`` where the weights apply to ``x``, before the minimum notional."""
            d = w[j] * x - held[j]
            if not w[j]:
                return -self.units[j]
            if self.lot is None:
                limit = LIMIT * size * (1 if held[j] and abs(w[j]) < 1 else abs(w[j]))
                return D(0) if abs(d) <= limit else d / px[j]
            return self.whole(w[j] * x / px[j]) - self.units[j]

        def cost(x):
            moved = sum(abs(w[j] * x - held[j]) for j in lanes if self.lot is not None or order(j, x))
            return moved * self.rate + self.fee * sum(1 for j in lanes if order(j, x))
        same = D(10) ** -25 * total
        self.steps, self.cycle = 1, False
        if self.pre:
            left = first = total - cost(total)
            n, idle = 0, [j for j in lanes if not order(j, total)]
            while (more := sum(1 for j in idle if order(j, left))) > n:
                n, left, self.steps = more, first - more * self.fee, self.steps + 1
            sized = total
        else:
            before, x = None, total
            for self.steps in range(1, 33):
                left = total - cost(x)
                if abs(left - x) <= same:
                    break
                if before is not None and abs(left - before) <= same:
                    self.cycle = True
                    break
                before, x = x, left
            else:
                self.cycle = True
                left = before
            left = min(left, x) if self.cycle else left
            sized = left
        moved = sum(abs(w[j] * sized - held[j]) for j in lanes if self.lot is not None or order(j, sized))
        self.aside = float((total - left - moved * self.rate) / self.fee)
        self.aside = round(self.aside) if self.cycle else self.aside
        orders = [order(j, left) for j in lanes]
        self.made = sum(1 for q in orders if q)
        fills = [(j, q) for j, q in enumerate(orders) if q and abs(q * px[j]) >= self.least]
        commission = {j: (abs(w[j] * total - held[j]) if self.pre else abs(q * px[j])) * self.rate + self.fee
                      for j, q in fills}
        need = sum(q * px[j] + commission[j] for j, q in fills if q > 0)
        ready = self.cash - sum(q * px[j] + commission[j] for j, q in fills if q < 0)
        fees = D(0) if self.pre else self.fee * sum(1 for _, q in fills if q > 0)   # an estimate scales whole
        if self.cash_only and need and need - ready > D("1e-12") * need:   # §4.1: the buys are scaled to the cash
            k = max((ready - fees) / (need - fees), D(0))
            fills = [(j, q if q < 0 else self.whole(self.units[j] + q * k) - self.units[j]) for j, q in fills]
            fills = [(j, q) for j, q in fills if q < 0 or q > 0 and q * px[j] >= self.least]
            commission = {j: commission[j] * (1 if q < 0 else k) if self.pre or q < 0 else
                          q * px[j] * self.rate + self.fee for j, q in fills}
        self.sent = len(fills)
        for j, q in fills:
            self.units[j] += q
            self.cash -= q * px[j] + commission[j]
        return [(j, q, commission[j]) for j, q in fills], self.cash + sum(u * p for u, p in zip(self.units, px))


def case(seed):
    g = np.random.default_rng(seed)
    T, n = 40, int(g.integers(1, 9)) if seed % 40 else 60
    c = 10.0 ** g.uniform(0, 2.5, n) * np.exp(np.cumsum(g.normal(0.0, (0.0, 0.001, 0.02)[seed % 3], (T, n)), axis=0))
    w = np.broadcast_to(g.dirichlet(np.ones(n)), (T, n)).copy()
    if g.random() < 0.5:   # the weights change now and then
        w = g.dirichlet(np.ones(n), T)[np.arange(T) // 10 * 10]
    short = g.random() < 0.4
    kw = dict(capital=float(10.0 ** g.integers(3, 6)) if n < 60 else 1e6, order_fee=1.0,
              pct=float(g.choice([0.0, 0.1])),
              lot=[None, 1.0, 0.1, 0.01, 1e-4][int(g.integers(0, 5))], cost_basis=("solve", "pre_trade")[seed % 2],
              min_notional=float(g.choice([0.0, 0.0, 20.0])), cash_buffer=float(g.choice([0.0, 0.01])))
    if short:
        w = w * np.where(g.random(n) < 0.5, -1.0, 1.0) * float(g.choice([1.0, 2.0, 4.0]))
        kw.update(long_only=False, max_gross=float(g.choice([1.0, 3.0])))
    if g.random() < 0.3:   # reversals
        w[15:30] *= -1.0 if short else 0.0
    return c, w, kw


class AgainstTheModel(unittest.TestCase):
    def test_every_order_and_fee(self):
        """A commission is never missing for an order. More is set aside than orders are made in two cases: where the
        solve has no answer (with a commission the target makes no order, without it it does), and on the pre-trade
        basis where the costs undo an order that was due before them. It is a few commissions at most, and stays in
        cash."""
        seen = dict.fromkeys(("days", "orders", "right", "less", "more: no answer", "more: undone", "most"), 0)
        for seed in range(FIRST, FIRST + SEEDS):
            c, w, kw = case(seed)
            m = Model(c.shape[1], kw["capital"], kw["order_fee"], kw["pct"], kw["lot"], kw["cost_basis"],
                      kw["min_notional"], kw.get("max_gross"), kw["cash_buffer"])
            want, equity = [], []
            with localcontext() as ctx:
                ctx.prec = 60
                for t in range(len(c)):
                    fills, left = m.row(c[t], w[t])
                    want += [(t, f"X{j}", float(q), float(cost)) for j, q, cost in fills]
                    equity.append(float(left))
                    more = m.aside - m.made
                    seen["days"] += 1
                    seen["orders"] += m.sent
                    seen["right" if abs(more) < 1e-6 else "less" if more < 0 else
                         "more: no answer" if m.cycle else "more: undone"] += 1
                    seen["most"] = max(seen["most"], more)
                    if more > 1e-6 and not m.cycle:
                        self.assertEqual(kw["cost_basis"], "pre_trade", seed)
            for engine in ENGINES:
                with self.subTest(seed=seed, engine=engine):
                    res = make(fills="close", **kw).backtest(frame(c, c, w), engine=engine)
                    f = res.fills
                    day = (f["time"] - pd.Timestamp("2024-01-01")).dt.days
                    got = sorted(zip(day, f["instrument"], f["qty"]))
                    self.assertEqual([x[:2] for x in got], [x[:2] for x in sorted(want)])
                    np.testing.assert_allclose([x[2] for x in got], [x[2] for x in sorted(want)], rtol=1e-6)
                    np.testing.assert_allclose(res.equity, equity, rtol=1e-9)
                    got, want_cost = f["cost"].to_numpy(), [x[3] for x in sorted(want)]
                    got = got[np.lexsort((f["instrument"], day))]
                    np.testing.assert_allclose(got, want_cost, rtol=1e-6)
        self.seen = seen
        self.assertEqual(seen["less"], 0, seen)
        self.assertGreater(seen["right"], 0.96 * seen["days"], seen)
        self.assertLess(seen["most"], 6, seen)
        if SEEDS >= 200:
            self.assertGreater(min(seen["more: no answer"], seen["more: undone"]), 0, seen)


class FlatPrices(unittest.TestCase):
    def test_nothing_is_traded_twice(self):
        """Prices and weights that don't change: every order is on the first day, but for a lot or two that the second
        still settles. Before, a commission set aside for no order sold lots every day."""
        for seed in range(60):
            g = np.random.default_rng(seed)
            n, T = int(g.integers(1, 8)), 60
            c = np.tile(10.0 ** g.uniform(0, 2.5, n), (T, 1))
            w = np.tile(g.dirichlet(np.ones(n)), (T, 1)) * np.where(g.random(n) < 0.3 * (seed % 2), -1.0, 1.0)
            for lot in (None, 1.0, 0.1, 0.01, 1e-4):
                for basis in ("solve", "pre_trade"):
                    book = make(lot=lot, order_fee=1.0, capital=1e4, cash_buffer=(0.0, 0.01)[seed // 2 % 2],
                                cost_basis=basis, long_only=not seed % 2, fills=("close", "tradingview")[seed // 4 % 2])
                    res = [book.backtest(frame(c, c, w), engine=e) for e in ENGINES]
                    for other in res[1:]:
                        pd.testing.assert_frame_equal(res[0].bars, other.bars, check_exact=True)
                    f = res[0].fills
                    day = (f["time"] - pd.Timestamp("2024-01-01")).dt.days
                    self.assertLessEqual(day.max(), 6, (seed, lot, basis))
                    self.assertLessEqual(len(f), n + 3, (seed, lot, basis))
                    self.assertTrue((f["cost"] >= 1.0).all())


class Live(unittest.TestCase):
    def test_live_and_restored(self):
        """Fills at the next open, whose moves scale some buys: live gives the backtest's equity, order for order,
        restored on either engine on the way."""
        for seed in range(40):
            c, w, kw = case(seed + 1)
            g = np.random.default_rng(seed)
            o = np.r_[c[:1], c[:-1]] * np.exp(g.normal(0.0, 0.004, c.shape))
            book, names = make(**kw), [f"X{j}" for j in range(c.shape[1])]
            res = [book.backtest(frame(o, c, w), engine=e) for e in ENGINES]
            for other in res[1:]:
                pd.testing.assert_frame_equal(res[0].bars, other.bars, check_exact=True)
            live, sent, equity = book.live(universe=names, engine=ENGINES[0]), 0, []
            for t, day in enumerate(pd.date_range("2024-01-01", periods=len(c))):
                if t % 7 == 6:
                    live = weir.load_state(book, live.state_bytes(), universe=names, instruments=live.instruments,
                                           engine=ENGINES[t % len(ENGINES)])
                step = live.update(day, {x: {"open": o[t, j], "close": c[t, j], "w": w[t, j]}
                                         for j, x in enumerate(names)})
                sent += len(step.intents)
                equity.append(step.account["equity"])
            np.testing.assert_array_equal(equity, res[0].equity)
            self.assertGreaterEqual(sent, len(res[0].fills))


if __name__ == "__main__":
    unittest.main()
