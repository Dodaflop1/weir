"""Float noise is no order in a portfolio (design 0015, §14), and what surrounds it: every fill of random portfolios
against a ledger kept here in 60-digit decimals, where the rounding of doubles doesn't exist."""

import os
import sys
import unittest
import warnings
from decimal import Decimal, localcontext

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

import weir  # noqa: E402
from weir import Costs, Price, Ratio, Volume, Weights, compiler, portfolio  # noqa: E402
from weir.engine_py import PORTFOLIO_OUTPUTS  # noqa: E402

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
D = Decimal
NOTHING = D(10) ** -13  # relative: the prices and weights are doubles, so they carry a rounding of 1e-16 themselves


def frame(o, c, w, days=None, **more):
    """A panel from (rows, instruments) arrays; an instrument has no row where its open is NaN."""
    T, N = c.shape
    days = pd.date_range("2024-01-01", periods=T) if days is None else days
    index = pd.MultiIndex.from_product([days, [f"X{j}" for j in range(N)]])
    df = pd.DataFrame({"open": o.ravel(), "close": c.ravel(), "w": np.broadcast_to(w, (T, N)).ravel(),
                       **{k: np.broadcast_to(v, (T, N)).ravel() for k, v in more.items()}}, index=index)
    return df[df["open"].notna()]


def make(lot=None, order_fee=0.0, pct=0.0, **kw):
    @portfolio(costs=Costs(commission_per_order=order_fee, commission_pct=pct), **kw)
    def book(open: Price, close: Price, w: Ratio) -> Weights:
        return Weights(w, lot=lot)
    return book


def ledger(o, c, w, capital, order_fee=0.0, pct=0.0, buffer=0.0, at_close=False, last_close=False, lot=None):
    """The fills ``(row, instrument, units, price)`` and the equity of each row: long only, no leverage, no slippage."""
    T, N = c.shape
    fee, rate, keep, step = D(order_fee), D(pct) / 100, 1 - D(buffer), None if lot is None else D(str(lot))
    cash, units, mark, pending = D(capital), [D(0)] * N, [None] * N, [D(0)] * N
    fills, equity = [], []

    def whole(u):
        # a double can be a hair below a whole number of lots: the snap of 0002 §4.4
        if step is None:
            return u
        n = u / step
        return (n.to_integral_value() if abs(n - n.to_integral_value()) < D(2) ** -36 * max(abs(n), 1) else
                n.to_integral_value(rounding="ROUND_FLOOR")) * step

    def trade(t, orders, price):
        nonlocal cash

        def fill(j, q):
            nonlocal cash
            cash -= q * price[j] + abs(q) * price[j] * rate + fee
            units[j] += q
            fills.append((t, j, q, price[j]))
        for j in range(N):
            if orders[j] < 0:
                fill(j, orders[j])
        buys = [j for j in range(N) if orders[j] > 0]
        need = sum((orders[j] * price[j] * (1 + rate) + fee for j in buys), D(0))
        k = D(1)
        if buys and need - cash > D("1e-12") * need:
            spare = cash - fee * len(buys)
            size = abs(cash) + sum((u * m for u, m in zip(units, mark) if u), D(0))
            k = spare / (need - fee * len(buys)) if spare > NOTHING * size else D(0)
        for j in buys:
            q = orders[j] if k == 1 else whole(units[j] + orders[j] * k) - units[j]
            if q > 0:
                fill(j, q)

    for t in range(T):
        here = [not np.isnan(o[t, j]) for j in range(N)]
        op = [D(float(o[t, j])) if here[j] else mark[j] if last_close else None for j in range(N)]
        if not at_close:
            orders, pending = [q if op[j] is not None else D(0) for j, q in enumerate(pending)], [D(0)] * N
            trade(t, orders, op)
        for j in range(N):
            if here[j]:
                mark[j] = D(float(c[t, j]))
        total = cash + sum((u * m for u, m in zip(units, mark) if u), D(0))
        weight = [D(float(w[t, j])) * keep if here[j] else D(0) for j in range(N)]
        held = [u * m if u else D(0) for u, m in zip(units, mark)]

        def cost(x):
            out = D(0)
            for j in range(N):
                d = weight[j] * x - held[j]
                if d and (weight[j] == 0 or abs(d) > NOTHING * total * weight[j]):
                    if fee and step is not None:   # §14: with a fee per order, the cost is that of the order in lots
                        d = (whole(weight[j] * x / mark[j]) - units[j]) * mark[j]
                    out += abs(d) * rate + fee if d else 0
            return out
        x, before = total, None
        for _ in range(32):   # §5.3: at most 32 steps; where they alternate, the smaller of the last two
            x, last, before = total - cost(x), before, x
            if abs(x - before) <= D(10) ** -40 * total:
                break
            if last is not None and abs(x - last) <= D(10) ** -40 * total:
                x = min(x, before)
                break
        else:
            x = min(x, before)
        orders = [D(0)] * N
        if x > 0:
            for j in range(N):
                if weight[j] or units[j]:
                    q = whole(weight[j] * x / mark[j]) - units[j]
                    orders[j] = q if weight[j] == 0 or abs(q * mark[j]) > NOTHING * total * weight[j] else D(0)
        if at_close:
            trade(t, orders, mark)
        else:
            pending = orders
        equity.append(cash + sum((u * m for u, m in zip(units, mark) if u), D(0)))
    return fills, equity


def random_case(seed, gaps=False):
    g = np.random.default_rng(seed)
    T, N = int(g.integers(20, 50)), int(g.integers(1, 6))
    c = 10.0 ** g.uniform(-4, 5, N) * np.exp(np.cumsum(g.normal(0.0, 0.03, (T, N)), axis=0))
    o = c * np.exp(g.normal(0.0, 0.01, (T, N))) if seed % 2 else np.r_[c[:1], c[:-1]]
    w = g.random(N) / N
    kind = seed % 4
    if kind == 0:  # one instrument, fully invested: nothing to trade after the first buy
        w = np.eye(N)[0]
    elif kind == 1:  # each weight follows its holding's value: nothing to trade either, up to the solve's costs
        w = np.full(N, 1.0 / N) * c / c[0]
        w = w / w.sum(axis=1, keepdims=True)
    elif kind == 2:  # a rotation from one instrument to the next
        w = np.eye(N)[(np.arange(T) // 5) % N]
    if gaps:
        off = g.random((T, N)) < 0.15
        off[[0, -1]] = False  # everyone is there at the end: nobody is delisted
        o, c = np.where(off, np.nan, o), np.where(off, np.nan, c)
    return o, c, np.broadcast_to(w, (T, N)), dict(
        capital=float(10.0 ** g.integers(3, 9)), order_fee=float(g.choice([0.0, 1.0])), pct=float(g.choice([0.0, 0.1])))


class Against(unittest.TestCase):
    def agree(self, o, c, w, lot=None, last_close=False, at_close=False, buffer=0.0, **kw):
        """The engines' fills are the ledger's, one for one, and so is the equity."""
        rows = ~np.isnan(o).all(axis=1)  # a day without a row for anyone isn't a row of the panel
        o, c, w, days = o[rows], c[rows], w[rows], pd.date_range("2024-01-01", periods=len(c))[rows]
        with localcontext() as ctx:
            ctx.prec = 60
            fills, equity = ledger(o, c, w, lot=lot, last_close=last_close, at_close=at_close, buffer=buffer, **kw)
        book = make(lot=lot, cash_buffer=buffer, fills="close" if at_close else "tradingview",
                    absent="last_close" if last_close else "hold", **kw)
        for engine in ENGINES:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = book.backtest(frame(o, c, w, days=days), engine=engine)
            f = res.fills
            got = sorted(zip(f["time"], f["instrument"], f["qty"], f["price"]))
            want = sorted((days[t], f"X{j}", float(q), float(p)) for t, j, q, p in fills)
            self.assertEqual([x[:2] for x in got], [x[:2] for x in want], engine)
            np.testing.assert_allclose([x[2:] for x in got], [x[2:] for x in want], rtol=1e-7)
            np.testing.assert_allclose(res.equity, [float(x) for x in equity], rtol=1e-9)
        return fills


class FullyInvested(Against):
    def test_one_order_and_one_fee(self):
        """An instrument at a weight of 1 with no cash buffer is bought once; every later order was noise."""
        c = 100.0 * np.exp(np.cumsum(np.random.default_rng(0).normal(0.0, 0.01, (250, 1)), axis=0))
        o = np.r_[c[:1], c[:-1]]
        for at_close in (False, True):
            for basis in ("solve", "pre_trade"):
                book = make(order_fee=1.0, capital=10_000.0, cash_buffer=0.0, cost_basis=basis,
                            fills="close" if at_close else "tradingview")
                for engine in ENGINES:
                    res = book.backtest(frame(o, c, 1.0), engine=engine)
                    self.assertEqual((len(res.fills), res.bars["costs"].iloc[-1]), (1, 1.0), (at_close, basis, engine))

    def test_random_portfolios(self):
        """Whole panels: each fill of the engines is one of the ledger's, and each of the ledger's is made."""
        for seed in range(160):
            o, c, w, kw = random_case(seed)
            with self.subTest(seed=seed):
                fills = self.agree(o, c, w, at_close=seed % 3 == 0, buffer=0.0 if seed % 5 else 0.01, **kw)
                if seed % 4 == 0:
                    self.assertLessEqual(len(fills), 1 if seed % 5 else len(c))

    def test_with_a_lot(self):
        """Whole lots at their targets: the solve set the commission of two orders aside that were only noise, and sold a
        lot of each to pay for them."""
        prices, units = np.array([59.14, 27.93]), np.array([15.0, 6.0])
        c = np.tile(prices, (6, 1))
        w = units * prices / 1554.68
        for at_close in (False, True):
            for engine in ENGINES:
                res = make(lot=1.0, order_fee=1.0, capital=1556.68, cash_buffer=0.0,
                           fills="close" if at_close else "tradingview").backtest(frame(c, c, w), engine=engine)
                self.assertEqual(res.fills["qty"].tolist(), units.tolist(), (at_close, engine))
                self.assertEqual(res.bars["costs"].iloc[-1], 2.0)

    def test_live_sends_none(self):
        o = c = 100.0 * np.exp(np.cumsum(np.random.default_rng(1).normal(0.0, 0.01, (60, 1)), axis=0))
        book = make(order_fee=1.0, capital=10_000.0, cash_buffer=0.0)
        for engine in ENGINES:
            live, sent = book.live(universe=["X0"], engine=engine), 0
            for t, day in enumerate(pd.date_range("2024-01-01", periods=len(c))):
                step = live.update(day, {"X0": {"open": o[t, 0], "close": c[t, 0], "w": 1.0}})
                sent += len(step.intents)
            self.assertEqual(sent, 1)


class NoCashLeft(Against):
    def test_a_sale_that_waits_for_its_row(self):
        """A is to be sold for B on a day A has no row: there is no money, so B is bought two days later, not then."""
        g = np.random.default_rng(4)
        seen = 0
        for _ in range(150):
            c = 100.0 * np.exp(np.cumsum(g.normal(0.0, 0.05, (8, 2)), axis=0))
            o = np.r_[c[:1], c[:-1]]  # A is bought at the close it was sized at: all the cash is spent
            w = np.eye(2)[[0, 0, 1, 1, 1, 1, 1, 1]]
            o[3, 0] = c[3, 0] = np.nan  # the day the orders of row 2 fill
            for engine in ENGINES:
                res = make(capital=1000.0, cash_buffer=0.0).backtest(frame(o, c, w), engine=engine)
                f = res.fills
                bought = f[f["instrument"] == "X1"]
                sold = f[(f["instrument"] == "X0") & (f["qty"] < 0.0)]
                self.assertEqual(sold["time"].iloc[0], pd.Timestamp("2024-01-06"))
                self.assertEqual(bought["time"].iloc[0], sold["time"].iloc[0])
                self.assertEqual(bought["price"].iloc[0], o[5, 1])
                self.assertGreater(bought["qty"].iloc[0], 1.0)
                seen += 1
        self.assertEqual(seen, 150 * len(ENGINES))

    def test_random_portfolios_with_missing_rows(self):
        for seed in range(160):
            o, c, w, kw = random_case(1000 + seed, gaps=True)
            with self.subTest(seed=seed):
                self.agree(o, c, w, last_close=True, at_close=seed % 3 == 0, buffer=0.0 if seed % 5 else 0.01, **kw)

    def test_a_little_cash_still_buys(self):
        """One dollar left of a million is money: it buys a dollar's worth."""
        c = np.full((4, 2), 100.0)
        o = c.copy()
        o[2, 0] = c[2, 0] = np.nan
        w = np.array([[0.999999, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
        for engine in ENGINES:
            f = make(capital=1e6, cash_buffer=0.0).backtest(frame(o, c, w), engine=engine).fills
            first = f[f["instrument"] == "X1"].iloc[0]
            self.assertEqual(first["time"], pd.Timestamp("2024-01-03"))
            self.assertAlmostEqual(first["qty"], 0.01, places=9)

    def test_a_price_that_explodes(self):
        """Cash is measured against the account, not against what the buy would cost: $1,000 buys what it can."""
        c = np.array([[10.0], [1e15], [1e15]])
        for engine in ENGINES:
            f = make(capital=1000.0, cash_buffer=0.0).backtest(frame(c, c, 1.0), engine=engine).fills
            self.assertEqual(f["time"].iloc[0], pd.Timestamp("2024-01-02"))
            self.assertAlmostEqual(f["qty"].iloc[0] * 1e15, 1000.0, places=6)


class LotsWithoutARow(Against):
    def test_a_scaled_buy_is_whole_lots(self):
        """A opens 40% up, so the cash pays for less of B, which has no row that day and is bought at its last close."""
        o = np.array([[10.0, 10.0], [14.0, np.nan], [14.0, 10.0]])
        c = np.array([[10.0, 10.0], [14.0, np.nan], [14.0, 10.0]])
        for lot, qty in ((1.0, 41.0), (0.5, 41.5), (None, 41.0 + 2.0 / 3.0)):
            for engine in ENGINES:
                f = make(lot=lot, capital=1000.0, cash_buffer=0.0, absent="last_close").backtest(
                    frame(o, c, 0.5), engine=engine).fills
                got = f[(f["instrument"] == "X1") & (f["time"] == pd.Timestamp("2024-01-02"))]["qty"].iloc[0]
                self.assertAlmostEqual(got, qty, places=9)

    def test_random_portfolios(self):
        """Every position is a whole number of lots, and every fill the ledger's."""
        for seed in range(160):
            o, c, w, kw = random_case(2000 + seed, gaps=True)
            lot = float((1.0, 0.1, 0.001, 100.0)[seed % 4])
            while kw["capital"] / np.nanmin(c) > 1e9 * lot:  # within the 2^32 lots that lots are exact for (§14)
                lot *= 1000.0
            with self.subTest(seed=seed):
                fills = self.agree(o, c, w, lot=lot, last_close=True, at_close=seed % 5 == 0, **kw)
                self.assertTrue(all((q / D(str(lot))) % 1 == 0 for _, _, q, _ in fills))

    def test_a_lot_of_its_own_day(self):
        """A lot series: the absent instrument keeps the lot of the day its order was decided."""
        @portfolio(capital=1000.0, cash_buffer=0.0, absent="last_close")
        def book(open: Price, close: Price, w: Ratio, lot: Volume) -> Weights:
            return Weights(w, lot=lot)
        o = np.array([[10.0, 10.0], [14.0, np.nan], [14.0, 10.0]])
        df = frame(o, o, 0.5, lot=np.array([[1.0, 5.0], [1.0, 1.0], [1.0, 1.0]]))
        for engine in ENGINES:
            f = book.backtest(df, engine=engine).fills
            self.assertEqual(f[f["instrument"] == "X1"]["qty"].iloc[0], 40.0)

    def test_a_snapshot_keeps_it(self):
        """A stream saved between the decision and the fill, and restored in either engine, fills whole lots. Python
        refuses such a portfolio live, so the engines' own streams are driven here."""
        book = make(lot=1.0, capital=1000.0, cash_buffer=0.0, absent="last_close")
        programs = [book._program(compiler._engine(e, book.ir)) for e in ENGINES]
        names = [n for n, _ in book.inputs]

        def row(*opens):
            v = {"w": 0.5, "_delist": 0.0}
            return np.array([[v.get(n, np.nan if o is None else o) for n in names] for o in opens])
        qty = PORTFOLIO_OUTPUTS.index("fill_qty")
        for a in programs:
            for b in programs:
                live = a.panel_stream()
                live.update(row(10.0, 10.0), np.array([True, True]))
                data = live.snapshot()
                again = b.restore_panel(data)
                self.assertEqual(again.snapshot(), data)
                for s in (live, again):
                    s.update(row(14.0, None), np.array([True, False]))  # B's order fills at its last close
                    out = s.update(row(14.0, 10.0), np.array([True, True]))
                    # what it bought is sold again: it had no row at the decision
                    self.assertEqual(np.asarray(out)[1, qty], -41.0)
                self.assertEqual(live.snapshot(), again.snapshot())
        idle = programs[0].panel_stream()  # nothing is added while no such order waits
        idle.update(row(10.0, 10.0) * [n != "w" for n in names], np.array([True, True]))
        self.assertEqual(len(idle.snapshot()), len(data) - 8 * 2)


class RealOrders(unittest.TestCase):
    """What isn't noise is still sent, however small next to the account."""

    def fills(self, price, w, capital, **kw):
        c = np.full((len(w), 1), price)
        out = []
        for engine in ENGINES:
            f = make(capital=capital, cash_buffer=0.0, **kw).backtest(frame(c, c, np.reshape(w, (-1, 1))),
                                                                      engine=engine)
            out.append(f.fills["qty"].tolist())
        for x in out[1:]:
            self.assertEqual(x, out[0])
        return out[0]

    def test_small_changes(self):
        # a satoshi and a half more in an account of $1,000,000 that holds bitcoin at $60,000 (no lot)
        first, more = self.fills(60_000.0, [0.5, 0.5 + 1e-9, 0.5 + 1e-9], 1e6)
        self.assertAlmostEqual(more, 1e-9 * 1e6 / 60_000.0, delta=1e-13)
        # $1,000,000 in an instrument at $0.0001: 100 units more of 5,000,000,000
        first, more = self.fills(0.0001, [0.5, 0.5 + 1e-8, 0.5 + 1e-8], 1e6)
        self.assertAlmostEqual(more, 100.0, delta=1e-3)
        # lots of 1e-8: one lot more
        first, more = self.fills(60_000.0, [0.1, 0.1 + 6.0001e-10, 0.1 + 6.0001e-10], 1e6, lot=1e-8)
        self.assertAlmostEqual(more, 1e-8, delta=1e-14)

    def test_a_tiny_weight(self):
        """A holding of a millionth of the account follows its target's move of a part in 10^5 at once, which is 10^-11 of
        the account. Moves of a part in 10^9, 10^-15 of it, wait: they add up, and trade once their sum passes 2^-40."""
        qty = self.fills(10.0, [1e-6, 1e-6 * (1 + 1e-5), 1e-6 * (1 + 1e-5)], 1e6)
        self.assertEqual(len(qty), 2)
        self.assertAlmostEqual(qty[1] / qty[0], 1e-5, delta=1e-8)
        steps = 1e-6 * (1 + 1e-9 * np.arange(1000))
        self.assertEqual(len(self.fills(10.0, steps[:900], 1e6)), 1)
        qty = self.fills(10.0, steps, 1e6)   # 2^-40 of the account is 909.5 such moves: the 910th trades them all
        self.assertEqual(len(qty), 2)
        self.assertAlmostEqual(qty[1] / qty[0], 910e-9, delta=1e-10)

    def test_a_close_is_exact(self):
        for price, w in ((3.7, 1e-6), (61_234.5, 0.3), (0.0001234, 1.0)):
            a, b = self.fills(price, [w, w, 0.0, 0.0], 1e6)
            self.assertEqual(a + b, 0.0)


if __name__ == "__main__":
    unittest.main()
