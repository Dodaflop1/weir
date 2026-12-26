"""A weight falls from large to small: the units left carry the rounding of those sold, a large part of so few, and that
is no order either (design 0015, §14). An instrument that is held isn't traded for less than 2^-40 of the account's
size. The ledger here is kept in 60-digit decimals, where the rounding of doubles doesn't exist."""

import os
import sys
import unittest
from decimal import Decimal as D
from decimal import localcontext

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from test_portfolio_noise import ENGINES, frame, make, random_case  # noqa: E402

LIMIT = D(2) ** -40
SEEDS = int(os.environ.get("WEIR_SMALL_WEIGHTS_N", "160"))
FIRST = int(os.environ.get("WEIR_SMALL_WEIGHTS_FIRST", "0"))


def ledger(c, w, capital, order_fee, pct):
    """The fills ``(row, instrument, units)`` and the equity of a long-only portfolio that fills at the close, and the
    values of the changes it made or left, next to the account's size."""
    fee, rate, cash, units = D(order_fee), D(pct) / 100, D(capital), [D(0)] * c.shape[1]
    fills, equity, shares = [], [], []
    for t in range(len(c)):
        px, weight = [D(float(x)) for x in c[t]], [D(float(x)) for x in w[t]]
        held = [u * p for u, p in zip(units, px)]
        total = cash + sum(held)
        size = total + sum(held)

        def change(j, left):
            d = weight[j] * left - held[j]
            return D(0) if weight[j] and held[j] and abs(d) <= LIMIT * size else d
        left = total
        for _ in range(200):
            before, left = left, total - sum(abs(d) * rate + fee for j in range(len(px)) if (d := change(j, left)))
            if abs(left - before) <= D(10) ** -40 * total:
                break
        for j, p in enumerate(px):
            d = change(j, left)
            shares.append(abs(weight[j] * left - held[j]) / size if held[j] and weight[j] else D(1))
            if d:
                q = d / p if weight[j] else -units[j]
                fills.append((t, j, q))
                units[j] += q
                cash -= q * p + abs(d) * rate + fee
        equity.append(cash + sum(u * p for u, p in zip(units, px)))
    return fills, equity, shares


def small_case(seed):
    """Blocks of five days on the same prices: a large weight on the first, then a small one, from 0.1 to 1e-9."""
    _, c, _, kw = random_case(seed)
    g = np.random.default_rng(50_000 + seed)
    T, n = c.shape
    block = np.arange(T) // 5 * 5
    w = np.where(np.arange(T)[:, None] % 5 == 0, g.uniform(0.2, 0.95, (T, n)), 10.0 ** g.uniform(-9, -1, (T, n))[block])
    return c[block], np.where(g.random((T, n))[block] < 0.1, 0.0, w) / n, kw


class SmallWeights(unittest.TestCase):
    def test_as_many_orders_at_every_weight(self):
        for small in (1e-2, 1e-4, 3e-5, 1e-5, 1e-6, 1e-7, 1e-9):
            for engine in ENGINES:
                for fills in ("close", "tradingview"):
                    n = 0
                    for seed in range(10):
                        g = np.random.default_rng(seed)
                        c = 50.0 * np.exp(np.cumsum(g.normal(0.0, 0.02, 4))).repeat(6)[:, None]
                        w = np.full((24, 1), small)
                        w[::6, 0] = g.uniform(0.3, 0.95, 4)
                        n += len(make(order_fee=5.0, capital=1e6, cash_buffer=0.0, fills=fills).backtest(
                            frame(c, c, w), engine=engine).fills)
                    self.assertEqual(n, 10 * 8, (small, engine, fills))   # up and down, four times

    def test_against_exact_accounts(self):
        kept = 0
        for seed in range(FIRST, FIRST + SEEDS):
            c, w, kw = small_case(seed)
            with localcontext() as ctx:
                ctx.prec = 60
                fills, equity, shares = ledger(c, w, **kw)
                kept += sum(1 for x in shares if 0 < x <= LIMIT)
            for engine in ENGINES:
                with self.subTest(seed=seed, engine=engine):
                    res = make(cash_buffer=0.0, fills="close", **kw).backtest(frame(c, c, w), engine=engine)
                    f = res.fills
                    day = (f["time"] - pd.Timestamp("2024-01-01")).dt.days
                    got = sorted(zip(day, f["instrument"], f["qty"]))
                    want = sorted((t, f"X{j}", float(q)) for t, j, q in fills)
                    self.assertEqual([x[:2] for x in got], [x[:2] for x in want])
                    np.testing.assert_allclose([x[2] for x in got], [x[2] for x in want], rtol=1e-4)
                    np.testing.assert_allclose(res.equity, [float(x) for x in equity], rtol=1e-11)

    def test_live_and_restored(self):
        """Long and short, with leverage: both engines agree, and live sends what the backtest fills, restored on
        either engine on the way."""
        for seed in range(30):
            c, w, kw = small_case(seed)
            g = np.random.default_rng(seed)
            w = w * np.where(g.random(w.shape[1]) < 0.5, -1.0, 1.0) * float(g.choice([1.0, 3.0]))
            book = make(cash_buffer=0.0, long_only=False, max_gross=5.0, **kw)
            df, names = frame(c, c, w), [f"X{j}" for j in range(w.shape[1])]
            res = [book.backtest(df, engine=e) for e in ENGINES]
            for other in res[1:]:
                pd.testing.assert_frame_equal(res[0].bars, other.bars, check_exact=True)
            live, sent = book.live(universe=names, engine=ENGINES[0]), []
            for t, day in enumerate(pd.date_range("2024-01-01", periods=len(c))):
                if t % 7 == 6:
                    live = weir.load_state(book, live.state_bytes(), universe=names, instruments=names,
                                           engine=ENGINES[t % len(ENGINES)])
                step = live.update(day, {n: {"open": c[t, j], "close": c[t, j], "w": w[t, j]}
                                         for j, n in enumerate(names)})
                sent.append(len(step.intents))
            self.assertEqual(sum(sent[:-1]), len(res[0].fills), seed)   # the last day's fill after the data

    def test_steps_too_small_to_trade_add_up(self):
        """A weight that grows by 2^-43 a day, an eighth of the limit: an order on each ninth day, never further behind
        than the limit."""
        c = np.full((60, 1), 8.0)
        w = 2.0 ** -20 + 2.0 ** -43 * np.arange(60)[:, None]
        for engine in ENGINES:
            res = make(capital=2.0 ** 20, cash_buffer=0.0, fills="close").backtest(frame(c, c, w), engine=engine)
            self.assertEqual(list((res.fills["time"] - pd.Timestamp("2024-01-01")).dt.days), list(range(0, 60, 9)))
            behind = np.abs(res.bars["weight"].to_numpy() - w[:, 0])
            self.assertLess(behind.max(), 1.001 * 2.0 ** -40)

    def test_opening_and_closing(self):
        """From 0 and to 0 always trade, long and short, however small."""
        c = np.full((8, 1), 10.0)
        for small in (1e-6, 1e-13, 1e-15, -1e-13):
            w = np.array([0.0, small, small, 0.0, 0.0, 0.5, small, 0.0])[:, None]
            for engine in ENGINES:
                f = make(capital=1e6, cash_buffer=0.0, fills="close", long_only=False).backtest(
                    frame(c, c, w), engine=engine)
                self.assertEqual(len(f.fills), 5, (small, engine))
                self.assertEqual(f.bars["units"].tolist()[3:5] + f.bars["units"].tolist()[-1:], [0.0] * 3)

    def test_a_lot_worth_less_than_the_limit(self):
        """A lot is an order however large the account, and pays its commission: fifty lots of 1e-8 at $100, worth
        $0.00005, in an account of $1,000,000,000, whose limit is about $0.0009."""
        c = np.full((6, 1), 100.0)
        w = np.array([1e-6, 1e-6, 1e-6 + 5.01e-14, 1e-6 + 5.01e-14, 1e-6, 1e-6])[:, None]
        for engine in ENGINES:
            for basis in ("solve", "pre_trade"):
                book = make(lot=1e-8, order_fee=1e-3, capital=1e9, cash_buffer=0.0, fills="close", cost_basis=basis)
                f = book.backtest(frame(c, c, w), engine=engine).fills
                np.testing.assert_allclose(f["qty"], [10.0, 5e-7, -5e-7], rtol=0.03, err_msg=basis)
                self.assertEqual(f["cost"].tolist(), [1e-3] * 3, (engine, basis))

    def test_prices_at_or_below_zero(self):
        """One instrument's price is 0 or less for some days. Prices and weights stay the same in blocks of five days,
        so nothing is traded after a block's third, in any instrument; at such a price only a close is an order."""
        for seed in range(48):
            g = np.random.default_rng(seed)
            n, block = int(g.integers(2, 5)), np.arange(40) // 5 * 5
            c = 50.0 * np.exp(np.cumsum(g.normal(0.0, 0.03, (40, n)), axis=0))[block]
            c[15:25, 0] = (0.0, -0.01, -3.0, -40.0)[seed % 4]
            w = np.where(np.arange(40)[:, None] % 5 == 0, g.uniform(0.2, 0.9, (40, n)),
                         10.0 ** g.uniform(-9, -4, (40, n))[block]) / n
            short = seed // 4 % 2 == 1
            book = make(order_fee=5.0, capital=1e6, cash_buffer=0.02, fills="close", long_only=not short,
                        cost_basis=("solve", "pre_trade")[seed // 8 % 2], absent=("hold", "last_close")[seed // 16 % 2])
            res = [book.backtest(frame(c, c, w * np.where(short, -1.0, 1.0)), engine=e) for e in ENGINES]
            for other in res[1:]:
                pd.testing.assert_frame_equal(res[0].bars, other.bars, check_exact=True)
            f, units = res[0].fills, res[0].bars["units"].unstack()
            self.assertTrue(((f["time"] - pd.Timestamp("2024-01-01")).dt.days % 5 < 3).all(), seed)
            for _, x in f[f["price"] <= 0.0].iterrows():
                self.assertEqual(units.loc[x["time"], x["instrument"]], 0.0)

    def test_an_account_below_zero(self):
        """A short that ruins the account, with a small holding beside it: it is liquidated whole, and then nothing."""
        c = np.array([[10.0, 10.0]] * 3 + [[40.0, 10.0]] * 4)
        w = np.tile([-0.9, 1e-6], (7, 1))
        for engine in ENGINES:
            book = make(order_fee=1.0, capital=1e4, cash_buffer=0.0, long_only=False)
            res = book.backtest(frame(c, c, w), engine=engine)
            self.assertLess(res.equity.iloc[-1], 0.0)
            self.assertEqual(res.bars["units"].tolist()[-2:], [0.0, 0.0])
            self.assertEqual(res.fills["reason"].tolist()[-2:], ["liquidation"] * 2)


if __name__ == "__main__":
    unittest.main()
