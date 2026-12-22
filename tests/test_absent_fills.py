"""Fills in instruments without a row (LUC-172): a portfolio with ``absent="last_close"`` trades an instrument on a
timestamp it has no row for, at its last close. The account always had those fills; ``fills`` and everything made from it
(``trades``, ``open_trades``, ``stats()``, a sweep, the cost of a walk-forward switch) must have them too.

The reference is the portfolio kernel itself: every fill it makes, and the units and cash it ends with.
"""

import itertools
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
from test_broker_splits import pf_panel, pf_split  # noqa: E402
from test_portfolio import quiet, random_panel, random_portfolio  # noqa: E402
from weir import Bool, Costs, Events, Price, Ratio, Time, Volume, Weights, cs_rank, engine_py  # noqa: E402
from weir.sweep import _Holdings  # noqa: E402

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
D = pd.date_range("2024-01-01", periods=8)


def portfolio(**kw):
    P = kw.pop("price", Price)

    @weir.portfolio(name="pf", **{"capital": 1000.0, "cash_buffer": 0.0, "absent": "last_close", **kw})
    def pf(open: P, close: P, w: Ratio, r: Bool) -> Weights:
        return Weights(w, rebalance=r)
    return pf


def panel(**px):
    """A row per instrument and day where the price isn't None: ``name=[(price, weight, rebalance), None, ...]``."""
    rows = [(D[i], n, float(x[0]), float(x[0]), float(x[1]), float(x[2]))
            for i in range(max(map(len, px.values()))) for n, xs in px.items() if (x := xs[i]) is not None]
    return pd.DataFrame(rows, columns=["t", "i", "open", "close", "w", "r"]).set_index(["t", "i"])


def splitting_pf(seed, lots, tick):
    P = Price(tick=tick) if tick else Price

    @weir.portfolio(name=f"pf{seed}", splits=True, absent="last_close", capital=100_000.0, cash_buffer=0.0,
                    long_only=seed % 4 < 2, max_gross=1.0 + .5 * (seed % 2), fills=("tradingview", "close")[seed % 5 == 0],
                    costs=Costs(commission_pct=0.1, commission_per_order=1.0))
    def pf(open: P, close: P, x: Ratio, lot: Volume) -> Weights:
        return Weights(cs_rank(x, pct=True) - 0.4, rebalance=x > -.4, lot=lot if lots else None)
    return pf


def kernel_run(pf, df):
    """A backtest on the Python engine, every fill its kernel made (time, instrument, quantity, price, cost, reason),
    in order, and the kernel at the end."""
    made, kernels, rows = [], [], []
    fill, add, row = engine_py.Portfolio._fill, engine_py.Portfolio.add_lanes, engine_py.Portfolio.row

    def spy(self, j, q, raw, comm, reason, out, slot):
        fill(self, j, q, raw, comm, reason, out, slot)
        o = out[j]
        made.append((len(rows) - 1, j, o[slot], self._p(o[slot + 1]), o[slot + 2], engine_py.FILL_REASONS[reason]))

    def grown(self, n):
        kernels.append(self)
        add(self, n)

    def stepped(self, *a):
        rows.append(None)
        row(self, *a)
    with mock.patch.object(engine_py.Portfolio, "_fill", spy), mock.patch.object(engine_py.Portfolio, "row", stepped), \
            mock.patch.object(engine_py.Portfolio, "add_lanes", grown):
        res = quiet(pf.backtest, df, engine="python")
    return res, [(res.equity.index[t], res.instruments[j], *f) for t, j, *f in made], kernels[-1]


def rows_of(res) -> set:
    return set(zip(res.bars.index.get_level_values(0), res.bars.index.get_level_values(1)))


def absent_fills(res) -> int:
    """How many of the result's fills have no row."""
    have = rows_of(res)
    return sum((f.time, f.instrument) not in have for f in res.fills.itertuples())


def same_results(test, pf, df, **kw):
    """Both engines and a sweep give the same tables and statistics; the first result."""
    results = [quiet(pf.backtest, df, engine=e, **kw) for e in ENGINES]
    first = results[0]
    for r in results[1:]:
        pd.testing.assert_frame_equal(r.fills, first.fills, check_exact=True)
        pd.testing.assert_frame_equal(r.trades, first.trades, check_exact=True)
        test.assertEqual(r.open_trades, first.open_trades)
    st = quiet(first.stats)
    for e in ENGINES if not kw else ():  # a sweep takes no event tables
        row = quiet(weir.sweep, lambda k: pf, df, grid={"k": [1]}, workers=1, engine=e).table.iloc[0]
        test.assertIsNone(row["error"])
        for k in ("trades", "win_rate_pct", "profit_factor"):
            a, b = float(row[k]), float(st[k])
            test.assertTrue(a == b or (a != a and b != b), (k, a, b))
    return first


class HandCases(unittest.TestCase):
    def test_closed_on_a_day_without_a_row(self):
        # both bought at 10; on the third day B has no row and the weights are 0: B is sold at its last close, 10
        df = panel(A=[(10, .5, 1), (10, 0, 0), (12, 0, 1), (12, 0, 0)], B=[(10, .5, 1), (10, 0, 0), None, None])
        res = same_results(self, portfolio(), df.assign(_delist=0.0))
        self.assertEqual(res.fills[["time", "instrument", "qty", "price"]].values.tolist(),
                         [[D[1], "A", 50.0, 10.0], [D[1], "B", 50.0, 10.0], [D[3], "A", -50.0, 12.0],
                          [D[3], "B", -50.0, 10.0]])
        self.assertEqual(res.trades[["instrument", "exit_time", "pnl", "reason"]].values.tolist(),
                         [["A", D[3], 100.0, "rebalance"], ["B", D[3], 0.0, "rebalance"]])
        self.assertEqual(res.open_trades, {})
        self.assertEqual(quiet(res.stats)["trades"], 2)
        self.assertEqual(res.cash.tolist(), [1000.0, 0.0, 0.0, 1100.0])

    def test_filled_at_the_close(self):
        df = panel(A=[(10, .5, 1), (12, 0, 1)], B=[(10, .5, 1), None])
        res = same_results(self, portfolio(fills="close"), df.assign(_delist=0.0))
        self.assertEqual(res.fills[["time", "instrument", "qty"]].values.tolist(),
                         [[D[0], "A", 50.0], [D[0], "B", 50.0], [D[1], "A", -50.0], [D[1], "B", -50.0]])
        self.assertEqual(res.open_trades, {})

    def test_an_order_that_waits_is_bought_without_a_row_then_sold(self):
        # B's order from the first close fills on a day without a row, and the next decision there sells it again
        df = panel(A=[(10, .5, 1), (10, .5, 1), (10, .5, 0), (10, .5, 0)], B=[(10, .5, 1), None, None, (11, 0, 0)])
        res = same_results(self, portfolio(), df)
        self.assertEqual(res.fills[res.fills["instrument"] == "B"][["time", "qty"]].values.tolist(),
                         [[D[1], 50.0], [D[2], -50.0]])
        t = res.trades.iloc[0]
        self.assertEqual((t["instrument"], t["entry_time"], t["exit_time"], t["pnl"]), ("B", D[1], D[2], 0.0))
        self.assertEqual(list(res.open_trades), ["A"])

    def test_a_liquidation(self):
        # short A at 10 on borrowed weight, A at 40 ruins the account: B, without a row, is closed with it
        df = panel(A=[(10, -.9, 1), (10, 0, 0), (40, 0, 0), (40, 0, 0)], B=[(10, .9, 1), (10, 0, 0), None, None])
        for how, at in (("tradingview", 3), ("close", 3)):
            res = same_results(self, portfolio(long_only=False, max_gross=2.0, fills=how), df.assign(_delist=0.0))
            last = res.fills.tail(2)
            self.assertEqual(sorted(last["instrument"]), ["A", "B"])
            self.assertEqual(last[["time", "reason"]].values.tolist(), [[D[at], "liquidation"]] * 2, how)
            self.assertEqual(res.open_trades, {})
            self.assertEqual(res.trades["reason"].tolist(), ["liquidation"] * 2)

    def test_costs_and_ticks(self):
        # a price in the table is a price, not a count of ticks, moved by the slippage as any other fill's
        P = Price(tick=0.25)
        df = panel(A=[(10, .5, 1), (10, 0, 0), (12, 0, 1), (12, 0, 0)], B=[(10, .5, 1), (10, 0, 0), None, None])
        pf = portfolio(price=P, costs=Costs(slippage_ticks=1, commission_per_unit=.5), max_gross=1.0)
        res = same_results(self, pf, df.assign(_delist=0.0))
        b = res.fills[(res.fills["instrument"] == "B") & (res.fills["qty"] < 0)].iloc[0]
        self.assertEqual((b["time"], b["price"], b["cost"]), (D[3], 9.75, -b["qty"] * .5))

    def test_absent_hold_has_none(self):
        df = panel(A=[(10, .5, 1), (10, 0, 0), (12, 0, 1), (12, 0, 0)], B=[(10, .5, 1), (10, 0, 0), None, None])
        res = same_results(self, portfolio(absent="hold"), df.assign(_delist=0.0))
        self.assertEqual(absent_fills(res), 0)
        self.assertEqual(list(res.open_trades), ["B"])

    def test_with_an_event_input(self):
        # a program with an event table takes another entry point of the engine
        @weir.portfolio(capital=1000.0, cash_buffer=0.0, absent="last_close")
        def pf(t: Time, open: Price, close: Price, r: Bool, news: Events(x=Ratio, bar="1D")) -> Weights:
            return Weights(news.x, rebalance=r)
        df = panel(A=[(10, 0, 0), (10, 0, 1), (10, 0, 0), (12, 0, 1), (12, 0, 0)],
                   B=[(10, 0, 0), (10, 0, 1), (10, 0, 0), None, None]).drop(columns="w").assign(_delist=0.0)
        df.index.names = ["timestamp", "instrument"]
        news = pd.DataFrame({"instrument": ["A", "B", "A", "B"], "x": [.5, .5, 0., 0.],
                             "known_at": [D[0], D[0], D[2], D[2]]})
        news["known_at"] += pd.Timedelta(hours=9)
        res = same_results(self, pf, df, news=news)
        self.assertEqual(absent_fills(res), 1)
        self.assertEqual(res.open_trades, {})

    def test_what_a_switch_trades(self):
        # walk-forward prices a change of setting from the units held: B was sold after its last row
        df = panel(A=[(10, .5, 1), (10, 0, 0), (12, 0, 1), (12, 0, 0), (12, 0, 0)],
                   B=[(10, .5, 1), (10, 0, 0), None, None, None]).assign(_delist=0.0)
        for e in ENGINES:
            sw = quiet(weir.sweep, lambda k: portfolio(), df, grid={"k": [1]}, workers=1, engine=e, freq="D")
            h = _Holdings(sw, 0)
            self.assertEqual(h.at(D[3])[1].tolist(), [50.0, 50.0])
            self.assertEqual(h.at(D[4])[1].tolist(), [0.0, 0.0])


class SwitchCosts(unittest.TestCase):
    def switched(self, df, engine, **kw):
        """The switching cost of each window, the pick alternating between two settings that hold different units."""
        def make(k):
            @weir.portfolio(name="pf", capital=1000.0, cash_buffer=0.0, costs=Costs(commission_per_unit=0.001), **kw)
            def pf(open: Price, close: Price, w: Ratio, r: Bool) -> Weights:
                return Weights(w * k, rebalance=r)
            return pf
        sw = quiet(weir.sweep, make, df, grid={"k": [1.0, 0.5]}, workers=1, engine=engine, freq="D")
        picks = iter([0, 1] * 10)
        return quiet(sw.walk_forward, train=4, test=2, select=lambda frame: next(picks))["windows"]["switch_cost"].tolist()

    def test_a_portfolio_that_splits(self):
        # it writes a tick of 0/0 when it has no grid: a division by zero before
        days = pd.date_range("2024-01-01", periods=12)
        df = pd.DataFrame({"open": 10.0, "close": 10.0, "w": .5, "r": [1.0] + [0.0] * 11}, index=days)
        for e in ENGINES:
            want = self.switched(df, e)
            self.assertGreater(sum(c > 0.0 for c in want), 1)
            self.assertEqual(self.switched(df.assign(_split=1.0), e, splits=True), want)

    def test_after_a_fill_without_a_row(self):
        # B is sold on day 5, where it has no row: a switch after that trades A alone. Of 1,000: 250 against 125
        # of A, so 125 is traded. Held instead, B is set aside when A is sized: 187.5 of A and 250 of B against 109.375
        # and 125, so 203.125
        days = pd.date_range("2024-01-01", periods=12)
        rows = [(d, n, 10.0, 10.0, .25, float(i in (0, 4)), 0.0) for i, d in enumerate(days) for n in "AB"
                if n == "A" or i < 4]
        df = pd.DataFrame(rows, columns=["t", "i", "open", "close", "w", "r", "_delist"]).set_index(["t", "i"])
        for e in ENGINES:
            for kw in ({}, {"splits": True}):
                d = df.assign(_split=1.0) if kw else df
                hold = self.switched(d, e, **kw)
                sold = self.switched(d, e, absent="last_close", **kw)
                k = len(sold) - 1
                self.assertAlmostEqual(sold[k] / hold[k], 125.0 / 203.125, delta=.001)


class RandomPortfolios(unittest.TestCase):
    def check(self, pf, df, exact, msg):
        """Every fill of the kernel is in ``fills``, in its order, and they add up to its units and cash."""
        res, made, k = kernel_run(pf, df)
        got = list(res.fills[["time", "instrument", "qty", "price", "cost", "reason"]].itertuples(index=False, name=None))
        self.assertEqual(got, self.in_table_order(made), msg)
        for r in [res] + [quiet(pf.backtest, df, engine=e) for e in ENGINES[1:]]:
            pd.testing.assert_frame_equal(r.fills, res.fills, check_exact=True)
            pd.testing.assert_frame_equal(r.trades, res.trades, check_exact=True)
            self.assertEqual(r.open_trades, res.open_trades, msg)
        held = dict(zip(res.instruments, k.units))
        self.assertEqual({n: e["units"] for n, e in res.open_trades.items()}, {n: u for n, u in held.items() if u}, msg)
        self.assertEqual(res.trades["n_fills"].sum() + sum(e["n_fills"] for e in res.open_trades.values()),
                         len(got) + self.flips(res), msg)
        if exact:  # no splits, interest or ticks: the kernel's own additions
            cash, units = res.capital, dict.fromkeys(res.instruments, 0.0)
            for _, name, q, px, cost, _ in made:
                cash = (cash - q * px) - cost
                units[name] += q
            self.assertEqual((cash, units), (k.cash, held), msg)
        return res

    @staticmethod
    def in_table_order(made) -> list:
        """The kernel closes a day's delistings in lane order; the table lists the sells first."""
        out = []
        for (_, delist), part in itertools.groupby(made, lambda f: (f[0], f[5] == "delist")):
            out += sorted(part, key=lambda f: f[2] >= 0) if delist else part
        return out

    @staticmethod
    def flips(res) -> int:
        """Fills that closed one trade and opened the next: each counts in both."""
        opened = list(zip(res.trades["instrument"], res.trades["entry_time"])) + [
            (n, e["entry_time"]) for n, e in res.open_trades.items()]
        ends = set(zip(res.trades["instrument"], res.trades["exit_time"]))
        fills = res.fills.groupby(["instrument", "time"]).size()
        return sum(o in ends and fills[o] == 1 for o in opened)

    def test_the_fills_add_up(self):
        n = bought = 0
        for seed in range(80):
            rng = np.random.default_rng(9000 + seed)
            df = random_panel(seed)
            df = df[rng.random(len(df)) < .8]
            pf = random_portfolio(seed, absent="last_close", borrow_pct=0.0)
            res = self.check(pf, df, True, seed)
            k = absent_fills(res)
            n += k > 0
            have = rows_of(res)
            gone = res.fills[np.array([(f.time, f.instrument) not in have for f in res.fills.itertuples()], dtype=bool)]
            bought += int((gone["qty"] > 0).sum())
        self.assertGreater(n, 40)
        self.assertGreater(bought, 10)

    def test_with_splits_lots_and_ticks(self):
        n = 0
        for seed in range(40):
            rng = np.random.default_rng(9100 + seed)
            ticked = seed % 2 == 1
            pf = splitting_pf(seed, lots=seed % 3 == 0, tick=0.01 if ticked else None)
            df, _ = pf_panel(9100 + seed, ticked)
            df = df[rng.random(len(df)) < .8]
            df = pf_split(df, rng, n=4, qs=(2.0, 3.0, .25, 10.0))
            if ticked:
                df[["open", "close"]] = weir.round_to_tick(df[["open", "close"]], {"open": .01, "close": .01}).clip(
                    lower=.01)
            n += absent_fills(self.check(pf, df, False, seed)) > 0
        self.assertGreater(n, 10)

    def test_sweeps_and_statistics(self):
        for seed in range(12):
            df = random_panel(seed)
            df = df[np.random.default_rng(seed).random(len(df)) < .8]
            same_results(self, random_portfolio(seed, absent="last_close"), df)


class Engines(unittest.TestCase):
    def test_a_result_with_more_fills_than_room(self):
        # the Rust engine's buffer is a guess with a second pass behind it: the C call counts what didn't fit
        if "rust" not in ENGINES:
            self.skipTest("no Rust engine")
        import ctypes

        from weir import engine_rust
        df = panel(A=[(10, .5, 1), (10, 0, 0), (12, 0, 1), (12, 0, 0)], B=[(10, .5, 1), (10, 0, 0), None, None],
                   C=[(10, .5, 1), (10, 0, 0), None, None]).assign(_delist=0.0)
        pf = portfolio(max_gross=2.0)
        want = quiet(pf.backtest, df, engine="rust").fills
        self.assertEqual(len(want), 6)
        lib = engine_rust._load()
        real, rooms = lib.weir_panel_batch_long_absent_fills, []

        def small(*a):
            a = list(a)
            rooms.append(a[15])
            if len(rooms) == 1:
                a[15] = 1
            rc = real(*a)
            if len(rooms) == 1:  # as if the room given had been 1
                n = ctypes.cast(a[16], ctypes.POINTER(ctypes.c_size_t))
                self.assertEqual(n[0], 2)
                n[0] = rooms[0] + 1
            return rc
        with mock.patch.object(lib, "weir_panel_batch_long_absent_fills", small):
            again = quiet(pf.backtest, df, engine="rust").fills
        self.assertEqual(len(rooms), 2)
        pd.testing.assert_frame_equal(again, want, check_exact=True)

    def test_a_dropped_fill_is_caught(self):
        # planted: the engines' list never reaches the result, as before LUC-172
        df = panel(A=[(10, .5, 1), (10, 0, 0), (12, 0, 1), (12, 0, 0)], B=[(10, .5, 1), (10, 0, 0), None, None])
        module = sys.modules["weir.portfolio"]
        with mock.patch.object(module, "PortfolioResult", self._without(module.PortfolioResult)):
            res = quiet(portfolio().backtest, df.assign(_delist=0.0))
        self.assertEqual(list(res.open_trades), ["B"])
        self.assertFalse(math.isclose(res.cash.iloc[-1], 1000.0 - (res.fills["qty"] * res.fills["price"]).sum()))

    @staticmethod
    def _without(cls):
        class Without(cls):
            def __init__(self, *a, absent_fills=(), **kw):
                super().__init__(*a, **kw)
        return Without


if __name__ == "__main__":
    unittest.main()
