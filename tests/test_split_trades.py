"""Trades across a stock split, everywhere they are rebuilt from fills (design 0020, phase 3).

The engines rescale what is held on a split's bar, before its fills. What Python then rebuilds from the fills must do
the same: a portfolio's episodes (``trades``, ``open_trades`` and the statistics made from them, in a backtest, a
sweep and a live warmup), and for a strategy with ``capacity=`` the sweep's trades, ``res.excursions()`` and
``res.costs()``. The reference for a trade's row is a strategy's own trade table (``split_ratio``); the reference for
the money is the account: P&L of the closed and open episodes is the change in equity.
"""

import functools
import math
import os
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import test_entry_orders as eo  # noqa: E402
import test_margin as mg  # noqa: E402
import weir  # noqa: E402
from test_broker_splits import ENGINES, pf_panel, pf_split, random_pf, same  # noqa: E402
from weir import Bool, Costs, Orders, Price, Ratio, Volume, Weights, WeirWarning, where  # noqa: E402
from weir.orders import Strategy  # noqa: E402

nan = math.nan


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        return fn(*a, **k)


def bars(px, split, start="2024-01-01", close=None, **cols):
    px = np.asarray(px, dtype=float)
    return pd.DataFrame({"open": px, "close": px if close is None else np.asarray(close, dtype=float),
                         "_split": np.asarray(split, dtype=float),
                         **{k: np.asarray(v, dtype=float) for k, v in cols.items()}},
                        index=pd.date_range(start, periods=len(px)))


def portfolio(**kw):
    """Holds the weight in column ``w``, rebalancing where ``r`` is 1; ``lot`` in column ``lot`` with ``lots=True``."""
    lots, P = kw.pop("lots", False), kw.pop("price", Price)
    kw = {"capital": 1000.0, "cash_buffer": 0.0, "splits": True, **kw}
    if lots:
        def pf(open: P, close: P, w: Ratio, r: Bool, lot: Volume) -> Weights:
            return Weights(w, rebalance=r, lot=lot)
    else:
        def pf(open: P, close: P, w: Ratio, r: Bool) -> Weights:
            return Weights(w, rebalance=r)
    return weir.portfolio(name="pf", **kw)(pf)


def every_way(test, pf, df, **kw):
    """The backtest on each engine, a live warmup and a sweep's statistics, checked to give the same trades."""
    results = [quiet(pf.backtest, df, engine=e, **kw) for e in ENGINES]
    first = results[0]
    for r in results[1:]:
        pd.testing.assert_frame_equal(r.trades, first.trades, check_exact=True)
        test.assertEqual(r.open_trades, first.open_trades)
    st = quiet(first.stats)
    if isinstance(df.index, pd.MultiIndex) and not kw:
        live = pf.live(universe=sorted(set(df.index.get_level_values(1))))
        t, inst = (pd.Series(df.index.get_level_values(j)) for j in (0, 1))
        last = t.groupby(inst.to_numpy()).transform("max")
        warm = quiet(live.warmup, df.assign(_delist=((t == last) & (last < t.max())).to_numpy(dtype=float)))
        pd.testing.assert_frame_equal(warm.trades, first.trades, check_exact=True)
        test.assertEqual(warm.open_trades, first.open_trades)
    row = quiet(weir.sweep, lambda k: pf, df, grid={"k": [1]}, workers=1, columns=kw or None).table.iloc[0]
    for k in ("trades", "win_rate_pct", "profit_factor"):
        test.assertTrue(same(float(row[k]), float(st[k])), (k, row[k], st[k]))
    return first


def last_marks(res) -> dict:
    """Each instrument's (units, mark) on its last row."""
    return {n: tuple(res[n][["units", "mark"]].iloc[-1]) for n in res.instruments}


def check_accounts(test, res, msg=None):
    """The closed and open episodes' P&L is the change in equity, their quantities the units held, their costs
    the account's."""
    b = res.bars.iloc[np.flatnonzero(res._t == res._t.max())[0]]
    held = last_marks(res)
    for name, (u, _) in held.items():
        test.assertEqual(name in res.open_trades, u != 0.0, msg)
        if u != 0.0:
            test.assertEqual(res.open_trades[name]["units"], u, msg)
            test.assertEqual(res.open_trades[name]["side"], 1 if u > 0 else -1, msg)
    pnl = res.trades["pnl"].sum() + sum(e["pnl"] + e["units"] * held[n][1] for n, e in res.open_trades.items())
    scale = res.capital + res.fills["price"].mul(res.fills["qty"]).abs().sum()
    test.assertLessEqual(abs(pnl - b["borrow"] - (b["equity"] - res.capital)), 1e-11 * scale, msg)
    test.assertLessEqual(abs(res.fills["cost"].sum() - b["costs"]), 1e-11 * scale, msg)


class HandCases(unittest.TestCase):
    def test_the_report(self):
        @weir.portfolio(capital=1000.0, splits=True, cash_buffer=0.0)
        def p(open: Price, close: Price) -> Weights:
            return Weights(where(open > 7.0, 0.495, 0.0))
        res = every_way(self, p, bars([10, 10, 5, 5, 5], [1, 1, 2, 1, 1]))
        self.assertEqual(res.fills["qty"].tolist(), [49.5, -99.0])
        self.assertEqual(res.trades["pnl"].tolist(), [0.0])
        self.assertEqual(res.trades["split_ratio"].tolist(), [2.0])
        self.assertEqual(res.trades["n_fills"].tolist(), [2])
        self.assertEqual(res.open_trades, {})
        self.assertEqual(set(res.equity), {1000.0})

    def test_reported_as_a_strategys_trade(self):
        # the same fills by a strategy: its own trade table says what a trade across splits looks like
        px, sp = [10, 10, 10, 5, 5, 20, 20, 20], [1, 1, 1, 2, 1, .25, 1, 1]
        for side in (1.0, -1.0):
            df = bars(px, sp, w=[side * .5] * 6 + [0, 0], r=[1, 0, 0, 0, 0, 0, 1, 0])
            res = every_way(self, portfolio(long_only=False), df)

            def rules(open: Price, high: Price, low: Price, close: Price, en: Ratio, ex: Bool) -> Orders:
                return Orders(entry=en, exit=ex)
            s = Strategy(rules, "s", size=weir.units(50), splits=True, capital=1000.0)
            ref = s.backtest(df.assign(high=df["open"], low=df["open"], en=[side] + [0.0] * 7,
                                       ex=[0.0] * 6 + [1.0, 0.0])).trades
            for c in ("side", "entry_time", "exit_time", "entry_price", "exit_price", "pnl", "split_ratio"):
                self.assertEqual(res.trades[c].tolist(), ref[c].tolist(), (side, c))
            check_accounts(self, res)

    def test_open_across_splits(self):
        res = every_way(self, portfolio(), bars([10, 10, 5, 5, 1.25], [1, 1, 2, 1, 4], w=[.5] * 5, r=[1, 0, 0, 0, 0]))
        self.assertEqual(len(res.trades), 0)
        e = res.open_trades["pf"]
        self.assertEqual((e["units"], e["split_ratio"], e["pnl"], e["entry_price"]), (400.0, 8.0, -500.0, 10.0))

    def test_a_split_on_the_entry_bar(self):
        # the order waits across the split and fills in the new shares: the trade was not held across it
        res = every_way(self, portfolio(), bars([10, 5, 5, 5], [1, 2, 1, 1], w=[.5, 0, 0, 0], r=[1, 1, 0, 0]))
        self.assertEqual(res.fills["qty"].tolist(), [100.0, -100.0])
        self.assertEqual(res.trades[["pnl", "split_ratio"]].values.tolist(), [[0.0, 1.0]])

    def test_a_split_on_the_exit_bar(self):
        res = every_way(self, portfolio(), bars([10, 10, 10, 5, 5], [1, 1, 1, 2, 1], w=[.5, 0, 0, 0, 0],
                                                r=[1, 0, 1, 0, 0]))
        self.assertEqual(res.fills["qty"].tolist(), [50.0, -100.0])
        self.assertEqual(res.trades[["pnl", "split_ratio"]].values.tolist(), [[0.0, 2.0]])
        self.assertEqual(res.open_trades, {})

    def test_a_partial_rebalance_on_each_side_and_a_flip(self):
        # +50 at 10, 2-for-1, sold down to 60 at 5, 1-for-4 (15 at 20), bought to 25, flipped to -25, closed
        px, sp = [10, 10, 5, 5, 20, 20, 20, 20, 20], [1, 1, 2, 1, .25, 1, 1, 1, 1]
        res = every_way(self, portfolio(long_only=False),
                        bars(px, sp, w=[.5, 0, .3, 0, .5, 0, -.5, 0, 0], r=[1, 0, 1, 0, 1, 0, 1, 1, 0]))
        self.assertEqual(res.fills["qty"].tolist(), [50.0, -40.0, 10.0, -50.0, 25.0])
        self.assertEqual(res.trades["side"].tolist(), [1, -1])
        self.assertEqual(res.trades["pnl"].tolist(), [0.0, 0.0])
        self.assertEqual(res.trades["split_ratio"].tolist(), [.5, 1.0])
        self.assertEqual(res.trades["n_fills"].tolist(), [4, 2])
        self.assertEqual(res.open_trades, {})

    def test_fees(self):
        # 0.5 a unit: 50 bought, 100 sold
        res = every_way(self, portfolio(costs=Costs(commission_per_unit=0.5)),
                        bars([10, 10, 5, 5, 5], [1, 1, 2, 1, 1], w=[.5, 0, 0, 0, 0], r=[1, 0, 1, 0, 0]))
        q = res.fills["qty"].iloc[0]
        self.assertAlmostEqual(res.trades["pnl"].iloc[0], -(q * .5 + 2 * q * .5), places=10)
        self.assertAlmostEqual(res.trades["pnl"].iloc[0], res.equity.iloc[-1] - 1000.0, places=10)

    def test_filled_at_the_close(self):
        res = every_way(self, portfolio(fills="close"),
                        bars([10, 10, 5, 5, 5], [1, 1, 2, 1, 1], w=[.5, 0, 0, 0, 0], r=[1, 0, 1, 0, 0]))
        self.assertEqual(res.trades[["pnl", "split_ratio"]].values.tolist(), [[0.0, 2.0]])
        self.assertEqual(res.open_trades, {})

    def test_from_an_actions_table(self):
        df = bars([10, 10, 5, 5, 5], [1] * 5, w=[.5, 0, 0, 0, 0], r=[1, 0, 1, 0, 0]).drop(columns="_split")
        t = pd.DataFrame({"effective": [df.index[2]], "known_at": [df.index[0]], "split": [2.0],
                          "cash": [0.0], "roll": [1.0]})
        res = every_way(self, portfolio(), df, actions=t)
        self.assertEqual(res.trades[["pnl", "split_ratio"]].values.tolist(), [[0.0, 2.0]])

    def test_cash_in_lieu_belongs_to_the_trade(self):
        # 50 units, 1-for-4 on a lot of 1: 12 units and half a unit paid at the open, 40
        res = every_way(self, portfolio(lots=True),
                        bars([10, 10, 40, 40, 40, 40], [1, 1, .25, 1, 1, 1], w=[.5, 0, 0, 0, 0, 0],
                             r=[1, 0, 0, 1, 0, 0], lot=[1.0] * 6))
        self.assertEqual(res.fills["qty"].tolist(), [50.0, -12.0])
        self.assertEqual(res.trades["pnl"].tolist(), [0.0])
        self.assertEqual(res.equity.iloc[-1], 1000.0)

    def test_cash_in_lieu_on_a_bar_that_also_trades(self):
        # the remainder is told apart from the fill of the same bar
        res = every_way(self, portfolio(lots=True),
                        bars([10, 10, 40, 40, 40], [1, 1, .25, 1, 1], w=[.5, .2, 0, 0, 0], r=[1, 1, 0, 1, 0],
                             lot=[1.0] * 5))
        self.assertEqual(res.fills["qty"].tolist(), [50.0, -7.0, -5.0])  # -30 becomes -7.5, so -7
        self.assertEqual(res.trades["pnl"].tolist(), [0.0])
        self.assertEqual(res.open_trades, {})

    def test_cash_in_lieu_without_an_open(self):
        # no open on the split's bar: the remainder is paid at the last close over q
        res = every_way(self, portfolio(lots=True),
                        bars([10, 10, nan, 40, 40, 40], [1, 1, .25, 1, 1, 1], close=[10, 10, 44, 40, 40, 40],
                             w=[.5, 0, 0, 0, 0, 0], r=[1, 0, 0, 1, 0, 0], lot=[1.0] * 6))
        self.assertEqual(res.trades["pnl"].tolist(), [0.0])
        self.assertEqual(res.equity.iloc[-1], 1000.0)

    def test_a_reverse_split_that_leaves_nothing(self):
        # 50 units, 1-for-100 on a lot of 1: all of it paid in cash, no fill
        res = every_way(self, portfolio(lots=True),
                        bars([10, 10, 1000, 1000], [1, 1, .01, 1], w=[.5, 0, 0, 0], r=[1, 0, 0, 0], lot=[1.0] * 4))
        self.assertEqual(len(res.fills), 1)
        self.assertEqual(res.open_trades, {})
        t = res.trades.iloc[0]
        self.assertEqual((t["pnl"], t["exit_price"], t["reason"], t["n_fills"], t["split_ratio"]),
                         (0.0, 1000.0, "cash_in_lieu", 1, .01))
        self.assertEqual(t["exit_time"], res.equity.index[2])

    def test_cash_in_lieu_on_a_tick_grid(self):
        # one instrument's frame reaches the engine in ticks: the remainder is still paid at a price
        pf = portfolio(lots=True, price=Price(tick=0.01))
        res = every_way(self, pf, bars([10, 10, 40, 40, 40], [1, 1, .25, 1, 1], w=[.5, 0, 0, 0, 0],
                                       r=[1, 0, 0, 1, 0], lot=[1.0] * 5))
        self.assertEqual(res.trades["pnl"].tolist(), [0.0])
        self.assertEqual(quiet(res.stats)["win_rate_pct"], 0.0)
        res = every_way(self, pf, bars([10, 10, 1000, 1000], [1, 1, .01, 1], w=[.5, 0, 0, 0], r=[1, 0, 0, 0],
                                       lot=[1.0] * 4))
        self.assertEqual(res.trades[["pnl", "exit_price", "reason"]].values.tolist(), [[0.0, 1000.0, "cash_in_lieu"]])

    def test_a_portfolio_that_does_not_split_is_unchanged(self):
        df = bars([10, 10, 5, 5, 5], [1] * 5, w=[.5, 0, 0, 0, 0], r=[1, 0, 1, 0, 0]).drop(columns="_split")
        res = quiet(portfolio(splits=False).backtest, df)
        self.assertNotIn("split_ratio", res.trades)
        self.assertEqual(res.trades["pnl"].tolist(), [-250.0])


class Accounts(unittest.TestCase):
    def random(self, seed, split):
        """A random panel (missing bars, one instrument that delists on odd seeds) and a random portfolio."""
        ticked, lots = seed % 4 == 1, seed % 3 != 2
        df, rng = pf_panel(4000 + seed, ticked)
        if seed % 2:
            t = df.index.get_level_values(0)
            df = df[~((df.index.get_level_values(1) == "I0") & (t > t.unique()[len(t.unique()) * 2 // 3]))]
        df = pf_split(df, rng, n=4, qs=(2.0, 3.0, 0.25, 1.0 / 3.0, 10.0, 0.01)) if split else df.assign(_split=1.0)
        if ticked:
            df[["open", "close"]] = weir.round_to_tick(df[["open", "close"]], {"open": 0.01, "close": 0.01}).clip(
                lower=0.01)
        return df, random_pf(seed, lots=lots, tick=0.01 if ticked else None)

    def test_the_trades_add_up_to_the_account(self):
        held = in_lieu = shorts = opened = 0
        for split in (False, True):
            for seed in range(60):
                df, pf = self.random(seed, split)
                res = quiet(pf.backtest, df)
                check_accounts(self, res, (seed, split))
                ratio = res.trades["split_ratio"]
                if not split:
                    self.assertTrue((ratio == 1.0).all())
                    continue
                held += int((ratio != 1.0).sum())
                shorts += int(((ratio != 1.0) & (res.trades["side"] == -1)).sum())
                in_lieu += int((res.trades["reason"] == "cash_in_lieu").sum())
                opened += sum(e["split_ratio"] != 1.0 for e in res.open_trades.values())
        self.assertGreater(min(held, in_lieu, shorts, opened), 5, (held, in_lieu, shorts, opened))

    def test_a_ticked_frame_is_its_one_instrument_panel(self):
        # both engines and a sweep on the frame and on the panel, and a live warmup on the panel
        n = 0
        for seed in range(24):
            rng = np.random.default_rng(4200 + seed)
            T = 40
            q = np.ones(T)
            q[rng.choice(np.arange(3, T), 4, replace=False)] = rng.choice([2.0, 3.0, .25, 1.0 / 3.0, .1, .01], 4)
            c = 50.0 * np.cumprod(1.0 + rng.integers(-40, 41, T) / 1024.0) / np.cumprod(q)
            o = c * (1.0 + rng.integers(-6, 7, T) / 1024.0)
            df = bars(np.maximum(np.round(o / .01), 1.0) * .01, q, close=np.maximum(np.round(c / .01), 1.0) * .01,
                      w=rng.integers(-32, 33, T) / 64.0, r=rng.random(T) < .3, lot=np.full(T, [1.0, 5.0][seed % 2]))
            df = weir.round_to_tick(df, {"open": .01, "close": .01})
            df.loc[df.index[rng.random(T) < .05], "open"] = nan
            pf = portfolio(lots=True, long_only=False, price=Price(tick=0.01), capital=10_000.0,
                           costs=Costs(commission_per_unit=0.0078125))
            one = every_way(self, pf, df)
            panel = every_way(self, pf, pd.concat({"pf": df}).swaplevel())
            check_accounts(self, one, seed)
            pd.testing.assert_frame_equal(one.trades, panel.trades, check_exact=True)
            self.assertEqual(one.open_trades, panel.open_trades)
            n += int((one.trades["reason"] == "cash_in_lieu").sum())
        self.assertGreater(n, 3)

    def test_every_way_gives_the_same_trades(self):
        for seed in range(12):
            df, pf = self.random(seed, True)
            every_way(self, pf, df)

    def test_fed_from_live_steps(self):
        # what a live run records its trades with: ``Episodes`` given each step's fills and splits as they happen
        from weir.portfolio import Episodes, Split
        across = in_lieu = 0
        for seed in range(12):
            df, pf = self.random(seed, True)
            t, inst = (pd.Series(df.index.get_level_values(j)) for j in (0, 1))
            last = t.groupby(inst.to_numpy()).transform("max")
            df = df.assign(_delist=((t == last) & (last < t.max())).to_numpy(dtype=float))
            live, book, mark, closed = pf.live(universe=sorted(set(inst))), Episodes(), {}, []
            for at, rows in df.groupby(level=0, sort=False):
                bars_ = {name: row.to_dict() for (_, name), row in rows.iterrows()}
                step = quiet(live.update, at, bars_)
                splits = [Split(n, b["_split"], step.values[n]["units"],
                                b["open"] if b["open"] == b["open"] else mark.get(n, nan) / b["_split"])
                          for n, b in bars_.items()]
                fills = sorted(step.expected_fills.items(), key=lambda f: f[1].qty > 0)  # sells, then buys
                closed += book.step(at, fills + list(step.delist_closes.items()), splits)
                mark.update({n: v["mark"] for n, v in step.values.items()})
            want = quiet(pf.backtest, df)
            got = pd.DataFrame(closed, columns=want.trades.columns)
            key = ["exit_time", "instrument", "entry_time"]
            pd.testing.assert_frame_equal(got.sort_values(key, ignore_index=True),
                                          want.trades.sort_values(key, ignore_index=True), check_exact=True,
                                          check_dtype=False)
            self.assertEqual(book.open, want.open_trades)
            across += int((got["split_ratio"] != 1.0).sum())
            in_lieu += int((got["reason"] == "cash_in_lieu").sum())
        self.assertGreater(min(across, in_lieu), 0)

    def test_a_planted_split_changes_no_trade(self):
        # prices divided by a power of two from the split on: every episode is the same, bit for bit
        n = 0
        for seed in range(30):
            df, rng = pf_panel(4100 + seed)
            df["lot"] = 0.0
            pf = random_pf(seed)
            base, got = quiet(pf.backtest, df.assign(_split=1.0)), quiet(pf.backtest, pf_split(df, rng))
            cols = ["instrument", "entry_time", "exit_time", "side", "reason", "n_fills", "pnl"]
            pd.testing.assert_frame_equal(got.trades[cols], base.trades[cols], check_exact=True)
            self.assertEqual({k: (e["pnl"], e["n_fills"]) for k, e in got.open_trades.items()},
                             {k: (e["pnl"], e["n_fills"]) for k, e in base.open_trades.items()})
            n += int((got.trades["split_ratio"] != 1.0).sum())
        self.assertGreater(n, 10)


# --- a strategy's trades, costs and excursions ---------------------------------------------------------------------
def splitting(module, sp):
    """``module``'s random strategy for the settings ``sp`` (stop and limit entries, margin and liquidations,
    capacity), with a broker that splits."""
    with mock.patch.object(module, "Strategy", functools.partial(Strategy, splits=True)):
        return module.build(sp)


def with_splits(df, rng, qs, tick=None, n=4):
    """``df`` with ``n`` splits at random rows of each instrument, and each row's factor so far."""
    inst = df.index.get_level_values(1) if df.index.nlevels == 2 else np.zeros(len(df))
    q = np.ones(len(df))
    for name in sorted(set(inst)):
        rows = np.flatnonzero(inst == name)
        q[rng.choice(rows[1:], min(n, len(rows) - 1), replace=False)] = rng.choice(qs, min(n, len(rows) - 1))
    factor = pd.Series(q).groupby(np.asarray(inst)).cumprod().to_numpy()
    out = df.copy()
    for c in ("open", "high", "low", "close", "stp", "lim", "fund_"):
        if c in out:
            out[c] = out[c] / factor
    if tick:
        for c in ("open", "high", "low", "close"):
            out[c] = np.maximum(np.round(out[c] / tick), 1.0) * tick
        out["high"] = out[["open", "high", "close"]].max(axis=1, skipna=False)
        out["low"] = out[["open", "low", "close"]].min(axis=1, skipna=False)
    if "volume" in out:
        out["volume"] = out["volume"] * factor
    return out.assign(_split=q), factor


def swept(s, df):
    return quiet(weir.sweep, lambda k: s, df, grid={"k": [1]}, workers=1).table.iloc[0]


class Strategies(unittest.TestCase):
    def cases(self, free):
        """(label, strategy, data, tick, generator) from both random corpora, single and panel. ``free``: only what
        doesn't depend on the share a price is quoted in (no costs per share, fixed quantities or ticks)."""
        for module, single, panels in ((eo, range(24), range(500, 505)), (mg, range(40), range(100, 106))):
            for seed in [*single, *panels]:
                sp = module.draw(seed)
                df = (module.single_data if seed < 100 else module.panel_data)(sp)
                if df.index.nlevels == 2:
                    n = df.index.get_level_values(1).nunique()
                    sp = {**sp, "sleeves": n, "capital": 10_000.0 * n}
                if free:
                    sp = {**sp, "tick": None, "slip": 0.0, "unit": 0.0, "pv": 1.0}
                    sp["size"] = "percent" if module is eo else ("percent", 200.0)
                elif module is mg and seed % 4 == 3 and sp["capacity"] is None and seed < 100:
                    sp["tick"] = 0.25
                yield (module.__name__, seed), splitting(module, sp), df, sp["tick"], np.random.default_rng(seed)

    def test_a_planted_split_changes_no_trade_cost_or_excursion(self):
        # every split a power of two: the trades, what they paid and how far they went are the same
        held = levels = 0
        for label, s, df, _, rng in self.cases(free=True):
            data, factor = with_splits(df, rng, [2.0, 0.5, 4.0, 0.25])
            whole = df.assign(_split=1.0)
            base, got = quiet(s.backtest, whole), quiet(s.backtest, data)
            self.assertEqual(got.trades["pnl"].tolist(), base.trades["pnl"].tolist(), label)
            pd.testing.assert_frame_equal(got.costs(), base.costs(), rtol=1e-9, atol=1e-9, obj=str(label))
            a, b = base.excursions(whole), got.excursions(data)
            for c in ("mae_pct", "mfe_pct", "mae_r", "mfe_r", "mae_bar", "mfe_bar"):
                np.testing.assert_allclose(b[c], a[c], rtol=1e-9, atol=1e-9, err_msg=f"{label} {c}")
            np.testing.assert_allclose(b["mae"] / b["fill_price"], a["mae"] / a["fill_price"], rtol=1e-9)
            for k in ("trades", "win_rate_pct", "profit_factor"):
                self.assertTrue(same(float(swept(s, data)[k]), float(quiet(got.stats)[k])), (label, k))
            across = got.trades["split_ratio"] != 1.0
            held += int(across.sum())
            levels += int(got.trades["reason"][across].isin(["stop", "target", "liquidation"]).sum())
        self.assertGreater(held, 100)
        self.assertGreater(levels, 30)

    def test_any_split_ticks_and_costs_per_share(self):
        # res.costs() and res.excursions() check every fill they rebuild against the broker's, and raise if one differs
        n = 0
        for label, s, df, tick, rng in self.cases(free=False):
            data, _ = with_splits(df, rng, [2.0, 3.0, 1.0 / 3.0, 0.5, 1.5], tick)
            res = quiet(s.backtest, data)
            costs = res.costs()
            self.assertEqual(len(res.excursions(data)), len(res.trades), label)
            open_ = len(res.open_trades) if data.index.nlevels == 2 else int(res.open_trade is not None)
            self.assertEqual((int((~costs["open"]).sum()), int(costs["open"].sum())), (len(res.trades), open_), label)
            self.assertEqual(int(swept(s, data)["trades"]), int(quiet(res.stats)["trades"]), label)
            n += int((res.trades["split_ratio"] != 1.0).sum())
        self.assertGreater(n, 100)

    def capped(self, cap=0.1, **kw):
        def rules(open: Price, high: Price, low: Price, close: Price, volume: Volume, en: Bool, ex: Bool) -> Orders:
            return Orders(entry=en, exit=ex)
        return Strategy(rules, "capped", size=weir.units(90), splits=True,
                        capacity=weir.Capacity(max_participation=cap), **kw)

    def test_two_splits_between_fills(self):
        # 90 shares held across 3-for-1 and 1-for-10: (90 * 3) * .1 isn't 90 * (3 * .1) in floats, and the trade closed
        # only if the walk's quantity reached exactly 0
        df = pd.DataFrame({k: 9.0 for k in ("open", "high", "low", "close")},
                          index=pd.date_range("2024-01-01", periods=10))
        df = df.assign(volume=9000.0, en=0.0, ex=0.0, _split=1.0)
        df.iloc[1, df.columns.get_loc("en")] = 1.0
        df.iloc[7, df.columns.get_loc("ex")] = 1.0
        df.iloc[4, df.columns.get_loc("_split")], df.iloc[5, df.columns.get_loc("_split")] = 3.0, 0.1
        s = self.capped()
        res = quiet(s.backtest, df)
        self.assertEqual(res.bars["position"].iloc[-1], 0.0)
        self.assertEqual(len(res.trades), 1)
        self.assertIsNone(res.open_trade)
        self.assertEqual(res.costs()["open"].tolist(), [False])
        self.assertEqual(int(swept(s, df)["trades"]), 1)

    def test_a_warmup_that_starts_on_a_split(self):
        # a live warmup in two chunks, the second starting on the split's bar with a position held and a stop due there
        def rules(open: Price, high: Price, low: Price, close: Price, volume: Volume, en: Bool, sl: Price) -> Orders:
            return Orders(entry=en, stop=sl)
        s = Strategy(rules, "s", size=weir.units(100), splits=True,
                     capacity=weir.Capacity(max_participation=None, impact=.01))
        px = np.array([10, 10, 10, 10, 5, 5, 5], dtype=float)
        df = pd.DataFrame({"open": px, "high": px + .25, "low": px - .25, "close": px, "volume": 1000.0,
                           "en": [1.0] + [0.0] * 6, "sl": [9.5] * 4 + [4.75] * 3, "_split": [1.0] * 4 + [2, 1, 1]},
                          index=pd.date_range("2024-01-01", periods=7))
        whole = quiet(s.backtest, df)
        self.assertEqual(whole.trades["exit_bar"].tolist(), [4])
        for engine in ENGINES:
            live = s.live(engine=engine)
            first, second = quiet(live.warmup, df.iloc[:4]), quiet(live.warmup, df.iloc[4:])
            self.assertEqual(first.costs()["open"].tolist(), [True])
            self.assertEqual(len(second.costs()), 0)  # its trade began before these bars; the fill itself is checked
        self.assertAlmostEqual(whole.costs()["total"].iloc[0],
                               -whole.trades["pnl"].iloc[0] - 100 * 10 + 200 * 4.75, places=9)

    def test_panels_warmed_up_from_an_actions_table(self):
        # the splits are derived row by row, not a column of the frame: the trades across them are the backtest's
        def rules(open: Price, high: Price, low: Price, close: Price, volume: Volume, en: Bool, ex: Bool) -> Orders:
            return Orders(entry=en, exit=ex)
        s = Strategy(rules, "s", size=weir.units(100), splits=True, sleeves=2, capital=2000.0,
                     capacity=weir.Capacity(max_participation=.5))
        px = np.array([10, 10, 5, 5, 5], dtype=float)
        one = pd.DataFrame({"open": px, "high": px, "low": px, "close": px, "volume": 1000.0,
                            "en": [1.0, 0, 0, 0, 0], "ex": [0, 0, 1.0, 0, 0], "w": [.4, 0, 0, 0, 0],
                            "r": [1.0, 0, 1, 0, 0]}, index=pd.date_range("2024-01-01", periods=5))
        df = pd.concat({n: one for n in ("A", "B")}).swaplevel().sort_index()
        acts = pd.DataFrame({"instrument": ["A", "B"], "effective": [one.index[2]] * 2, "known_at": [one.index[0]] * 2,
                             "split": [2.0] * 2, "cash": [0.0] * 2, "roll": [1.0] * 2})
        for prog, cols in ((s, ["open", "high", "low", "close", "volume", "en", "ex"]),
                           (portfolio(), ["open", "close", "w", "r"])):
            want = quiet(prog.backtest, df[cols], actions=acts)
            self.assertEqual(want.trades[["pnl", "split_ratio"]].values.tolist(), [[0.0, 2.0]] * 2)
            for engine in ENGINES:
                live = prog.live(universe=["A", "B"], engine=engine)
                got = quiet(live.warmup, df[cols], actions=acts)
                pd.testing.assert_frame_equal(got.trades, want.trades, check_exact=True)
                self.assertEqual(got.open_trades, {})

    def test_costs_per_share_are_on_the_shares_that_traded(self):
        # 100 bought, 200 sold after a 2-for-1, at 0.5 a share
        def rules(open: Price, high: Price, low: Price, close: Price, en: Bool, ex: Bool) -> Orders:
            return Orders(entry=en, exit=ex)
        s = Strategy(rules, "s", size=weir.units(100), costs=Costs(commission_per_unit=.5, slippage=.25), splits=True)
        px = np.array([10, 10, 5, 5, 5], dtype=float)
        df = pd.DataFrame({"open": px, "high": px, "low": px, "close": px, "en": [1.0, 0, 0, 0, 0],
                           "ex": [0, 0, 1.0, 0, 0], "_split": [1.0, 1, 2, 1, 1]})
        for exact in (False, True):
            t, c = s.backtest(df), s.backtest(df).costs(exact)
            self.assertEqual((float(c["commission"].iloc[0]), float(c["slippage"].iloc[0])), (150.0, 75.0))
            self.assertEqual(float(c["total"].iloc[0]), -t.trades["pnl"].iloc[0])

    def test_excursions_after_a_split_the_bars_dont_show(self):
        # a second warmup's bars hold no split, but the average it carries in is between two ticks (11 / 2)
        P = Price(tick=1.0)

        def rules(open: P, high: P, low: P, close: P, en: Bool, ex: Bool) -> Orders:
            return Orders(entry=en, exit=ex)
        s = Strategy(rules, "s", size=weir.units(100), splits=True)
        px = np.array([11, 11, 6, 6, 7, 7, 8, 8], dtype=float)
        df = pd.DataFrame({"open": px, "high": px + 1, "low": px - 1, "close": px, "en": [1.0, 0, 0, 0, 0, 1, 0, 0],
                           "ex": [0, 0, 0, 0, 1.0, 0, 0, 0], "_split": [1.0, 1, 2, 1, 1, 1, 1, 1]},
                          index=pd.date_range("2024-01-01", periods=8))
        for engine in ENGINES:
            live = s.live(engine=engine)
            live.warmup(df.iloc[:3])
            rest = df.iloc[3:]
            res = live.warmup(rest)
            self.assertEqual(len(res.excursions(rest)), len(res.trades))
            for tick in (-1.0, 1.0):  # one tick off is still other data
                other = rest.copy()
                other.iloc[0, other.columns.get_loc("close")] += tick
                with self.assertRaisesRegex(ValueError, "doesn't match the result"):
                    res.excursions(other)

    def test_excursions_in_the_shares_entered(self):
        def rules(open: Price, high: Price, low: Price, close: Price, en: Bool, ex: Bool) -> Orders:
            return Orders(entry=en, exit=ex)
        px = np.array([10, 10, 5, 5, 5], dtype=float)
        df = pd.DataFrame({"open": px, "high": px + .5, "low": px - .25, "close": px, "en": [1.0, 0, 0, 0, 0],
                           "ex": [0, 0, 1.0, 0, 0], "_split": [1.0, 1, 2, 1, 1]})
        e = Strategy(rules, "s", size=weir.units(100), splits=True).backtest(df).excursions(df).iloc[0]
        self.assertEqual((e["mae"], e["mfe"], e["mae_pct"], e["mfe_pct"]), (9.5, 11.0, -5.0, 10.0))


if __name__ == "__main__":
    unittest.main()
