"""The order of the fills on a futures roll's bar (design 0038, §4.1), in every report that pairs them.

A position held into a roll's bar whose old contract opens through its stop, its target or its liquidation level is
closed there, at the old contract's open. A waiting entry can then fill in the new contract on the same bar. The exit
came first: it closes the position held, and the entry opens the next trade. Off a roll's bar, an exit by a level on an
entry's bar is always the new position's, after the entry.

The reports: ``res.trades`` and ``open_trade``, ``stats()``, ``costs()``, ``res.futures``, sweeps, and a live strategy's
``expected_fills``. The random chains check the trades against the cash, which the engines book.
"""

import math
import os
import sys
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from test_futures import make_bars, nq, table, grid, last_of, US_H  # noqa: E402
from test_futures_roll import (CHI_TZ, FILL, col, feed_live, flat, hand_case_rows, hand_chain, long_from_entry,  # noqa: E402
                               quiet, random_chain, random_strategy, two)
from weir import (Costs, Margin, Orders, Price, Time, adjusted, contracts, ema, from_entry, limit, orders,  # noqa: E402
                  strategy, where)
from weir import futures as wf  # noqa: E402
from weir.sweep import closed_trades  # noqa: E402

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
P = Price(tick=0.25)
nan = math.nan
TRADE = ["entry_bar", "exit_bar", "entry_price", "exit_price", "reason", "pnl", "rolls", "roll_costs", "entry_contract",
         "exit_contract"]


def rows(old_open=19500.0, bar=(21000, 21000, 20500, 20600)):
    """Long Z26 from row 2; on the roll's bar Z26 opens at ``old_open`` and H27 trades ``bar``, below 21,210, where the
    limit read at the decision's close waits."""
    out = hand_case_rows(fill_old=old_open)
    out[FILL] = two(flat(old_open), bar)
    out[5] = out[6] = two(flat(20600), flat(20600))
    return out


def buyer(**kw):
    """Buys at a limit at each close from 20,000 up, with a stop 2% under the fill."""
    order = {k: kw.pop(k) for k in ("exits_on_fill_bar", "stop", "target") if k in kw}
    order = {"stop": from_entry(-0.02), **order}

    @strategy(futures=nq(), **{"size": contracts(1), "capital": 100_000, **kw})
    def s(open: P, high: P, low: P, close: P) -> Orders:
        return Orders(entry=where(close >= 20000, 1.0, 0.0), entry_type=limit(close), **order)
    return s


FIRST = [2, FILL, 20500.0, 19500.0, "stop", -20_000.0, 0, 0.0, "NQZ26", "NQZ26"]


class Hand(unittest.TestCase):
    def results(self, program, chain):
        """The result on each engine, and on a live run's log."""
        out = []
        for engine in ENGINES:
            out.append(quiet(program.backtest, chain, engine=engine))
        live, _ = quiet(feed_live, program, chain)
        return out + [quiet(program.backtest, live.log)]

    def test_a_stop_then_an_entry(self):
        for res in self.results(buyer(), hand_chain(rows())):
            self.assertEqual(res.trades[TRADE].values.tolist(), [FIRST])
            t = res.open_trade
            self.assertEqual((t["entry_bar"], t["entry_price"], t["side"], t["qty"], t["rolls"], t["roll_costs"],
                              t["entry_contract"]), (FILL, 21000.0, 1, 1.0, 0, 0.0, "NQH27"))
            self.assertEqual(len(res.futures.fills), 0)  # nothing was rolled
            self.assertEqual(col(res, "equity").tolist()[3:], [110_000.0, 80_000.0 - 8_000.0, 72_000.0, 72_000.0])
            s = quiet(res.stats)
            self.assertEqual((s["trades"], s["win_rate_pct"], s["profit_factor"]), (1, 0.0, 0.0))

    def test_a_target_then_an_entry(self):
        # the target, 21,525, is passed at Z26's open
        s = buyer(stop=None, target=from_entry(0.05))
        for res in self.results(s, hand_chain(rows(old_open=21600.0))):
            self.assertEqual(res.trades[TRADE].values.tolist(),
                             [[2, FILL, 20500.0, 21600.0, "target", 22_000.0, 0, 0.0, "NQZ26", "NQZ26"]])
            self.assertEqual((res.open_trade["entry_bar"], res.open_trade["entry_contract"]), (FILL, "NQH27"))

    def test_a_liquidation(self):
        # liquidated under 19,392.50, at Z26's open; what is left, 7,800, is less than an entry's margin
        s = buyer(stop=None, capital=30_000, margin=Margin.per_contract(initial=9_000.0, maintenance=8_500.0))
        for res in self.results(s, hand_chain(rows(old_open=19390.0))):
            self.assertEqual(res.trades[TRADE].values.tolist(),
                             [[2, FILL, 20500.0, 19390.0, "liquidation", -22_200.0, 0, 0.0, "NQZ26", "NQZ26"]])
            self.assertIsNone(res.open_trade)

    def test_the_new_position_closes_too(self):
        """A broker with one exit slot has no column for the second exit: the trade is listed with the P&L the cash
        shows, no exit price and the reason ``unknown``."""
        s = buyer(exits_on_fill_bar=True, costs=Costs(commission_per_unit=5.0))
        for res in self.results(s, hand_chain(rows())):
            first, second = res.trades[TRADE].values.tolist()
            self.assertEqual(first, FIRST[:5] + [-20_010.0] + FIRST[6:])
            self.assertEqual(second[:3] + second[4:],
                             [FILL, FILL, 21000.0, "unknown", -8_410.0, 0, 0.0, "NQH27", "NQH27"])
            self.assertTrue(math.isnan(second[3]))
            self.assertEqual(res.open_trade["entry_bar"], 5)
            self.assertEqual(col(res, "cash")[FILL], 100_000.0 - 20_010.0 - 8_410.0)
            stats = quiet(res.stats)
            self.assertEqual((stats["trades"], stats["win_rate_pct"]), (2, 0.0))
            for exact in (False, True):
                c = res.costs(exact=exact)
                self.assertEqual(c[["entry_bar", "exit_bar", "open"]].values.tolist(),
                                 [[2, FILL, False], [FILL, FILL, False], [5, -1, True]])
                self.assertEqual([float(x) for x in c["total"].iloc[[0, 2]]], [10.0, 5.0])
                self.assertTrue(math.isnan(c["total"].iloc[1]) and math.isnan(c["commission"].iloc[1]))

    def test_a_sweep(self):
        for kw, want in (({}, (1, 0.0)), ({"exits_on_fill_bar": True}, (2, 0.0))):
            s = buyer(**kw)
            got = quiet(weir.sweep, lambda k, s=s: s, hand_chain(rows()), grid={"k": [1]}, workers=1)
            self.assertEqual(tuple(got.table.iloc[0][["trades", "win_rate_pct"]]), want)

    def test_live_fills_in_order(self):
        z, h = "NQZ26", "NQH27"
        want = [{"kind": "stop", "price": 19500.0, "pnl": -20_000.0, "contract": z},
                {"kind": "entry", "price": 21000.0, "qty": 1.0, "contract": h}]
        _, steps = quiet(feed_live, buyer(), hand_chain(rows()))
        self.assertEqual(steps[FILL].expected_fills, want)
        _, steps = quiet(feed_live, buyer(exits_on_fill_bar=True), hand_chain(rows()))
        got = steps[FILL].expected_fills
        self.assertEqual(got[:2], want)
        self.assertEqual((len(got), got[2]["kind"], got[2]["contract"]), (3, "unknown", h))
        self.assertTrue(math.isnan(got[2]["price"]) and math.isnan(got[2]["pnl"]))

    def test_a_stop_on_the_entrys_bar_still_comes_after_it(self):
        # flat into the roll's bar: the entry fills in H27, and its stop closes it there
        data = rows(bar=(21000, 21000, 20500, 20600))
        data[2] = two(flat(20500, 19000), flat(20700, 19200))
        data[3] = two(flat(19000, 21000), flat(19200, 21210))
        for res in self.results(buyer(exits_on_fill_bar=True), hand_chain(data)):
            t = res.trades[TRADE].values.tolist()[-1]
            self.assertEqual(t, [FILL, FILL, 21000.0, 20580.0, "stop", -8_400.0, 0, 0.0, "NQH27", "NQH27"])


# --- random chains -------------------------------------------------------------------------------------------------
def gapped_chain(seed):
    """Hourly bars (one in three) of 3 to 5 contracts, some missing; at a roll's fill each contract opens away from its
    last close."""
    rng = np.random.default_rng(seed)
    tb = table("2026-06", "2028-06")
    names = list(tb["contract"][1:1 + int(rng.integers(3, 6))])
    last = last_of(tb)
    end = pd.Timestamp(last[names[-2]], unit="us", tz="UTC").tz_convert(CHI_TZ) + pd.Timedelta(days=3)
    times = grid("2026-08-25 00:00", end.strftime("%Y-%m-%d %H:%M"), US_H)
    times = times[np.arange(len(times)) % 3 == 0]
    df = make_bars(times, names, rng, carry=int(rng.choice([60, -60, 0, 400])), last=last)
    df = df[rng.random(len(df)) >= .05].reset_index(drop=True)
    run = quiet(wf.run, nq(), wf.Chain(df, tb))
    k = run.frame["_contract"].to_numpy().astype(int)
    for i in np.flatnonzero(run.frame["_roll_old_open"].notna().to_numpy()):
        for c, gap in ((k[i - 1], rng.choice([-150, -40, 40, 150])), (k[i], rng.choice([-20, 0, 20]))):
            at = (df["t"] == run.frame.index[i]) & (df["contract"] == run.names[c])
            df.loc[at, ["open", "high", "low", "close"]] += float(gap)
    return wf.Chain(df, tb)


def drawn(seed):
    rng = np.random.default_rng(900 + seed)
    k, d = int(rng.integers(3, 15)), float(rng.choice([0.5, 1.0] if seed % 3 == 0 else [5.0, 10.0, 30.0]))
    kw = {}
    if seed % 4 == 3:
        kw["margin"] = Margin.per_contract(initial=20_000.0, maintenance=19_000.0)

    @strategy(futures=nq(), size=contracts(1), capital=21_000 if kw else 1_000_000, **kw)
    def s(t: Time, open: P, high: P, low: P, close: P) -> Orders:
        up = adjusted(close) > ema(adjusted(close), k)
        side = where(up, 1.0, -1.0 if seed % 2 else 1.0)
        return Orders(entry=side, entry_type=limit(where(side > 0, close + 2.0, close - 2.0)),
                      exits_on_fill_bar=seed % 3 == 0, stop=None if kw else from_entry(-0.0001 * d), target=from_entry(0.0002 * d))
    return s


class RandomChains(unittest.TestCase):
    SEEDS = range(90)

    def test_the_trades_are_the_cash(self):
        """Every trade is its own: without costs a trade no roll falls in makes its two prices' difference, and at every
        close with no position the cash is the capital plus the trades' P&L so far."""
        swapped = unknown = 0
        for seed in self.SEEDS:
            s = drawn(seed)
            res = quiet(s.backtest, gapped_chain(seed), engine=ENGINES[seed % len(ENGINES)])
            tr, cash, pos = res.trades, col(res, "cash"), col(res, "position")
            self.assertTrue((tr["entry_bar"] <= tr["exit_bar"]).all())
            self.assertTrue((tr["entry_bar"].to_numpy()[1:] >= tr["exit_bar"].to_numpy()[:-1]).all())
            known = (tr["reason"] != "unknown").to_numpy()
            self.assertEqual(int(tr["exit_price"].isna().sum()), int((~known).sum()))
            own = (known & (tr["rolls"] == 0)).to_numpy()
            made = tr["side"] * tr["qty"] * 20.0 * (tr["exit_price"] - tr["entry_price"])
            np.testing.assert_allclose(tr["pnl"][own], made[own], rtol=0, atol=1e-6, err_msg=str(seed))
            booked = np.zeros(len(cash))
            np.add.at(booked, tr["exit_bar"].to_numpy(), tr["pnl"].to_numpy())
            closed = pos == 0.0
            np.testing.assert_allclose(cash[closed], (s.capital + np.cumsum(booked))[closed], rtol=0, atol=1e-6,
                                       err_msg=str(seed))
            entries = np.flatnonzero(~np.isnan(col(res, "entry_price")))  # each entry is a trade
            last = [] if res.open_trade is None else [res.open_trade["entry_bar"]]
            self.assertEqual(tr["entry_bar"].tolist() + last, entries.tolist())
            swapped += int((tr["exit_bar"].isin(tr["entry_bar"]) & (tr["entry_bar"] < tr["exit_bar"])
                            & tr["reason"].isin(["stop", "target", "liquidation"])).sum())
            unknown += int((~known).sum())
        self.assertGreater(min(swapped, unknown), 5, (swapped, unknown))

    def test_every_report_has_the_same_trades(self):
        """The engines, a live log, a sweep, ``costs()`` and the live fills."""
        for seed in range(0, 60, 6):
            chain, s = gapped_chain(seed), drawn(seed)
            results = [quiet(s.backtest, chain, engine=e) for e in ENGINES]
            live, steps = quiet(feed_live, s, chain)
            results.append(quiet(s.backtest, live.log))
            res = results[0]
            for other in results[1:]:
                pd.testing.assert_frame_equal(other.trades[TRADE], res.trades[TRADE], check_exact=True)
            stats, tr = quiet(res.stats), res.trades
            row = quiet(weir.sweep, lambda k, s=s: s, chain, grid={"k": [1]}, workers=1).table.iloc[0]
            for name in ("trades", "win_rate_pct", "profit_factor"):
                np.testing.assert_equal(row[name], stats[name], f"{seed} {name}")
            costs = res.costs()
            done = costs[~costs["open"]]
            self.assertEqual(done[["entry_bar", "exit_bar"]].values.tolist(),
                             tr[["entry_bar", "exit_bar"]].values.tolist())
            # the live fills, paired as they come, are the trades
            got, held = [], None
            for t, step in enumerate(x for x in steps if x is not None):
                for f in step.expected_fills:
                    if f["kind"] == "entry":
                        self.assertIsNone(held)
                        held = (t, f["price"], f["contract"])
                    elif f["kind"] != "roll":
                        got.append([held[0], t, held[1], f["kind"], held[2], f["contract"]])
                        held = None
            self.assertEqual(got, tr[["entry_bar", "exit_bar", "entry_price", "reason", "entry_contract",
                                      "exit_contract"]].values.tolist())


class RollCosts(unittest.TestCase):
    """``res.costs()`` of a futures strategy has what its rolls cost, so the total is all the trade paid."""

    def check(self, res, ticks, unit=2.5):
        """Each closed trade's total is its P&L before costs (every leg at the market's price) less its P&L, for a
        strategy that pays ``unit`` a contract and ``ticks`` ticks; the rolls paid what the bars booked."""
        c, exact, tr = res.costs(), res.costs(exact=True), res.trades
        self.assertEqual(list(c.columns), ["entry_bar", "exit_bar", "open", "commission", "slippage", "spread", "impact",
                                           "rounding", "roll", "total"])
        frame, b = res.futures.frame, res.bars
        old_open, new_open = frame["_roll_old_open"].to_numpy(), frame["open"].to_numpy()
        rolled = b["roll_old_price"].notna().to_numpy()
        crossed = 0
        for k, x in tr.iterrows():
            row = c.iloc[k]
            self.assertEqual((row["entry_bar"], row["exit_bar"]), (x["entry_bar"], x["exit_bar"]))
            if x["reason"] == "unknown":
                self.assertTrue(row[["commission", "roll", "total"]].isna().all())
                continue
            raw, points = x["entry_price"] - x["side"] * ticks * 0.25, 0.0
            for i in np.flatnonzero(rolled[x["entry_bar"] + 1:x["exit_bar"] + 1]) + x["entry_bar"] + 1:
                points, raw, crossed = points + old_open[i] - raw, new_open[i], crossed + 1
            points += x["exit_price"] + x["side"] * ticks * 0.25 - raw
            gross = x["side"] * x["qty"] * 20.0 * points
            self.assertAlmostEqual(row["total"], gross - x["pnl"], places=5)
            self.assertAlmostEqual(row["roll"], x["roll_costs"], places=9)
            self.assertAlmostEqual(row["commission"], 2 * unit * x["qty"], places=9)
            parts = exact.iloc[k][["commission", "slippage", "spread", "impact", "rounding", "roll"]]
            self.assertEqual(sum(parts), exact.iloc[k]["total"])
            self.assertAlmostEqual(float(exact.iloc[k]["total"]), row["total"], places=6)
        if res.open_trade is not None:
            self.assertAlmostEqual(c["roll"].iloc[-1], res.open_trade["roll_costs"], places=9)
        return crossed

    def test_random_chains(self):
        roll = Costs(commission_per_unit=1.0, slippage_ticks=3)
        crossed = 0
        for seed in range(9):
            kw = [{}, {"roll_costs": roll}, {"roll_costs": roll, "roll_fill": "spread"}][seed % 3]
            s, chain = random_strategy(seed, costs=Costs(commission_per_unit=2.5, slippage_ticks=1), **kw), random_chain(seed)
            for engine in ("python", "rust") if weir.engine() == "rust" else ("python",):
                crossed += self.check(quiet(s.backtest, chain, engine=engine), 1)
        self.assertGreater(crossed, 20)

    def test_hand_cases(self):
        """A trade rolled once: 15 for its own two fills, and for its roll 15, 22 with ``roll_costs`` and 11 as a spread
        (one contract). An exit the bars don't show leaves the row blank."""
        roll = Costs(commission_per_unit=1.0, slippage_ticks=2)
        for kw, paid in (({}, 15.0), ({"roll_costs": roll}, 22.0), ({"roll_costs": roll, "roll_fill": "spread"}, 11.0)):
            s = long_from_entry(costs=Costs(commission_per_unit=2.5, slippage_ticks=1), **kw)
            chain = hand_chain(hand_case_rows(low_new=19700.0))
            c, tr = quiet(s.backtest, chain).costs(), quiet(s.backtest, chain).trades
            self.assertEqual((c["roll"].iat[0], c["total"].iat[0]), (paid, 15.0 + paid))
            free = quiet(long_from_entry().backtest, chain).trades
            self.assertAlmostEqual(free["pnl"].iat[0] - tr["pnl"].iat[0], 15.0 + paid, places=6)
        s = buyer(costs=Costs(commission_per_unit=2.5, slippage_ticks=1))
        self.check(quiet(s.backtest, hand_chain(rows(bar=(21000, 21000, 19000, 19500)))), 1)

    def test_a_strategy_without_futures_has_no_such_column(self):
        @weir.strategy(size=weir.units(1), costs=Costs(commission_per_unit=1.0))
        def s(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0)
        df = pd.DataFrame({k: [10.0] * 4 for k in ("open", "high", "low", "close")})
        self.assertNotIn("roll", s.backtest(df).costs().columns)


class NothingElseChanges(unittest.TestCase):
    """Without such a bar the reports take the code they took before: ``roll_fills`` is None."""

    def bars(self, **columns):
        n = len(columns["entry_price"])
        base = {c: [nan] * n for c in ("entry_price", "exit_price", "trade_pnl", "roll_old_price")}
        base.update(exit_reason=[0.0] * n, cash=[0.0] * n)
        return {k: np.array(v, dtype=float) for k, v in {**base, **columns}.items()}

    def test_what_makes_one(self):
        stopped = {"entry_price": [100, 110, nan], "exit_price": [nan, 90, nan], "exit_reason": [0, 1, 0]}
        held = self.bars(position=[1, 1, 1], **stopped)
        self.assertEqual(orders.roll_fills(held.get).first.tolist(), [False, True, False])
        # flat before: the stop is the new position's
        self.assertIsNone(orders.roll_fills(self.bars(position=[0, 1, 1], **stopped).get))
        reversal = {**stopped, "exit_reason": [0, 4, 0]}  # already before the entry
        self.assertIsNone(orders.roll_fills(self.bars(position=[1, 1, 1], **reversal).get))
        del held["roll_old_price"]  # not a futures strategy
        self.assertIsNone(orders.roll_fills(held.get))

    def test_a_futures_strategys_other_rolls(self):
        none = 0
        for seed in range(12):
            @strategy(futures=nq(), size=contracts(1), capital=1_000_000)
            def s(t: Time, open: P, high: P, low: P, close: P) -> Orders:
                return Orders(entry=where(adjusted(close) > ema(adjusted(close), 8), 1.0, 0.0), stop=from_entry(-0.002))
            res = quiet(s.backtest, gapped_chain(seed))
            b = {k: res.bars[k].to_numpy() for k in res.bars.columns}
            if orders.roll_fills(b.get) is not None:
                continue
            none += len(res.trades)
            old = orders._trade_table(*(b.get(c, np.full(len(res.bars), nan)) for c in orders._TRADE_COLUMNS))[0]
            pd.testing.assert_frame_equal(res.trades[list(old.columns)], old, check_exact=True)
            e, x, pnl = closed_trades(b["entry_price"], b["exit_price"], b["exit_reason"], b["trade_pnl"],
                                      np.full(len(res.bars), nan), np.full(len(res.bars), nan))
            self.assertEqual((e.tolist(), x.tolist(), pnl.tolist()),
                             tuple(old[c].tolist() for c in ("entry_bar", "exit_bar", "pnl")))
        self.assertGreater(none, 20)


if __name__ == "__main__":
    unittest.main()
