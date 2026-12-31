"""``DailyLoss(basis="realized")`` while a futures position rolls (designs 0037, D3, and 0038, §4.1).

A roll moves what the old contract's position had made into the cash, less the carry, which goes into the average price.
That is the open trade's profit, not a closed trade's, so the rule counts it on the day the trade closes. The roll's costs
are paid, and count at the roll. The random runs compare the rule with a count made from the trade table alone."""

import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import Costs, Orders, Time, adjusted, contracts, ema, engine_py, from_entry, strategy, where  # noqa: E402
from weir.account_rules import AccountRules, DailyLoss, MaxDrawdown  # noqa: E402

from test_futures import CME, nq  # noqa: E402
from test_futures_roll import (FILL, P, chain_table, col, flat, hand_chain, long_from_entry, quiet, random_chain,  # noqa: E402
                               two)

ENGINES = ("python", "rust")


def rules(limit, basis="realized", **kw):
    return AccountRules(calendar=CME, daily_loss=DailyLoss(limit, basis=basis), **kw)


def rows(last=(21_000.0, 21_210.0), roll=(21_000.0, 21_210.0)):
    """Bought at 20,000, up to 21,000 where it rolls (the next contract at 21,210: a carry of 1%), then ``last``."""
    return [two(flat(19990), flat(20190)), two(flat(20000, 20500), flat(20200, 20700)),
            two(flat(20500, 20800), flat(20700, 21010)), two(flat(20800, 21000), flat(21010, 21210)),
            two(flat(roll[0]), flat(roll[1])), two(flat(last[0]), flat(last[1])), two(flat(last[0]), flat(last[1]))]


def side_until(side, bars, reverse=0.0, **kw):
    """In the market on ``side`` from the second row, out (or the other way with ``reverse``) at the open of row ``bars``."""
    @strategy(futures=nq(), size=contracts(5), capital=100_000, bar="1h", **kw)
    def held(open: P, high: P, low: P, close: P) -> Orders:
        n = weir.cumsum(where(close > 0.0, 1.0, 1.0))
        return Orders(entry=where(n < bars, side, reverse), exit=n == bars if not reverse else None,
                      when_in_position="reverse" if reverse else "ignore")
    return held


class Hand(unittest.TestCase):
    def runs(self, s, rs):
        a, b = (quiet(s.backtest, hand_chain(rs), engine=e) for e in ENGINES)
        self.assertTrue(np.array_equal(a.bars.to_numpy(), b.bars.to_numpy(), equal_nan=True))
        return b

    def test_a_roll_without_costs_closes_nothing(self):
        """5 NQ, $100,000 of open profit. The roll puts $99,000 less $100,000 into the cash: no trade has closed, so a
        $1,000 limit isn't reached, as with ``basis="equity"``."""
        for basis in ("realized", "equity"):
            with self.subTest(basis=basis):
                r = self.runs(long_from_entry(bar="1h", size=contracts(5), account_rules=rules(1_000, basis)), rows())
                self.assertEqual(col(r, "cash")[FILL], 99_000.0)
                self.assertEqual(col(r, "position").tolist(), [0.0] + [5.0] * 6)
                self.assertEqual(col(r, "eval_event").max(), 0.0)

    def test_the_floor_moves_with_the_cash(self):
        """``daily_floor`` is on the cash: the roll moves both, and the trade's close takes it back."""
        r = self.runs(side_until(1.0, 5, account_rules=rules(1_000)), rows())
        self.assertEqual(col(r, "daily_floor").tolist(), [99_000.0] * 4 + [98_000.0] + [99_000.0] * 2)
        self.assertEqual(r.trades["pnl"].tolist(), [100_000.0])

    def test_the_rolls_costs_count_at_the_roll(self):
        """$100 a contract on each leg: $1,000. A limit of $1,000 is reached at the roll, and one of $1,001 isn't. The two
        ticks of slippage a side make $1,100 of it."""
        for costs, limit, hit in ((Costs(commission_per_unit=100.0), 1_000, True),
                                  (Costs(commission_per_unit=100.0), 1_001, False),
                                  (Costs(commission_per_unit=100.0, slippage_ticks=2), 1_100, True),
                                  (Costs(commission_per_unit=100.0, slippage_ticks=2), 1_101, False)):
            with self.subTest(costs=costs, limit=limit):
                r = self.runs(long_from_entry(bar="1h", size=contracts(5), roll_costs=costs, account_rules=rules(limit)), rows())
                self.assertEqual(col(r, "exit_reason")[FILL], engine_py.ACCOUNT_EXIT if hit else 0.0)
                self.assertEqual(col(r, "eval_event")[FILL], engine_py.EV_DAILY if hit else 0.0)

    def test_the_trades_close_counts_all_of_it(self):
        """Bought at 20,000, rolled at 21,000 and 21,210, sold at 20,191 in the new contract: a loss of $19 a point times
        5 contracts, $1,900. The cash fell by $1,000 at the roll and $900 at the exit: only the exit's day counts, all of it."""
        for limit, hit in ((1_900, True), (1_901, False)):
            with self.subTest(limit=limit):
                r = self.runs(side_until(1.0, 5, account_rules=rules(limit)), rows((19_981.0, 20_191.0)))
                self.assertEqual(r.trades["pnl"].tolist(), [-1_900.0])
                self.assertEqual(col(r, "eval_event")[FILL + 1], engine_py.EV_DAILY if hit else 0.0)
                self.assertEqual(col(r, "eval_event")[FILL], 0.0)

    def test_a_reversal_at_the_roll(self):
        """It replaces the roll: the old contract closes at its open with its $100,000, and nothing is carried."""
        r = self.runs(side_until(1.0, 4, reverse=-1.0, account_rules=rules(1_000)), rows())
        self.assertEqual(col(r, "position")[FILL], -5.0)
        self.assertEqual(r.trades["pnl"].tolist(), [100_000.0])
        self.assertEqual(col(r, "daily_floor")[FILL], 99_000.0)
        self.assertEqual(col(r, "eval_event").max(), 0.0)

    def test_a_failing_limit(self):
        s = long_from_entry(bar="1h", size=contracts(5), account_rules=AccountRules(
            calendar=CME, daily_loss=DailyLoss(1_000, basis="realized", fails=True), max_drawdown=MaxDrawdown(50_000)))
        self.assertEqual(self.runs(s, rows()).evaluation.verdict, "open")


def holder(seed, basis="realized", limit=None):
    """Holds for days, so that trades cross rolls and days, with commissions, slippage and sometimes other roll costs."""
    rng = np.random.default_rng(90_000 + seed)
    k, n = int(rng.integers(40, 200)), int(rng.integers(1, 6))
    stop, flip = 0.01 + 0.02 * rng.random(), bool(rng.random() < 0.5)
    limit = float(rng.choice([1_000, 2_000, 4_000, 12_000])) if limit is None else limit
    kw = {} if rng.random() < 0.5 else {"roll_costs": Costs(commission_per_unit=40.0, slippage_ticks=3),
                                        "roll_fill": "spread" if rng.random() < 0.5 else "legs"}

    @strategy(futures=nq(), size=contracts(n), capital=1_000_000, bar="1h", account_rules=rules(limit, basis),
              costs=Costs(commission_per_unit=2.5, slippage_ticks=int(rng.integers(0, 3))), **kw)
    def hs(t: Time, open: P, high: P, low: P, close: P) -> Orders:
        up = adjusted(close) > ema(adjusted(close), k)
        return Orders(entry=where(up, 1.0, -1.0), stop=None if flip else from_entry(-stop),
                      when_in_position="reverse" if flip else "ignore")
    return hs, limit


def counted(r, limit):
    """(each row's realized result of the day, the rows where it reaches the limit), from the trades and the roll costs."""
    day, cost, new = (col(r, k) for k in ("eval_day", "roll_cost", "roll_new_price"))
    priced = ~np.isnan(r.futures.frame["close"].to_numpy())
    entry_fee = 2.5
    carried, opened = {}, {}
    for e, x, q, pnl in zip(*(r.trades[k].to_numpy() for k in ("entry_bar", "exit_bar", "qty", "pnl"))):
        fee = entry_fee * abs(q)
        opened.setdefault(int(e), []).append((-fee, False))
        paid = fee + np.nansum(np.where(np.isnan(new[int(e) + 1:int(x) + 1]), 0.0, cost[int(e) + 1:int(x) + 1]))
        (carried if e < x else opened).setdefault(int(x), []).append((pnl + paid, True))
    q = col(r, "position")
    last = int(r.trades["exit_bar"].max()) if len(r.trades) else -1
    for i in np.flatnonzero(~np.isnan(col(r, "entry_price"))):
        if q[-1] != 0.0 and i >= last and int(i) not in {int(e) for e in r.trades["entry_bar"]}:
            opened.setdefault(int(i), []).append((-entry_fee * abs(q[-1]), False))  # the trade still open at the end
    total, today, hits, paused = 0.0, [], [], False
    for i in range(len(day)):
        if i and day[i] != day[i - 1]:
            total, paused = 0.0, False
        moves = [] if np.isnan(new[i]) else [(-cost[i], bool(priced[i]))]
        for amount, check in moves + carried.get(i, []) + opened.get(i, []):
            total += amount
            if check and not paused and total <= -limit + 1e-6:
                paused = True
                hits.append(i)
        today.append(total)
    return np.array(today), hits


class Random(unittest.TestCase):
    def test_the_rule_counts_closed_trades_and_costs(self):
        rolled = hits = 0
        for seed in range(32):
            with self.subTest(seed=seed):
                s, limit = holder(seed)
                r = quiet(s.backtest, random_chain(seed, names_n=5), engine=ENGINES[seed % 2])
                today, want = counted(r, limit)
                self.assertEqual(np.flatnonzero(col(r, "eval_event") == engine_py.EV_DAILY).tolist(), want)
                shown = col(r, "cash") - (col(r, "daily_floor") + limit)
                np.testing.assert_allclose(shown, today, atol=1e-5)
                rolled += int((~np.isnan(col(r, "roll_new_price"))).sum())
                hits += len(want)
        self.assertGreater(rolled, 30)
        self.assertGreater(hits, 20)

    def test_trades_are_as_without_the_rule(self):
        """What a trade made doesn't depend on how the rule counts it (to the last digits)."""
        for seed in range(6):
            with self.subTest(seed=seed):
                a, b = (quiet(holder(seed, basis, 1e9)[0].backtest, random_chain(seed, names_n=4)) for basis in ("realized", "equity"))
                np.testing.assert_allclose(a.trades["pnl"], b.trades["pnl"], rtol=1e-12, atol=1e-9)
                self.assertTrue(np.array_equal(a.bars["cash"], b.bars["cash"]))
                self.assertTrue(np.array_equal(a.bars["equity"], b.bars["equity"], equal_nan=True))

    def test_live_and_restored_as_the_backtest(self):
        for seed in range(4):
            with self.subTest(seed=seed):
                s, _ = holder(seed, limit=4_000.0)
                ch = random_chain(seed, names_n=3)
                want = quiet(s.backtest, ch, engine="rust").bars
                tb, names = chain_table(ch), list(want.columns)
                live = s.live(contracts=tb, engine="python")
                got = []
                for i in range(len(ch)):
                    a, b = ch.starts[i], ch.starts[i + 1]
                    bars = {ch.contracts[int(ch.k[j])]: {c: float(ch.values[c][j]) for c in weir.futures.RAW} for j in range(a, b)}
                    step = quiet(live.update, float(ch.times[i]), bars=bars)
                    if step is None:
                        continue  # a row the program doesn't get
                    got.append([step.values[k] for k in names])
                    if i % 97 == 0 or not np.isnan(step.values["roll_new_price"]):
                        live = quiet(weir.load_state, s, live.state_bytes(), contracts=tb, engine=ENGINES[i % 2])
                self.assertTrue(np.array_equal(np.array(got), want.to_numpy(), equal_nan=True))


if __name__ == "__main__":
    unittest.main()
