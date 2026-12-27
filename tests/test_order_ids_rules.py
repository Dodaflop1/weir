"""Order ids and the reconciliation where a live strategy lists other orders than its columns alone tell (design 0031).

- ``Costs(max_age=)``: an entry that waits for a newer cost isn't among the intents, and is the same order when it is
  listed again.
- Account rules: a flat-by close listed after a row without prices, an account rule's close and an entry on one bar,
  and an exit that no column shows.
- A strategy whose broker splits: ``live.log`` has the bars' times as its index and says which splits each row applied.
"""

import collections
import math
import os
import sys
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import test_flat_by_missing_rows as gaps  # noqa: E402
import test_live_orders_exchange as base  # noqa: E402
import test_live_orders_max_age as aged  # noqa: E402
import test_trades_after_account_close as after  # noqa: E402
import weir  # noqa: E402
from test_futures import CME  # noqa: E402
from test_live_orders_exchange import ENGINES, NAN, TICK, P, quiet  # noqa: E402
from test_order_ids import expected  # noqa: E402
from weir import Costs, Orders, Price, Time, contracts, strategy, units  # noqa: E402
from weir.account_rules import AccountRules, DailyLoss  # noqa: E402
from weir.reconcile import SimBroker, reconcile  # noqa: E402


def program_and_bars(seed, n=300):
    """A random strategy of the simulated exchange's tests, with costs that go missing, sometimes account rules,
    and rows without prices."""
    rng = np.random.default_rng(97_000 + seed)
    c = 80_000 + np.cumsum(rng.integers(-1, 2, n) * rng.integers(0, int(rng.choice([20, 60, 200])), n))
    o = np.r_[c[:1], c[:-1]] + rng.integers(-2, 3, n) + rng.integers(-800, 800, n) * (rng.random(n) < .05)
    h, lo = np.maximum(o, c) + rng.integers(0, 6, n), np.minimum(o, c) - rng.integers(0, 6, n)
    rule, (qty, _, kw) = base.rules(rng), base.options(rng)
    kw.pop("costs")
    columns, age = int(rng.integers(1, 3)), int(rng.integers(1, 5))
    seen = aged.recorded(rng, n, columns)
    blank = rng.random(n) < .06
    if seed % 3 == 0:  # flat-by rules, and most days' last hours without prices
        kw.update(bar="1h", account_rules=AccountRules(calendar=CME, daily_loss=DailyLoss(8_000.0), max_contracts=5,
                                                       flat_by="15:10"))
        blank |= (np.arange(n) % 24 >= 17) & (np.arange(n) % 24 <= 20) & (rng.random(n) < .7)

    @strategy(size=contracts(qty, point_value=20.0), **kw)
    def s(t: Time, open: P, high: P, low: P, close: P, a: P, b: P) -> Orders:
        return aged.with_costs(rule(t, open, high, low, close), aged.costs((a, b)[:columns], age))
    df = pd.DataFrame({k: np.where(blank, NAN, x * TICK) for k, x in zip(("open", "high", "low", "close"), (o, h, lo, c))},
                      index=pd.date_range("2026-09-01", periods=n, freq="1h", tz="UTC"))
    df["a"], df["b"] = seen[0], seen[-1]
    return s, df


def micros(t):
    return int(pd.Timestamp(t).value // 1000)


class Ids(unittest.TestCase):
    def follow(self, s, live, df, want, counts, known=True):
        """Every id of every step is the backtest's, in order; one that isn't listed is the entry that waits. ``known``:
        no id may be missing."""
        for t, r in zip(df.index, df.to_dict("records")):
            step = quiet(live.update, t=t, **r)
            orders, fills = want.get((micros(t), s.name), ([], []))
            waits = len(step._waiting)
            listed = [o["id"] for o in (*step.intents, *step.on_close)]
            self.assertEqual(len(orders), waits + len(listed), t)
            counts["waiting"] += waits
            counts["late flat"] += any(o["type"] == "market" and o["reason"] == "flat_time" for o in step.intents)
            for f in step.expected_fills:
                if f["kind"] == "unknown":
                    self.assertIsNone(f["id"])
            got = [f["id"] for f in step.expected_fills if f["kind"] != "unknown"]
            fills = [x for x, f in zip(fills, step.expected_fills, strict=True) if f["kind"] != "unknown"]
            for x, y in (*zip(listed, orders[waits:], strict=True), *zip(got, fills, strict=True)):
                if x is None and not known:
                    counts["lost"] += 1
                else:
                    self.assertEqual(x, y, t)
                    counts["given"] += 1

    def test_random_strategies(self):
        """Fed bar by bar, after a warmup, and from a state loaded again."""
        counts = collections.Counter()
        for seed in range(60):
            with self.subTest(seed=seed):
                s, df = program_and_bars(seed)
                want, engine = expected(s, df), ENGINES[seed % len(ENGINES)]
                self.follow(s, s.live(engine=engine), df, want, counts)
                b = quiet(s.backtest, df).bars   # and right after rows without prices, where a flat-by close may be waiting
                held = np.flatnonzero(b["equity"].isna().to_numpy() & (b["position"] != 0.0).to_numpy()) + 1
                for cut in (40, 150, *held[:: max(1, len(held) // 4)].tolist()):
                    live = s.live(engine=engine)
                    quiet(live.warmup, df.iloc[:cut])
                    self.follow(s, live, df.iloc[cut:], want, counts)
                    again = quiet(weir.load_state, s, s.live(engine=engine).state_bytes())
                    self.follow(s, again, df.iloc[:5], expected(s, df.iloc[:5]), collections.Counter())
                    old = s.live(engine=engine)
                    quiet(old.warmup, df.iloc[:cut])
                    self.follow(s, weir.load_state(s, old.state_bytes(), engine=engine), df.iloc[cut:], want, counts,
                                known=False)
        self.assertGreater(counts["waiting"], 1000, counts)
        self.assertGreater(counts["late flat"], 100, counts)
        self.assertGreater(counts["given"], 30 * counts["lost"], counts)
        self.assertGreater(counts["lost"], 10, counts)

    def test_an_entry_waits_and_comes_back(self):
        """One limit entry, whose cost goes missing for three bars: not sent then, and the same order afterwards."""
        @strategy(size=units(10))
        def rest(t: Time, open: Price, high: Price, low: Price, close: Price, sp: Price) -> Orders:
            return Orders(entry=weir.where(close == 100.0, 1.0, 0.0), entry_type=weir.limit(close - 5.0),
                          costs=Costs(half_spread=sp, max_age=1))

        sp = [0.1, 0.1, NAN, NAN, NAN, 0.1, 0.1, 0.1]
        close = [100.0, 101, 101, 101, 101, 101, 101, 101]
        df = pd.DataFrame({k: close for k in ("open", "high", "low", "close")},
                          index=pd.date_range("2026-01-05", periods=8, freq="1h", tz="UTC")).assign(sp=sp)
        df.loc[df.index[-1], "low"] = 94.0
        live = rest.live(instrument="X")
        steps = [live.update(t=t, **r) for t, r in zip(df.index, df.to_dict("records"))]
        ids = [[o["id"].partition(".") for o in s.intents] for s in steps]
        self.assertEqual([[n for _, _, n in x] for x in ids], [["0"], ["1"], ["2"], [], [], ["5"], ["6"], []])
        self.assertEqual(len({b for x in ids for b, _, _ in x}), 1)
        self.assertEqual(steps[-1].expected_fills[0]["id"], "".join(ids[6][0]))
        fills = SimBroker().fills(rest, df, instrument="X")
        rec = reconcile(rest, df, fills, instrument="X")
        self.assertEqual((rec.outcomes["full"], len(rec.orders), rec.gap.total["gap"]), (1, 1, 0.0))

    def test_a_flat_by_close_after_a_row_without_prices(self):
        """Listed at the row without prices and filled at the next open: one order, sent once."""
        rules = AccountRules(calendar=gaps.NY, daily_loss=DailyLoss(1e6),
                                                flat_by="15:30")
        s = gaps.program(rules)
        times = gaps.day("2024-03-11").append(gaps.day("2024-03-12"))
        df = gaps.frame(times, sig={3: 1})
        blank = [i for i, t in enumerate(times) if t.strftime("%d %H:%M") in ("11 14:30", "11 15:00", "11 15:30")]
        df.iloc[blank, :4] = NAN
        live = s.live()
        steps = [quiet(live.update, **r) for r in gaps.rows_of(df)]
        listed = [(i, o) for i, x in enumerate(steps) for o in x.intents if o["reason"] == "flat_time"]
        filled = [(i, f) for i, x in enumerate(steps) for f in x.expected_fills if f["kind"] == "flat_time"]
        self.assertEqual((len(filled), filled[0][0]), (1, listed[-1][0] + 1))
        self.assertEqual(filled[0][1]["id"], listed[-1][1]["id"])
        self.assertEqual(len({o["id"].partition(".")[0] for _, o in listed}), 1)
        rec = quiet(reconcile, s, df, SimBroker().fills(s, df))
        row = rec.orders[rec.orders["reason"] == "flat_time"].iloc[0]
        self.assertEqual((row["status"], row["kind"], row["a"], rec.gap.total["gap"]), ("full", "market", 0.0, 0.0))


class Reconciled(unittest.TestCase):
    def test_a_broker_that_fills_like_the_model(self):
        """No error and no gap, exactly; with an exit that no column shows, refused with the reason."""
        n = collections.Counter()
        for seed in range(60):
            with self.subTest(seed=seed):
                s, df = program_and_bars(seed)
                try:
                    fills = quiet(SimBroker().fills, s, df)
                except ValueError as e:
                    self.assertRegex(str(e), "closed on the same bar, at a price that no column holds$")
                    n["refused"] += 1
                    continue
                rec = quiet(reconcile, s, df, fills)
                self.assertTrue(all(x == 0 for e in rec.gap._exact for x in e[3]))
                self.assertLessEqual(set(rec.orders["status"]), {"full", "both_missed"})
                self.assertTrue((rec.orders["err"].dropna().abs() < 1e-6).all())
                n["done"] += 1
        self.assertGreater(n["done"], 50, n)

    def test_an_exit_no_column_shows(self):
        s = after.program("limit", "ignore", stop=0.003, fill_bar=True)
        df = after.breach(1, 18000.0, after=(after.bar(18048.25, 18070, 17900, 17950), *after.Hand.END))
        with self.assertRaisesRegex(ValueError, "`acc` can't be reconciled on these bars yet: at 2024-01-03T00:00"):
            quiet(reconcile, s, df, weir.reconcile.Fills([]))
        steps = after.live_run(s, df)
        kinds = [f["kind"] for f in steps[2].expected_fills]
        self.assertEqual(kinds, ["account", "entry", "unknown"])
        ids = [f["id"] for f in steps[2].expected_fills]
        self.assertEqual([x is None for x in ids], [False, False, True])

    def test_an_account_close_then_an_entry(self):
        """In time order, so that each has its own order's id and price."""
        s = after.program()
        df = after.breach(1, after=(after.bar(18048.25), *after.Hand.END))
        live = after.live_run(s, df)
        want = expected(s, df)
        for t, step in zip(df.index, live):
            self.assertEqual([f["id"] for f in step.expected_fills], want.get((micros(t), "acc"), ([], []))[1])
        rec = quiet(reconcile, s, df, quiet(SimBroker(0.5).fills, s, df))
        self.assertEqual(rec.orders["status"].tolist(), ["full", "full", "both_missed", "full", "full"])  # a level never hit
        self.assertTrue(np.allclose(rec.orders["a"].dropna(), 0.5))

    def test_a_splits_log(self):
        """``live.log`` as it is: the times in its index, a column of the splits each row applied."""
        @strategy(size=units(100), splits=True)
        def held(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=weir.where(close > weir.lag(close, 1), 1.0, 0.0), exit=close < weir.lag(close, 1))

        rng = np.random.default_rng(3)
        n = 60
        p = 100.0 + np.cumsum(rng.integers(-1, 2, n)).astype(float)
        p[30:] /= 2.0
        times = pd.date_range("2026-01-05", periods=n, freq="1D", tz="UTC")
        for index in (times, [int(t.value // 1000) for t in times]):  # as a time was given
            live = held.live()
            for i, t in enumerate(index):
                quiet(live.update, open=p[i], high=p[i], low=p[i], close=p[i], t=t, _split=2.0 if i == 30 else 1.0)
            self.assertIn("_split_of", live.log.columns)
            rec = quiet(reconcile, held, live.log, quiet(SimBroker().fills, held, live.log))
            self.assertGreater(len(rec.orders), 10)
            self.assertTrue(all(x == 0 for e in rec.gap._exact for x in e[3]))
            self.assertEqual(rec.positions.index[0][0], times[0])


if __name__ == "__main__":
    unittest.main()
