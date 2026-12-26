"""Three reports that were wrong while the account was right.

- ``res.evaluation``: a pass on a day whose last bar is missing was dated a day late, with the next bar's balance.
- ``res.costs()``: with ``capacity=`` and splits, it stopped with "this is a bug in Weir" when the split's bar had an open
  and a close but no high or low.
- ``SweepResult.walk_forward``: a switch from or to an account that was ruined and rose above 0 again was charged for the
  units its broker still showed. ``stats()`` and the returns matrix count such an account as gone for good.
"""

import datetime as dt
import math
import os
import sys
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import sweep_factories as F  # noqa: E402
from test_flat_by_missing_rows import NY, day  # noqa: E402
from test_sweep_composition import ORDER, RATE, UNIT, ForcedPicks, hand_equity, run  # noqa: E402
from test_trades_after_account_close import ENGINES, quiet  # noqa: E402
from weir import (Bool, Capacity, Costs, Margin, Orders, Price, Ratio, Volume, contracts, from_entry,  # noqa: E402
                  units)
from weir.account_rules import AccountRules  # noqa: E402
from weir.orders import Strategy  # noqa: E402

nan = math.nan


# --- 1. the evaluation's pass --------------------------------------------------------------------------------------
def evaluated(rules, n=1.0, costs=None, bar="30min"):
    def fn(open: Price, high: Price, low: Price, close: Price, sig: Ratio, ex: Bool) -> Orders:
        return Orders(entry=sig, exit=ex)
    return Strategy(fn, "pass", size=contracts(n), capital=10_000.0, bar=bar, account_rules=rules, costs=costs or Costs())


def bars(times, prices, sig, ex):
    df = pd.DataFrame({k: np.asarray(prices, dtype=float) for k in ("open", "high", "low", "close")}, index=times)
    df["sig"], df["ex"] = 0.0, False
    df.iloc[list(sig), 4] = 1.0
    df.iloc[list(ex), 5] = True
    return df


class Pass(unittest.TestCase):
    TIMES = day("2024-01-02", last="15:00").append(day("2024-01-03"))  # 15:30 is missing; row 12 is the next day's first

    def both(self, s, df):
        return [quiet(s.backtest, df, engine=e) for e in ENGINES]

    def test_the_reported_case(self):
        """100 made on 2 January. The entry asked for at that day's last close opens on 3 January and pays 5."""
        p = np.r_[np.full(4, 100.0), np.full(21, 200.0)]
        for on_pass in ("stop", "continue"):
            s = evaluated(AccountRules(calendar=NY, target=90, on_pass=on_pass), costs=Costs(commission_per_order=5.0))
            for res in self.both(s, bars(self.TIMES, p, [1, 11], [5])):
                e = res.evaluation
                self.assertEqual((e.verdict, e.day, e.date, e.equity), ("passed", 1, dt.date(2024, 1, 2), 10_090.0))
                self.assertEqual(e.bar, self.TIMES[12])  # the bar that showed it
                self.assertEqual(str(e), "passed on day 1 (2024-01-02, profit target): balance 10,090.00 at the day's close")
                self.assertEqual(e.days["state"].tolist()[0], "passed" if on_pass == "stop" else "active")
                self.assertEqual(e.days["end_balance"].iloc[0], 10_090.0)
                self.assertEqual(res.bars["eval_day"].iloc[12], 2.0)  # live, that bar is the next day's

    def test_rows_without_prices(self):
        times = day("2024-01-02").append(day("2024-01-03"))
        p = np.r_[np.full(4, 100.0), np.full(22, 200.0)]
        p[12:15] = nan
        for res in self.both(evaluated(AccountRules(calendar=NY, target=90)), bars(times, p, [1], [5])):
            self.assertEqual((res.evaluation.day, res.evaluation.date), (1, dt.date(2024, 1, 2)))

    def test_a_day_closed_by_its_own_bar(self):
        times = day("2024-01-02").append(day("2024-01-03"))
        p = np.r_[np.full(4, 100.0), np.full(22, 200.0)]
        for res in self.both(evaluated(AccountRules(calendar=NY, target=90)), bars(times, p, [1], [5])):
            self.assertEqual((res.evaluation.day, res.evaluation.bar), (1, times[12]))

    def test_random_days_against_a_slow_reading(self):
        """Every kind of day: closed by its own bar, late, or of one bar only. The slow reading walks the days and asks
        at each day's end what the design asks."""
        late = one = passed = 0
        for seed in range(400):
            r = np.random.default_rng(seed)
            times = []
            for d in pd.bdate_range("2024-01-02", periods=8):
                rows = list(day(f"{d:%Y-%m-%d}"))
                kind = int(r.integers(0, 4))
                times += {0: rows, 1: rows[:int(r.integers(2, 12))], 2: rows[-1:], 3: rows[:1]}[kind]
            T = len(times)
            p = 100.0 + np.cumsum(r.integers(-3, 5, T))
            p[r.random(T) < 0.05] = nan
            sig, ex = np.flatnonzero(r.random(T) < 0.3), np.flatnonzero(r.random(T) < 0.3)
            target, days, share = float(r.integers(3, 25)), int(r.integers(0, 3)), [None, 0.7][int(r.integers(0, 2))]
            s = evaluated(AccountRules(calendar=NY, target=target, min_days=days, max_day_share=share,
                                    on_pass=["stop", "continue"][seed % 2]), costs=Costs(commission_per_order=0.5))
            df = bars(pd.DatetimeIndex(times), p, sig, ex)
            res = quiet(s.backtest, df, engine=ENGINES[seed % len(ENGINES)])
            want = self.slow(res, target, days, share)
            e = res.evaluation
            got = (e.date, e.day, e.equity) if e.verdict == "passed" else None
            self.assertEqual(got, want and want[:3], seed)
            if want:
                passed, late, one = passed + 1, late + want[3], one + want[4]
            # the same without the bars' times in the index
            flat = res.bars.reset_index(drop=True)
            from weir.account_rules import EvaluationReport
            blind = EvaluationReport(flat, s, s._account_params)
            self.assertEqual((blind.day, blind.equity), (e.day, e.equity), seed)
        self.assertGreater(min(passed - late, late, one), 10)

    def slow(self, res, target, min_days, share):
        b = res.bars[res.bars["equity"].notna()]
        start, best, traded, prev = 10_000.0, -math.inf, 0, 10_000.0
        dates = [t.date() for t in b.index]
        for n, d in enumerate(dict.fromkeys(dates)):
            rows = b[[x == d for x in dates]]
            last = rows.iloc[-1]
            best = max(best, last["equity"] - prev)
            traded += bool(rows["entry_price"].notna().any() or rows["exit_price"].notna().any())
            profit = last["cash"] - start
            on_time = f"{rows.index[-1]:%H:%M}" == "15:30"
            over = on_time or d != dates[-1]
            if over and last["position"] == 0 and profit >= target and traded >= min_days and (
                    share is None or best <= share * profit):
                return d, n + 1, last["cash"], not on_time, len(rows) == 1
            prev = last["equity"]
        return None


# --- 2. costs() over a split's bar without a high or low ------------------------------------------------------------
class SplitCosts(unittest.TestCase):
    def program(self, kind=0):
        def fn(open: Price, high: Price, low: Price, close: Price, volume: Volume, sig: Ratio, ex: Bool) -> Orders:
            return Orders(entry=sig, exit=ex, when_in_position="reverse" if kind else "ignore",
                          stop=from_entry(-0.05) if kind == 2 else None)
        kw = {"margin": Margin(0.5, 0.3, 0.5)} if kind == 2 else {}
        return Strategy(fn, "cut", size=units(100), capital=100_000.0, splits=True, bar="1h",
                        capacity=Capacity(0.5, impact=0.1), costs=Costs(commission_per_unit=0.01, slippage=0.02), **kw)

    def test_the_reported_case(self):
        n = 8
        p = np.r_[np.full(3, 100.0), np.full(n - 3, 50.0)]
        df = pd.DataFrame({k: p for k in ("open", "high", "low", "close")}, index=pd.date_range("2024-01-02", periods=n, tz="UTC"))
        df["volume"], df["sig"], df["ex"], df["_split"] = 1000.0, 0.0, False, 1.0
        df.iloc[2, 5] = 1.0
        df.iloc[3, [1, 2]] = nan                      # the split's bar: an open and a close, no high or low
        df.iloc[3, 7] = 2.0
        for e in ENGINES:
            res = quiet(self.program().backtest, df, engine=e)
            self.assertEqual(res.bars["entry_price"].first_valid_index(), df.index[4])
            c = res.costs()
            self.assertAlmostEqual(c["impact"].iloc[0], np.nansum(res.bars["impact"]), 12)

    def test_random_gaps(self):
        """Any of the four prices missing on any bar, splits included. The impacts sum to the broker's; and a live
        warmup in two parts gives the whole run's."""
        seen = 0
        for seed in range(120):
            r = np.random.default_rng(seed)
            s, T = self.program(seed % 3), 60
            split = np.where(r.random(T) < 0.12, r.choice([2.0, 0.5, 3.0], T), 1.0)
            level = 100.0 / np.cumprod(split) * (1 + np.cumsum(r.normal(0.0, 0.004, T)))
            o, c = level * (1 + r.normal(0.0, 0.002, T)), level
            df = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.002, "low": np.minimum(o, c) * 0.998, "close": c},
                              index=pd.date_range("2024-01-02", periods=T, freq="1h", tz="UTC"))
            for k in df.columns:
                df.loc[r.random(T) < 0.08, k] = nan
            df["volume"] = r.choice([50.0, 150.0, 1000.0], T)
            df["sig"] = np.where(r.random(T) < 0.4, r.choice([1.0, -1.0], T), 0.0)
            df["ex"], df["_split"] = r.random(T) < 0.1, split
            res = quiet(s.backtest, df, engine=ENGINES[seed % len(ENGINES)])
            with self.subTest(seed=seed):
                costs = res.costs()
                self.assertAlmostEqual(costs["impact"].sum(), np.nansum(res.bars["impact"]), 8)
                live = s.live(engine=ENGINES[-1])
                k = int(r.integers(5, T - 5))
                quiet(live.warmup, df.iloc[:k])
                part = quiet(live.warmup, df.iloc[k:]).costs()
                mine = costs[(costs["entry_bar"] >= k)]
                np.testing.assert_allclose(part["impact"], mine["impact"], atol=1e-9)
            seen += int((np.isnan(df["high"]) & (split != 1.0) & df["open"].notna() & df["close"].notna()).sum())
        self.assertGreater(seen, 20)


# --- 3. a switch and a ruined account that came back -----------------------------------------------------------------
class Comeback(unittest.TestCase):
    """A short of 20 on an account of 150: the price jumps from 101 to 130 and falls back, so its equity goes far below
    0 and rises above it again, while its broker still shows the 20."""

    def test_a_ruined_account_that_rose_again_holds_nothing(self):
        data = F.hand_data()
        close = np.where((np.arange(60) >= 5) & (np.arange(60) < 10), 130.0, np.minimum(data["close"].to_numpy(), 101.0))
        data = data.assign(open=np.r_[100.0, 100.5, close[1:-1]], close=close, high=140.0, low=90.0)
        settings = [{"side": 1.0, "n": 2.0}, {"side": -1.0, "n": 20.0, "capital": 150.0}]
        for engine in ENGINES:
            sw = run(F.hold_factory, data, settings=settings, workers=1, periods=365, freq="D", engine=engine)
            gone = sw.result(1)
            self.assertLess(gone.equity.iloc[5], 0.0)
            self.assertGreater(gone.equity.iloc[25], 0.0)
            self.assertEqual(gone.bars["position"].iloc[25], -20.0)
            self.assertEqual(sw.returns[1].iloc[6:].abs().sum(), 0.0)      # the returns matrix: gone for good
            w = sw.walk_forward(train=25, test=10, select=ForcedPicks([1, 0, 1], 25, 10))["windows"]
            for k, way in ((1, 1.0), (2, -1.0)):  # from it: buy the 2 on their own account; to it: sell them
                b = data.index.get_loc(w.at[k, "test_start"]) - 1
                equity, _ = hand_equity(settings[0], close, b)
                want = (2 * (close[b] + way * 0.07) * RATE + 2 * UNIT + ORDER + 2 * 0.07) / equity
                self.assertAlmostEqual(w.at[k, "switch_cost"], want, delta=1e-15)
                self.assertEqual(w.at[k, "switch_orders"], 1)


if __name__ == "__main__":
    unittest.main()
