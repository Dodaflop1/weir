"""`weir.research.stats` on an account whose equity reaches zero or below (LUC-69).

Returns are meaningless once equity is at or below zero (from -$10,000 to
-$20,000 would read as +100%), so the account is ruined at the first such bar:
its return there is -100%, nothing after it counts, the max drawdown is -100%,
and `ruined` names the bar. `return_pct` stays the true final equity.
"""

import math
import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import Costs, Orders, Price, notional, strategy  # noqa: E402
from weir.diagnostics import WeirWarning  # noqa: E402
from weir.research import stats  # noqa: E402

PERIODS = 252


def sharpe_of(returns):
    """The annualised Sharpe ratio of these per-period returns, as stats() computes it."""
    r = pd.Series(returns, dtype=float)
    return r.mean() / r.std(ddof=1) * math.sqrt(PERIODS)


def quiet_stats(*args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        return stats(*args, **kw)


def stats_before_luc69(equity, trade_pnl, capital, periods=252, freq="B"):
    """stats() as it was before LUC-69 (main at 0.4.0), for accounts that stay positive: the reference for
    "unchanged, bit for bit", and the planted bug (`pct_change` on equity at or below zero)."""
    eq = pd.Series(equity).astype(float)
    pnl = np.asarray(trade_pnl, dtype=np.float64)

    def sharpe(e):
        if isinstance(e.index, pd.DatetimeIndex) and freq:
            e = e.resample(freq).last()
        e = e.ffill().dropna()
        r = e.pct_change().dropna()
        r = r[np.isfinite(r)]
        sd = r.std(ddof=1) if len(r) > 1 else 0.0
        sr = r.mean() / sd if sd > 0 else math.nan
        se = math.sqrt((1 + 0.5 * sr ** 2) / max(1, len(r)))
        return sr * math.sqrt(periods), se * math.sqrt(periods), e

    sr, se, sampled = sharpe(eq)
    valid = eq.dropna()
    final = valid.iloc[-1] if len(valid) else math.nan
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    mid = len(eq) // 2
    if isinstance(eq.index, pd.DatetimeIndex) and len(eq):
        cut = eq.index[0] + (eq.index[-1] - eq.index[0]) / 2
        first, second = eq[eq.index < cut], eq[eq.index >= cut]
    else:
        first, second = eq.iloc[:mid], eq.iloc[mid:]
    return {
        "sharpe": float(sr), "sharpe_lo": float(sr - 1.96 * se), "sharpe_hi": float(sr + 1.96 * se),
        "return_pct": float((final / capital - 1) * 100),
        "max_drawdown_pct": float((sampled / sampled.cummax() - 1).min() * 100) if len(sampled) else math.nan,
        "trades": int(len(pnl)), "win_rate_pct": float(len(wins) / max(1, len(pnl)) * 100),
        "profit_factor": float(wins.sum() / abs(losses.sum())) if losses.sum() else math.inf,
        "halves": (float(sharpe(first)[0]), float(sharpe(second)[0])),
    }


class HandCases(unittest.TestCase):
    def test_crosses_zero_mid_sample(self):
        # 10,000 -> 12,000 -> 6,000 -> -5,000 -> -20,000: ruined at bar 3
        eq = [10_000.0, 12_000.0, 6_000.0, -5_000.0, -20_000.0]
        s = quiet_stats(eq, [], 10_000.0, freq=None)
        self.assertEqual(s["ruined"], 3)
        self.assertAlmostEqual(s["sharpe"], sharpe_of([0.2, -0.5, -1.0]), places=9)
        self.assertEqual(s["max_drawdown_pct"], -100.0)
        self.assertEqual(s["return_pct"], -300.0)          # the true final equity

    def test_the_planted_bug_reads_the_loss_as_a_gain(self):
        # pct_change on equity below zero: -5,000 -> -20,000 is +300%, and the Sharpe comes out positive
        eq = [10_000.0, 12_000.0, 6_000.0, -5_000.0, -20_000.0]
        bug = stats_before_luc69(eq, [], 10_000.0, freq=None)
        self.assertGreater(bug["sharpe"], 0)
        self.assertLess(bug["max_drawdown_pct"], -100.0)
        fixed = quiet_stats(eq, [], 10_000.0, freq=None)
        self.assertLess(fixed["sharpe"], 0)
        self.assertNotEqual(bug["sharpe"], fixed["sharpe"])

    def test_touches_exactly_zero(self):
        eq = [10_000.0, 11_000.0, 0.0, 5_000.0, 9_000.0]
        s = quiet_stats(eq, [], 10_000.0, freq=None)
        self.assertEqual(s["ruined"], 2)
        self.assertAlmostEqual(s["sharpe"], sharpe_of([0.1, -1.0]), places=9)
        self.assertEqual(s["max_drawdown_pct"], -100.0)

    def test_recovering_above_zero_still_counts_as_ruined(self):
        never = [10_000.0, 8_000.0, -1_000.0, -3_000.0, -2_000.0, -4_000.0]
        back = [10_000.0, 8_000.0, -1_000.0, 50_000.0, 90_000.0, 120_000.0]
        a, b = quiet_stats(never, [], 10_000.0, freq=None), quiet_stats(back, [], 10_000.0, freq=None)
        self.assertEqual(a["ruined"], b["ruined"])
        for key in ("sharpe", "sharpe_lo", "sharpe_hi", "max_drawdown_pct", "halves"):
            np.testing.assert_equal(a[key], b[key], key)
        self.assertEqual((a["return_pct"], b["return_pct"]), (-140.0, 1100.0))

    def test_ruin_in_the_first_half(self):
        eq = [10_000.0, 9_000.0, 7_000.0, -1.0, 4_000.0, 5_000.0, 6_000.0, 7_000.0]
        s = quiet_stats(eq, [], 10_000.0, freq=None)
        self.assertEqual(s["ruined"], 3)
        self.assertAlmostEqual(s["halves"][0], sharpe_of([9_000 / 10_000 - 1, 7_000 / 9_000 - 1, -1.0]), places=9)
        self.assertTrue(math.isnan(s["halves"][1]))         # the second half starts after the ruin

    def test_ruin_in_the_second_half(self):
        # the halves are bars 0-3 and 4-7; neither counts the return across the split (as before LUC-69)
        eq = [10_000.0, 11_000.0, 12_000.0, 13_000.0, 12_500.0, 9_000.0, -500.0, 100.0]
        s = quiet_stats(eq, [], 10_000.0, freq=None)
        self.assertEqual(s["ruined"], 6)
        self.assertAlmostEqual(s["halves"][0], sharpe_of([0.1, 12 / 11 - 1, 13 / 12 - 1]), places=9)
        self.assertAlmostEqual(s["halves"][1], sharpe_of([9_000 / 12_500 - 1, -1.0]), places=9)

    def test_dated_equity(self):
        idx = pd.date_range("2024-01-01", periods=6, freq="D")
        eq = pd.Series([10_000.0, 10_500.0, 4_000.0, -2_000.0, -8_000.0, 1_000.0], index=idx)
        s = quiet_stats(eq, [], 10_000.0, periods=365, freq="D")
        self.assertEqual(s["ruined"], idx[3])
        r = pd.Series([0.05, 4_000 / 10_500 - 1, -1.0])
        self.assertAlmostEqual(s["sharpe"], r.mean() / r.std(ddof=1) * math.sqrt(365), places=9)
        self.assertEqual(s["max_drawdown_pct"], -100.0)

    def test_dated_halves_count_only_up_to_the_ruin(self):
        # the halves are days 0-3 and 4-7; the ruin is day 6, and day 7's recovery must not count
        idx = pd.date_range("2024-01-01", periods=8, freq="D")
        eq = pd.Series([10_000.0, 10_500.0, 11_000.0, 10_800.0, 11_500.0, 9_000.0, -2_000.0, 50_000.0], index=idx)
        s = quiet_stats(eq, [], 10_000.0, periods=365, freq="D")
        self.assertEqual(s["ruined"], idx[6])
        first = pd.Series([0.05, 11_000 / 10_500 - 1, 10_800 / 11_000 - 1])
        second = pd.Series([9_000 / 11_500 - 1, -1.0])
        self.assertAlmostEqual(s["halves"][0], first.mean() / first.std(ddof=1) * math.sqrt(365), places=9)
        self.assertAlmostEqual(s["halves"][1], second.mean() / second.std(ddof=1) * math.sqrt(365), places=9)

    def test_a_ruin_alone_in_the_second_half_joins_the_first(self):
        # the ruin is the first bar of the second half: alone it is no return, so the first half shows it
        eq = [10_000.0 + 100 * i for i in range(8)] + [-5.0] + [100.0] * 7
        s = quiet_stats(eq, [], 10_000.0, freq=None)
        self.assertEqual(s["ruined"], 8)
        self.assertLess(s["halves"][0], 0)
        self.assertEqual(s["halves"][0], s["sharpe"])          # the first half is everything up to the ruin
        self.assertTrue(math.isnan(s["halves"][1]))
        # the same with dated, intraday equity resampled to days: the ruin's day is the second half's only day
        idx = pd.date_range("2024-01-01", periods=16, freq="12h")
        d = quiet_stats(pd.Series(eq, index=idx), [], 10_000.0, periods=365, freq="D")
        self.assertLess(d["halves"][0], 0)
        self.assertTrue(math.isnan(d["halves"][1]))

    def test_a_ruin_on_the_first_bar(self):
        # no return before the ruin: no Sharpe ratio (it needs two returns), but the ruin and drawdown show
        s = quiet_stats([-1.0, 5.0, 6.0], [], 10_000.0, freq=None)
        self.assertEqual(s["ruined"], 0)
        self.assertTrue(math.isnan(s["sharpe"]))
        self.assertEqual(s["max_drawdown_pct"], -100.0)
        self.assertEqual(s["return_pct"], 6.0 / 10_000 * 100 - 100)

    def test_warns_w0910_once_ruined_only(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            stats([10_000.0, -1.0, 5.0], [], 10_000.0, freq=None)
            stats([10_000.0, 1.0, 5.0], [], 10_000.0, freq=None)
        codes = [str(x.message)[:5] for x in w if issubclass(x.category, WeirWarning)]
        self.assertEqual(codes, ["W0910"])
        self.assertEqual(w[0].filename, __file__)               # the warning points at the caller
        self.assertNotIn("no explanation", weir.explain_error("W0910"))

    def test_an_account_that_stays_positive_is_unchanged_bit_for_bit(self):
        rng = np.random.default_rng(0)
        for k in range(40):
            n = int(rng.integers(5, 400))
            eq = 10_000.0 * np.cumprod(1 + rng.integers(-60, 61, n) / 1024)   # exact steps, always positive
            pnl = rng.integers(-500, 501, int(rng.integers(0, 30))).astype(float)
            dated = pd.Series(eq, index=pd.date_range("2021-01-01", periods=n, freq="h"))
            for e, freq in ((eq, None), (pd.Series(eq), "B"), (dated, "D"), (dated, None)):
                with warnings.catch_warnings():
                    warnings.simplefilter("error", WeirWarning)
                    new = stats(e, pnl, 10_000.0, freq=freq)
                old = stats_before_luc69(e, pnl, 10_000.0, freq=freq)
                self.assertIsNone(new.pop("ruined"))
                self.assertEqual(repr(new), repr(old), (k, freq))


class TradingViewStudy(unittest.TestCase):
    """The TradingView case study keeps its own stats() and halves() (tests/test_orders.py checks Result.stats()
    against them), so they carry the same ruin guard. Every account in that study stays above zero."""

    def test_its_stats_count_a_ruin_like_weir(self):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "case-studies", "tradingview-strategies"))
        import strategies as tv
        idx = pd.date_range("2024-01-01", periods=10, freq="D")
        eq = pd.Series([10_000.0, 10_500.0, 11_000.0, 10_800.0, 11_500.0, 11_200.0, 9_000.0, -2_000.0, 50_000.0,
                        60_000.0], index=idx)
        mine = tv.stats(eq, np.array([]), 10_000.0, periods=365, freq="D")
        weirs = quiet_stats(eq, [], 10_000.0, periods=365, freq="D")
        self.assertAlmostEqual(mine["sharpe"], weirs["sharpe"], places=12)
        self.assertEqual(mine["dd"], -100.0)
        self.assertEqual(mine["ret"], weirs["return_pct"])
        h = tv.halves(eq, np.array([]), 10_000.0, periods=365, freq="D")
        self.assertAlmostEqual(h[0], weirs["halves"][0], places=12)
        self.assertAlmostEqual(h[1], weirs["halves"][1], places=9)
        # an account that stays positive: the equity is used unchanged
        ok = eq.clip(lower=1.0)
        self.assertIs(tv.counted(ok)[0], ok)


class Strategies(unittest.TestCase):
    def test_a_short_with_no_stop_ruins_the_account(self):
        # a fixed $10,000 short on a price that triples: the account goes below zero
        close = np.r_[np.full(5, 10.0), np.linspace(10.0, 30.0, 40)]
        df = pd.DataFrame({"open": close, "high": close, "low": close, "close": close},
                          index=pd.date_range("2024-01-01", periods=len(close), freq="D"))

        @strategy(size=notional(10_000), costs=Costs(), capital=10_000)
        def short_once(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=-1.0)

        res = short_once.backtest(df)
        eq = res.equity
        self.assertLess(eq.iloc[-1], 0)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            s = res.stats(periods=365, freq="D")
        self.assertEqual(s["ruined"], eq.index[np.flatnonzero(eq.to_numpy() <= 0)[0]])
        self.assertLess(s["sharpe"], 0)
        self.assertEqual(s["max_drawdown_pct"], -100.0)
        self.assertEqual(s["return_pct"], (eq.iloc[-1] / 10_000 - 1) * 100)
        ruin = [x for x in w if "W0910" in str(x.message)]
        self.assertEqual(len(ruin), 1)
        self.assertEqual(ruin[0].filename, __file__)            # at res.stats(), not inside weir


if __name__ == "__main__":
    unittest.main()
