"""Results against a benchmark (design 0025, phase 1): `stats(benchmark=, rf=)`, `by_year`, `by_month`.

Hand-computed values first (§6.1), then identities (§6.2), alignment and ruin (§6.3), and both engines and
live (§6.5). The planted bugs of §6.4 are listed in the pull request, each with the test here that fails.
"""

import math
import os
import sys
import types
import unittest
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import (Costs, Orders, Price, Returns, Weights, ema, isnan, lag, notional, percent_of_equity,  # noqa: E402
                  portfolio, strategy, units, where)
from weir import relative  # noqa: E402
from weir.diagnostics import WeirWarning  # noqa: E402
from weir.research import stats  # noqa: E402

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
RELATIVE = ["beta", "beta_lo", "beta_hi", "alpha_pct", "alpha_pct_lo", "alpha_pct_hi", "correlation",
            "active_return_pct", "tracking_error_pct", "information_ratio", "information_ratio_lo",
            "information_ratio_hi", "up_capture_pct", "down_capture_pct", "benchmark_sharpe", "benchmark_sharpe_lo",
            "benchmark_sharpe_hi", "benchmark_return_pct", "benchmark_max_drawdown_pct", "benchmark_periods",
            "benchmark_first", "benchmark_last", "benchmark_name"]
MEASURES = RELATIVE[:14]


class Account(relative.Tables):
    """The least a result gives: ``equity``, ``trades`` with ``exit_time``, ``capital``, ``stats()``."""

    def __init__(self, equity, capital=10_000.0, exits=()):
        self.equity, self.capital = equity, capital
        tz = equity.index.tz if isinstance(equity.index, pd.DatetimeIndex) else None
        self.trades = pd.DataFrame({"exit_time": pd.DatetimeIndex(exits, tz=tz), "pnl": np.zeros(len(exits))})
        self.strategy = types.SimpleNamespace(name="account")

    def stats(self, periods=252, freq="B", benchmark=None, rf=0.0):
        base = stats(self.equity, self.trades["pnl"].to_numpy(), self.capital, periods=periods, freq=freq)
        return relative.extend(base, self.equity, benchmark, periods, freq, rf)


def against(equity, benchmark, *, capital=10_000.0, **kw):
    """``stats(benchmark=)`` of an account with this equity, warnings recorded: (dict, [codes])."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = Account(equity, capital).stats(benchmark=benchmark, **kw)
    return out, [str(x.message)[:5] for x in w if issubclass(x.category, WeirWarning)]


def caught(fn, *args, **kw):
    """(fn's result, the messages of the WeirWarnings it raised)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn(*args, **kw)
    return out, [str(x.message) for x in w if issubclass(x.category, WeirWarning)]


def compound(start, returns, index):
    return pd.Series(start * np.r_[1.0, np.cumprod(1.0 + np.asarray(returns))], index=index)


def assert_rel(test, got, want, rel=1e-12):
    for k, v in want.items():
        test.assertTrue(math.isclose(got[k], v, rel_tol=rel, abs_tol=1e-12), f"{k}: {got[k]!r} != {v!r}")


def same(a, b) -> bool:
    """Bit for bit, NaN equal to NaN."""
    return repr(a) == repr(b)


# --- §6.1 the hand case ------------------------------------------------------------------------------------
RB = np.array([2, -1, 3, 1, -2, 4]) / 100
RP = np.array([3, -2, 4, 0, -1, 5]) / 100
DAYS = pd.bdate_range("2024-01-01", periods=7)
HAND = {  # worked in fractions.Fraction (design 0025 §9.1) and written here as literals
    "beta": 1.1739130434782608, "beta_lo": 0.7716209339373631, "beta_hi": 1.576205153019159,
    "alpha_pct": 32.869565217391305, "alpha_pct_lo": -211.98062868042004, "alpha_pct_hi": 277.71975911520263,
    "correlation": 0.9439504386311461, "active_return_pct": 84.0, "tracking_error_pct": 16.39512122553536,
    "information_ratio": 5.1234753829798, "information_ratio_lo": -7.9053657013223635,
    "information_ratio_hi": 18.152316467281963, "up_capture_pct": 119.60630421942781, "down_capture_pct": 100.0,
}


class HandCase(unittest.TestCase):
    def setUp(self):
        self.bench = compound(100.0, RB, DAYS).rename("index")
        self.equity = compound(10_000.0, RP, DAYS)

    def test_every_statistic(self):
        s, codes = against(self.equity, self.bench)
        self.assertEqual(codes, [])
        assert_rel(self, s, HAND)
        self.assertAlmostEqual(self.bench.iloc[-1], 107.0664442848, places=10)
        self.assertAlmostEqual(self.equity.iloc[-1], 10_912.42152, places=8)
        self.assertEqual(s["benchmark_periods"], 6)
        self.assertEqual((s["benchmark_first"], s["benchmark_last"]), (DAYS[0], DAYS[-1]))
        self.assertEqual(s["benchmark_name"], "index")
        self.assertTrue(math.isclose(s["benchmark_return_pct"], 7.06644428480, rel_tol=1e-12))
        self.assertTrue(math.isclose(s["benchmark_max_drawdown_pct"], -2.0, rel_tol=1e-12))
        own = stats(self.bench, [], 100.0, freq="B")
        for k in ("sharpe", "sharpe_lo", "sharpe_hi"):
            self.assertTrue(math.isclose(s["benchmark_" + k], own[k], rel_tol=1e-12))

    def test_keys_follow_todays_in_order(self):
        s, _ = against(self.equity, self.bench)
        today = stats(self.equity, [], 10_000.0)
        self.assertEqual(list(s), list(today) + RELATIVE)
        self.assertTrue(same({k: s[k] for k in today}, today))

    def test_the_arrays_alone(self):
        # the statistics on the returns themselves, without compounding: the same literals
        assert_rel(self, relative.measures(RP, RB, np.zeros(6), 252), HAND)


# --- the year and month tables (§3.3) ----------------------------------------------------------------------
# pandas 2.2 renamed the period-end frequencies ("Q" to "QE", ...); each version is given its own name for them
QE, ME, BME = ("QE", "ME", "BME") if tuple(map(int, pd.__version__.split(".")[:2])) >= (2, 2) else ("Q", "M", "BM")
QUARTERS = pd.date_range("2021-03-31", periods=16, freq=QE)
# 2021 opens at capital (10,000), not at its first value; 2023 opens underwater (16,000 was 2022's peak);
# the account is ruined in 2024's second quarter and recovers on paper afterwards
YEARLY = [11_000, 12_000, 9_000, 10_000, 8_000, 9_000, 16_000, 15_000, 14_000, 12_000, 13_500, 16_000,
          12_000, -3_000, 5_000, 8_000]
EXITS = ["2021-05-01", "2022-07-01", "2022-08-01", "2024-03-01", "2024-09-01"]


def sharpe_row(path, periods):
    r = np.diff(path) / np.asarray(path[:-1])
    sr = r.mean() / r.std(ddof=1)
    se = math.sqrt((1 + sr * sr / 2) / len(r))
    return [sr * math.sqrt(periods), (sr - 1.96 * se) * math.sqrt(periods), (sr + 1.96 * se) * math.sqrt(periods)]


class YearTable(unittest.TestCase):
    def table(self, values=YEARLY, index=QUARTERS, exits=EXITS):
        acct = Account(pd.Series(values, index=index, dtype=float), 10_000.0, exits)
        return caught(acct.by_year, periods=4, freq=QE)

    def test_by_hand(self):
        t, msgs = self.table()
        self.assertEqual(msgs, [])                                           # the -100% row shows the ruin
        self.assertEqual(list(t.index), [2021, 2022, 2023, 2024])        # nothing after the ruin's year
        self.assertEqual(t.index.name, "year")
        np.testing.assert_allclose(t["return_pct"], [0.0, 50.0, (16_000 / 15_000 - 1) * 100, -100.0], rtol=1e-12)
        # within the year, from its opening value: 2023 opens below 2022's peak and shows only its own drop
        np.testing.assert_allclose(t["max_drawdown_pct"], [-25.0, -20.0, -20.0, -100.0], rtol=1e-12)
        self.assertEqual(list(t["trades"]), [1, 2, 0, 1])                    # by exit, up to the ruin
        self.assertEqual(list(t["periods"]), [4, 4, 4, 2])
        self.assertEqual(list(t["partial"]), [False, False, False, True])
        for year, path in ((2021, [10_000, 11_000, 12_000, 9_000, 10_000]),
                           (2022, [10_000, 8_000, 9_000, 16_000, 15_000]),
                           (2024, [16_000, 12_000, 0.0])):
            np.testing.assert_allclose(t.loc[year, ["sharpe", "sharpe_lo", "sharpe_hi"]].to_numpy(dtype=float),
                                       sharpe_row(path, 4), rtol=1e-12)

    def test_a_ruined_account_does_not_compound_to_return_pct(self):
        t, _ = self.table()
        s, _ = caught(stats, pd.Series(YEARLY, index=QUARTERS, dtype=float), [], 10_000.0, periods=4, freq=QE)
        self.assertAlmostEqual(s["return_pct"], -20.0, places=12)               # the true final equity
        self.assertEqual(np.prod(1 + t["return_pct"] / 100), 0.0)               # the rows stop at -100%

    def test_years_compound_to_return_pct(self):
        values = YEARLY[:12]
        t, msgs = self.table(values, QUARTERS[:12], EXITS[:3])
        self.assertEqual(msgs, [])
        s = stats(pd.Series(values, index=QUARTERS[:12], dtype=float), [], 10_000.0, periods=4, freq=QE)
        self.assertAlmostEqual(np.prod(1 + t["return_pct"] / 100), 1 + s["return_pct"] / 100, places=12)

    def test_partial_first_and_last_years(self):
        index = pd.date_range("2021-06-30", periods=10, freq=QE)              # Q2 2021 to Q3 2023
        t, _ = self.table(YEARLY[:10], index, [])
        self.assertEqual(list(t["partial"]), [True, False, True])

    def test_months(self):
        rng = np.random.default_rng(3)
        days = pd.date_range("2022-01-01", "2023-12-31", freq="D", tz="UTC")
        eq = pd.Series(10_000 * np.cumprod(1 + rng.normal(0.0005, 0.01, len(days))), index=days)
        acct = Account(eq, 10_000.0, ["2022-02-03", "2022-02-27", "2023-07-01"])
        m, y = acct.by_month(periods=365, freq="D"), acct.by_year(periods=365, freq="D")
        self.assertEqual(m.index.names, ["year", "month"])
        self.assertEqual(m.unstack()["return_pct"].shape, (2, 12))
        self.assertEqual(int(m.loc[(2022, 2), "trades"]), 2)
        self.assertEqual(int(m["periods"].sum()), len(days))
        by_year = (1 + m["return_pct"] / 100).groupby(level="year").prod()
        np.testing.assert_allclose(by_year.to_numpy(), 1 + y["return_pct"].to_numpy() / 100, rtol=1e-12)
        self.assertAlmostEqual(np.prod(1 + m["return_pct"] / 100), eq.iloc[-1] / 10_000, places=10)
        self.assertFalse(m["partial"].any())

    def test_needs_timestamps(self):
        with self.assertRaisesRegex(TypeError, "timestamps"):
            Account(pd.Series([10_000.0, 10_100.0])).by_year()


# --- §6.2 identities -------------------------------------------------------------------------------------
class Identities(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.days = pd.bdate_range("2023-01-02", periods=300)
        self.b = compound(100.0, rng.normal(0.0004, 0.01, 299), self.days)
        self.e = compound(10_000.0, rng.normal(0.0006, 0.012, 299), self.days)
        self.dyadic = rng.integers(-40, 41, 200) / 1024          # exact sums and products

    def test_its_own_equity(self):
        s, _ = against(self.e, self.e)
        self.assertEqual((s["beta"], s["alpha_pct"], s["tracking_error_pct"]), (1.0, 0.0, 0.0))
        self.assertAlmostEqual(s["correlation"], 1.0, places=15)
        self.assertTrue(math.isnan(s["information_ratio"]))                 # zero spread
        self.assertEqual((s["up_capture_pct"], s["down_capture_pct"]), (100.0, 100.0))

    def test_twice_the_benchmark(self):
        rb = self.dyadic
        m = relative.measures(2 * rb, rb, np.zeros(len(rb)), 252)
        self.assertEqual((m["beta"], m["alpha_pct"]), (2.0, 0.0))
        self.assertAlmostEqual(m["correlation"], 1.0, places=15)

    def test_a_constant_ahead(self):
        rb, c = self.dyadic, 3 / 4096
        m = relative.measures(rb + c, rb, np.zeros(len(rb)), 252)
        self.assertEqual((m["beta"], m["alpha_pct"], m["tracking_error_pct"]), (1.0, c * 252 * 100, 0.0))
        self.assertEqual(m["active_return_pct"], c * 252 * 100)
        self.assertTrue(math.isnan(m["information_ratio"]))
        # the same through compounded equity, to rounding
        e = compound(10_000.0, self.b.pct_change().to_numpy()[1:] + c, self.days)
        s, _ = against(e, self.b)
        self.assertAlmostEqual(s["beta"], 1.0, places=12)
        self.assertAlmostEqual(s["alpha_pct"], c * 252 * 100, places=10)
        self.assertEqual(s["tracking_error_pct"], 0.0)                      # rounding is not a spread
        self.assertTrue(math.isnan(s["information_ratio"]))

    def test_scaled_or_given_as_returns(self):
        s, _ = against(self.e, self.b)
        pick = lambda d: {k: d[k] for k in MEASURES + ["benchmark_sharpe", "benchmark_return_pct"]}  # noqa: E731
        self.assertTrue(same(pick(against(self.e, self.b * 4.0)[0]), pick(s)))     # a power of two: bit for bit
        for other in (self.b * 3.7, Returns(self.b.pct_change())):
            assert_rel(self, against(self.e, other)[0], pick(s))
        self.assertEqual(against(self.e, Returns(self.b.pct_change(), name="b"))[0]["benchmark_name"], "b")

    def test_rf_moves_alpha_only(self):
        rf = 0.04
        s0, _ = against(self.e, self.b)
        s1, _ = against(self.e, self.b, rf=rf)
        self.assertAlmostEqual(s0["alpha_pct"] - s1["alpha_pct"], (1 - s0["beta"]) * rf * 100, places=10)
        for k in ("active_return_pct", "tracking_error_pct", "information_ratio", "information_ratio_lo",
                  "information_ratio_hi", "up_capture_pct", "down_capture_pct", "benchmark_sharpe"):
            self.assertEqual(s1[k], s0[k], k)
        for k in ("beta", "beta_lo", "beta_hi", "correlation"):
            self.assertAlmostEqual(s1[k], s0[k], places=12)
        # the interval follows §3.2 with the shifted mean of x = r_b - f, not a pure shift
        rp, rb = self.e.pct_change().to_numpy()[1:], self.b.pct_change().to_numpy()[1:]
        x, y = rb - rf / 252, rp - rf / 252
        n, beta = len(x), s1["beta"]
        alpha = y.mean() - beta * x.mean()
        resid = y - alpha - beta * x
        sxx = ((x - x.mean()) ** 2).sum()
        se = math.sqrt(resid @ resid / (n - 2)) * math.sqrt(1 / n + x.mean() ** 2 / sxx) * 252 * 100
        self.assertAlmostEqual(s1["alpha_pct_lo"], alpha * 25200 - 1.96 * se, places=9)
        self.assertAlmostEqual(s1["alpha_pct_hi"], alpha * 25200 + 1.96 * se, places=9)

    def test_rf_as_a_series(self):
        rates = pd.Series(0.04, index=self.days - pd.Timedelta(days=3))
        self.assertTrue(same(against(self.e, self.b, rf=rates)[0], against(self.e, self.b, rf=0.04)[0]))
        with self.assertRaisesRegex(ValueError, "no rate at or before"):
            against(self.e, self.b, rf=rates.iloc[100:])

    def test_rf_needs_a_benchmark(self):
        with self.assertRaisesRegex(ValueError, "benchmark="):
            Account(self.e).stats(rf=0.04)


# --- §6.3 alignment and ruin -----------------------------------------------------------------------------
def weekend_case(seed=1):
    """A factor moving every day; the strategy is the factor plus noise of the same size (a true beta of 1);
    the benchmark is the factor compounded, printed on weekdays only (design 0025 §9.2)."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2019-01-01", "2026-12-31", freq="D")
    f = rng.normal(0.0003, 0.01, len(days))
    e = pd.Series(10_000 * np.cumprod(1 + f + rng.normal(0, 0.01, len(days))), index=days)
    b = pd.Series(100 * np.cumprod(1 + f), index=days)
    return e, b[b.index.dayofweek < 5]


class Alignment(unittest.TestCase):
    def test_weekends_merge_into_monday(self):
        e, b = weekend_case()
        s, msgs = caught(Account(e).stats, periods=365, freq="D", benchmark=b)
        self.assertLess(abs(s["beta"] - 1.0), 0.05)
        weekends = int((e.index.dayofweek >= 5).sum())
        self.assertEqual(len(msgs), 1)
        self.assertTrue(msgs[0].startswith(f"W0941: {weekends:,} of the strategy's {len(e):,} periods have no "
                                           "benchmark print paired with them"))
        self.assertEqual(s["benchmark_periods"], len(b) - 1)
        # the bug the design rejects: the benchmark forward-filled on the strategy's days
        filled = b.reindex(e.index).ffill()
        bug = relative.measures(e.pct_change().to_numpy()[1:], filled.pct_change().to_numpy()[1:],
                                np.zeros(len(e) - 1), 365)
        self.assertLess(bug["beta"], 0.8)

    def test_the_year_table_compares_on_common_periods(self):
        e, b = weekend_case()
        t, _ = caught(Account(e).by_year, b, periods=365, freq="D")
        at = e.reindex(b.index)
        last_e, last_b = at.groupby(at.index.year).last(), b.groupby(b.index.year).last()
        open_e = np.r_[at.iloc[0], last_e.to_numpy()[:-1]]
        open_b = np.r_[b.iloc[0], last_b.to_numpy()[:-1]]
        compared, bench = (last_e.to_numpy() / open_e - 1) * 100, (last_b.to_numpy() / open_b - 1) * 100
        np.testing.assert_allclose(t["compared_pct"], compared, rtol=1e-12)
        np.testing.assert_allclose(t["benchmark_pct"], bench, rtol=1e-12)
        np.testing.assert_allclose(t["excess_pct"], compared - bench, rtol=1e-12, atol=1e-12)
        # 2022 ends on a Saturday: the strategy's own year and the compared year differ
        self.assertNotAlmostEqual(t.loc[2022, "compared_pct"], t.loc[2022, "return_pct"], places=6)

    def test_late_start_early_end(self):
        e, _ = weekend_case()
        b = e.iloc[100:-50] / 100
        s, msgs = caught(Account(e).stats, periods=365, freq="D", benchmark=b)
        want = (f"W0940: the benchmark covers {b.index[0]:%Y-%m-%d} to {b.index[-1]:%Y-%m-%d}; the strategy's "
                f"{e.index[0]:%Y-%m-%d} to {e.index[99]:%Y-%m-%d} (100 periods) and {e.index[-50]:%Y-%m-%d} to "
                f"{e.index[-1]:%Y-%m-%d} (50 periods) are not compared")
        self.assertEqual(msgs, [want])
        cut, _ = against(e.iloc[100:-50], b, periods=365, freq="D")
        self.assertTrue(same({k: s[k] for k in RELATIVE}, {k: cut[k] for k in RELATIVE}))

    def test_as_of_never_after(self):
        # a benchmark printed one second after each hourly bar pairs with that bar, not the next one
        rng = np.random.default_rng(5)
        hours = pd.date_range("2024-01-01", periods=24 * 20, freq="h")
        e = pd.Series(10_000 * np.cumprod(1 + rng.normal(0, 0.003, len(hours))), index=hours)
        b = pd.Series(e.to_numpy(), index=hours + pd.Timedelta(seconds=1))
        s, codes = against(e, b, periods=365, freq="D")
        self.assertEqual(codes, [])
        self.assertEqual((s["beta"], s["tracking_error_pct"]), (1.0, 0.0))
        # bar by bar (freq=None) the last print comes after the strategy's last bar, so it is not compared
        s, msgs = caught(Account(e).stats, periods=365 * 24, freq=None, benchmark=b)
        self.assertEqual((s["beta"], s["tracking_error_pct"], s["benchmark_periods"]), (1.0, 0.0, len(e) - 2))
        self.assertEqual(len(msgs), 1)
        self.assertTrue(msgs[0].startswith("W0940") and msgs[0].endswith("(1 period) is not compared"))

    def test_intraday_strategy_daily_close(self):
        rng = np.random.default_rng(8)
        bars = pd.date_range("2024-03-01", "2024-04-30", freq="15min", tz="UTC")
        e = pd.Series(10_000 * np.cumprod(1 + rng.normal(0, 0.001, len(bars))), index=bars)
        days = pd.bdate_range("2024-03-01", "2024-04-30")
        closes = pd.DatetimeIndex([pd.Timestamp(f"{d:%Y-%m-%d} 16:00", tz="America/New_York") for d in days])
        b = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, len(closes))), index=closes)
        s, codes = against(e, b)
        self.assertEqual(codes, [])
        hand = e.asof(closes.tz_convert("UTC")).to_numpy()       # pandas' own as-of join, at 16:00 New York
        want = relative.measures(hand[1:] / hand[:-1] - 1, b.pct_change().to_numpy()[1:], np.zeros(len(b) - 1), 252)
        self.assertTrue(same({k: s[k] for k in MEASURES}, want))

    def test_time_zones(self):
        e, b = weekend_case()
        e, b = e.tz_localize("UTC"), b.tz_localize("UTC")
        utc, _ = against(e, b, periods=365, freq="D")
        ny, _ = against(e, b.tz_convert("America/New_York"), periods=365, freq="D")
        self.assertTrue(same(utc, ny))
        with self.assertRaisesRegex(ValueError, "naive"):
            against(e, b.tz_localize(None))

    def test_integer_labels(self):
        e = pd.Series(10_000 * np.cumprod(1 + np.random.default_rng(2).normal(0, 0.01, 50)))
        b = (e / 100).drop(index=[0, 1, 20, 21, 49])
        s, codes = against(e, b, freq=None)
        self.assertEqual(codes, ["W0940", "W0941"])
        self.assertEqual((s["benchmark_first"], s["benchmark_last"], s["benchmark_periods"]), (2, 48, 44))
        self.assertIsInstance(s["benchmark_first"], int)
        with self.assertRaisesRegex(ValueError, "labels must match"):
            against(e, pd.Series([1.0, 2.0], index=[3, 70]))
        with self.assertRaisesRegex(TypeError, "DatetimeIndex"):
            against(e, weekend_case()[1])

    def test_too_short(self):
        days = pd.bdate_range("2024-01-01", periods=4)
        e, b = compound(10_000.0, [0.01, 0.02, 0.0], days), compound(100.0, [0.02, -0.01, 0.01], days)
        for k in (2, 3):                                                     # one or two returns: all NaN
            s, _ = against(e.iloc[:k], b.iloc[:k])
            self.assertTrue(all(math.isnan(s[m]) for m in MEASURES), k)
            self.assertEqual(s["benchmark_periods"], k - 1)
        s, _ = against(e, b)                                                 # three returns
        self.assertTrue(all(np.isfinite(s[m]) for m in ("beta", "beta_lo", "information_ratio_lo")))
        with self.assertRaisesRegex(ValueError, "no period in common"):            # all after the strategy
            against(e, compound(100.0, [0.01], pd.bdate_range("2030-01-01", periods=2)))


class Ruin(unittest.TestCase):
    def test_counts_up_to_the_ruin(self):
        days = pd.date_range("2024-01-01", periods=8, freq="D")
        e = pd.Series([10_000.0, 10_500.0, 9_000.0, 4_000.0, -2_000.0, -8_000.0, 1_000.0, 3_000.0], index=days)
        b = compound(100.0, [0.01, -0.02, 0.015, 0.03, -0.01, 0.02, 0.005], days)
        s, codes = against(e, b, periods=365, freq="D")
        self.assertEqual(codes, ["W0910"])                                       # once, by stats()
        counted = np.array([10_000.0, 10_500.0, 9_000.0, 4_000.0, 0.0])
        rp = counted[1:] / counted[:-1] - 1
        want = relative.measures(rp, b.pct_change().to_numpy()[1:5], np.zeros(4), 365)
        self.assertTrue(same({k: s[k] for k in MEASURES}, want))
        self.assertEqual((s["benchmark_last"], s["benchmark_periods"]), (days[4], 4))

    def test_integer_labels(self):
        e = pd.Series([10_000.0, 10_500.0, 9_000.0, -2_000.0, 1_000.0])
        b = pd.Series([100.0, 101.0, 99.0, 98.0, 102.0])
        s, codes = against(e, b, freq=None)
        self.assertEqual(codes, ["W0910"])
        self.assertEqual((s["benchmark_last"], s["benchmark_periods"]), (3, 3))

    def test_the_ruin_counts_at_the_next_print(self):
        # ruined at 20:00 on 4 January; the benchmark prints at 16:00, so the ruin is in the 5th's print, which is
        # filed under the ruin's day and replaces that day's own print
        bars = pd.date_range("2024-01-01", periods=6 * 24, freq="h")
        eq = np.full(len(bars), 10_000.0)
        eq[3 * 24 + 20:] = -500.0
        prints = pd.date_range("2024-01-01 16:00", periods=6, freq="D")
        b = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0, 105.0], index=prints)
        s, _ = against(pd.Series(eq, index=bars), b, periods=365, freq="D")
        self.assertEqual((s["benchmark_last"], s["benchmark_periods"]), (pd.Timestamp("2024-01-04"), 3))
        rb = np.array([101 / 100, 102 / 101, 104 / 102]) - 1
        # one return a day of stats()'s grid: annualised by 365, though the last spans 2 days of the benchmark
        self.assertTrue(same({k: s[k] for k in MEASURES},
                             relative.measures(np.array([0.0, 0.0, -1.0]), rb, np.zeros(3), 365)))

    def test_a_benchmark_at_or_below_zero_is_refused(self):
        e, b = compound(10_000.0, RP, DAYS), compound(100.0, RB, DAYS)
        b.iloc[3] = 0.0
        with self.assertRaisesRegex(ValueError, f"0 at {DAYS[3]}.*weir.Returns"):
            against(e, b)
        with self.assertRaisesRegex(ValueError, "at or below -1"):
            Returns(pd.Series([0.01, -1.0, 0.02]))
        with self.assertRaisesRegex(ValueError, "NaN"):
            Returns(pd.Series([np.nan, 0.01, np.nan, 0.02]))

    def test_a_short_with_no_stop(self):
        close = np.r_[np.full(5, 10.0), np.linspace(10.0, 30.0, 40)]
        df = pd.DataFrame({"open": close, "high": close, "low": close, "close": close},
                          index=pd.date_range("2024-01-01", periods=len(close), freq="D"))

        @strategy(size=notional(10_000), costs=Costs(), capital=10_000)
        def short_once(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=-1.0)

        for engine in ENGINES:
            res = short_once.backtest(df, engine=engine)
            s, msgs = caught(res.stats, periods=365, freq="D", benchmark=df["close"])
            self.assertEqual([m[:5] for m in msgs], ["W0910"])
            self.assertEqual(s["benchmark_last"], s["ruined"])
            t, _ = caught(res.by_month, df["close"], periods=365, freq="D")
            self.assertEqual(t["return_pct"].iloc[-1], -100.0)


class Benchmarks(unittest.TestCase):
    def test_wrong_types(self):
        e = compound(10_000.0, RP, DAYS)
        for bad in (pd.DataFrame({"a": [1.0]}), np.ones(7), [1.0] * 7):
            with self.assertRaisesRegex(TypeError, "weir.Returns"):
                against(e, bad)
        with self.assertRaisesRegex(ValueError, "increasing"):
            against(e, compound(100.0, RB, DAYS)[::-1])

    def test_explanations(self):
        for code in ("W0940", "W0941", "W0942", "W0943", "W0944"):
            self.assertNotIn("no explanation", weir.explain_error(code))


# --- the review's cases (PR #148) --------------------------------------------------------------------------
HOLIDAYS = ["2023-01-02", "2023-01-16", "2023-02-20", "2023-04-07", "2023-05-29", "2023-06-19", "2023-07-04",
            "2023-09-04", "2023-11-23", "2023-12-25"]


def exchange_days(start="2023-01-01", end="2023-12-31"):
    days = pd.bdate_range(start, end)
    return days[~days.isin(pd.DatetimeIndex(HOLIDAYS))]


def weekday_case(seed=1):
    """A strategy with a true beta of 1 that trades on weekdays (a weekend's move shows in Monday's value), and a
    benchmark that prints every day, like bitcoin."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2019-01-01", "2026-12-31", freq="D")
    f = rng.normal(0.0003, 0.01, len(days))
    e = pd.Series(10_000 * np.cumprod(1 + f + rng.normal(0, 0.01, len(days))), index=days)
    return e[e.index.dayofweek < 5], pd.Series(100 * np.cumprod(1 + f), index=days)


def walk(start, index, seed, sd=0.01):
    return compound(start, np.random.default_rng(seed).normal(0.0004, sd, len(index) - 1), index)


class Calendars(unittest.TestCase):
    def test_one_exchange_calendar_warns_nothing(self):
        days = exchange_days()
        s, codes = against(walk(10_000.0, days, 1), walk(100.0, days, 2))      # freq="B" fills the holidays
        self.assertEqual(codes, [])
        self.assertEqual(s["benchmark_periods"], len(days) - 1)

    def test_a_weekday_strategy_against_a_daily_benchmark(self):
        e, b = weekday_case()
        s, msgs = caught(Account(e).stats, periods=365, freq="D", benchmark=b)
        self.assertLess(abs(s["beta"] - 1.0), 0.05)        # forward-filling the strategy gives about 0.7
        weekends = int((b.index.dayofweek >= 5).sum())
        self.assertEqual(msgs, [(f"W0942: {weekends:,} of the benchmark's {len(b):,} periods have none of their "
                                 "prints in the comparison: each shared the strategy's bar, or its period, with "
                                 "another print that was used (another calendar, gaps in the strategy's data, or "
                                 "prints at another time of day?); each was merged into the next period with one, "
                                 f"so the relative statistics use {len(e):,} periods")])
        # with the default freq="B" the weekend's prints fall in Friday's period, which closes at Friday's print
        s, msgs = caught(Account(e).stats, benchmark=b)
        self.assertLess(abs(s["beta"] - 1.0), 0.05)
        self.assertEqual(msgs, [])

    def test_merged_periods_are_annualised_by_the_returns_compared(self):
        # the strategy is the benchmark plus c a calendar day; on weekdays, Monday's return holds three days of c
        _, b = weekday_case()
        c = 0.0002
        days = (b.index - b.index[0]).days.to_numpy()
        ahead = (b * (1 + c) ** days * 100)[b.index.dayofweek < 5]
        weekly, _ = caught(Account(ahead).stats, periods=365, freq="D", benchmark=b)
        daily, _ = caught(Account(b * (1 + c) ** days * 100).stats, periods=365, freq="D", benchmark=b)
        self.assertLess(abs(weekly["alpha_pct"] / daily["alpha_pct"] - 1), 0.02)
        self.assertLess(abs(daily["alpha_pct"] - c * 36_500), 0.01 * c * 36_500)
        self.assertLess(abs(weekly["benchmark_sharpe"] / daily["benchmark_sharpe"] - 1), 0.1)
        # cash earning rf a calendar day: a merged period earns its whole span's rate, so alpha is nil
        cash = pd.Series(10_000 * (1 + 0.04 / 365) ** days, index=b.index)[b.index.dayofweek < 5]
        s, _ = caught(Account(cash).stats, periods=365, freq="D", benchmark=b, rf=0.04)
        self.assertLess(abs(s["alpha_pct"]), 0.01)

    def test_a_benchmark_from_another_time_zone(self):
        days = exchange_days("2023-01-01", "2024-06-30")
        ny = pd.DatetimeIndex([pd.Timestamp(f"{d:%Y-%m-%d} 16:00", tz="America/New_York") for d in days])
        tokyo = pd.DatetimeIndex([pd.Timestamp(f"{d:%Y-%m-%d} 15:00", tz="Asia/Tokyo") for d in days])
        for strat, bench in ((ny, tokyo), (tokyo, ny)):     # a New York strategy and the Nikkei; the reverse
            for freq in ("B", "D"):
                s, msgs = caught(Account(walk(10_000.0, strat, 11)).stats, freq=freq,
                                 benchmark=walk(100.0, bench, 12))
                self.assertGreaterEqual(s["benchmark_periods"], len(days) - 3, (strat.tz, freq))
                self.assertFalse([m for m in msgs if m[:5] in ("W0941", "W0942")], (strat.tz, freq, msgs))

    def test_midnight_stamps(self):
        days = pd.date_range("2024-01-01", periods=30, freq="D")
        hours = pd.date_range("2024-01-01", periods=24 * 30, freq="h")
        session = pd.DatetimeIndex([d + pd.Timedelta(minutes=570 + 15 * k) for d in exchange_days("2024-01-01",
                                    "2024-01-31") for k in range(27)])                   # 09:30 to 16:00
        for bars in (hours, session):
            _, msgs = caught(Account(walk(10_000.0, bars, 3, 0.002)).stats, periods=365, freq="D",
                             benchmark=walk(100.0, days, 4))
            self.assertTrue(any(m.startswith("W0943") for m in msgs))
        _, msgs = caught(Account(walk(10_000.0, days, 3)).stats, periods=365, freq="D",
                         benchmark=walk(100.0, days, 4))
        self.assertEqual(msgs, [])

    def test_weekend_moves_land_in_their_own_year_and_month(self):
        days = pd.date_range("2021-12-01", "2022-01-31", freq="D")
        eq = pd.Series(np.where(days >= "2022-01-01", 15_000.0, 10_000.0), index=days)   # up 50% on a Saturday
        y, m = Account(eq).by_year(), Account(eq).by_month()
        np.testing.assert_allclose(y["return_pct"], [0.0, 50.0])
        np.testing.assert_allclose(m["return_pct"], [0.0, 50.0])
        self.assertEqual(list(Account(eq["2022-01-01":]).by_year().index), [2022])      # no phantom 2021 row

    def test_partial(self):
        days = exchange_days()                              # starts on 3 January: 2 January was a holiday
        eq = walk(10_000.0, days, 5)
        self.assertEqual(list(Account(eq).by_year()["partial"]), [False])
        months = Account(eq["2023-03-15":]).by_month(freq=ME, periods=12)
        self.assertTrue(months["partial"].iloc[0])
        self.assertFalse(months["partial"].iloc[1:].any())
        # a month-long halt doesn't hide a partial first month
        halted = eq["2023-03-15":][(eq["2023-03-15":].index.month != 7)]
        self.assertEqual(list(Account(halted).by_month()["partial"]), [True] + [False] * 8)
        # intraday bars from 4 January 2023: the 3rd is missing (and the 2nd was a holiday)
        session = pd.DatetimeIndex([d + pd.Timedelta(minutes=570 + 15 * k) for d in days[1:] for k in range(27)])
        self.assertEqual(list(Account(walk(10_000.0, session, 6, 0.001)).by_year()["partial"]), [True])
        # weekdays of 2021 from Monday 4 January (1 January was a Friday holiday): not partial
        weekdays = pd.bdate_range("2021-01-04", "2021-12-31")
        self.assertEqual(list(Account(walk(10_000.0, weekdays, 7)).by_year()["partial"]), [False])
        # every day of 2022 (crypto): from 1 January it is whole, from 2 January it is not
        every = pd.date_range("2022-01-01", "2022-12-31", freq="D")
        self.assertEqual(list(Account(walk(10_000.0, every, 8)).by_year(freq="D", periods=365)["partial"]), [False])
        self.assertEqual(list(Account(walk(10_000.0, every[1:], 8)).by_year(freq="D", periods=365)["partial"]),
                         [True])


class Annualisation(unittest.TestCase):
    def test_alpha_is_the_same_against_any_calendar(self):
        # the strategy is the benchmark plus 0.02% a calendar day: 7.30% a year of alpha, whatever the calendars
        days = pd.date_range("2015-01-01", "2024-12-31", freq="D")
        b7 = pd.Series(100 * np.cumprod(1 + np.random.default_rng(0).normal(0.0003, 0.01, len(days))), index=days)
        e7 = b7 * 1.0002 ** np.arange(len(days)) * 100
        wk = days.dayofweek < 5
        runs = [caught(Account(e).stats, periods=365, freq="D", benchmark=b)[0]
                for e, b in ((e7, b7), (e7[wk], b7), (e7[wk], b7[wk]))]
        for s in runs:
            self.assertLess(abs(s["alpha_pct"] - 7.30), 0.02)
            self.assertLess(abs(s["benchmark_sharpe"] / runs[0]["benchmark_sharpe"] - 1), 0.01)
        # bar by bar, periods= counts the strategy's bars, whichever calendar the benchmark has
        a, b = (caught(Account(e7[wk]).stats, periods=252, freq=None, benchmark=b)[0] for b in (b7, b7[wk]))
        self.assertAlmostEqual(a["alpha_pct"], b["alpha_pct"], places=9)
        self.assertLess(abs(a["alpha_pct"] - 7.30 * 252 / wk.mean() / 365), 0.02)


class Partial(unittest.TestCase):
    def test_intraday_bars_of_a_single_day(self):
        # one day is never a whole month: not the first of one, not the last, and in the bars' own time zone (the last
        # is two days in UTC). They raised a ValueError.
        for start, tz in (("2024-03-13 09:30", None), ("2024-03-01 09:30", None), ("2024-12-31 09:30", None),
                          ("2024-01-01 00:00", "UTC"), ("2024-03-13 18:30", "America/New_York")):
            index = pd.date_range(start, periods=100, freq="1min", tz=tz)
            eq = pd.Series(np.linspace(10_100.0, 11_000.0, 100), index=index)
            for table, label in ((Account(eq).by_year(), index[0].year),
                                 (Account(eq).by_month(), (index[0].year, index[0].month))):
                self.assertEqual(list(table.index), [label], start)
                self.assertEqual(list(table["partial"]), [True], start)
                np.testing.assert_allclose(table["return_pct"], [10.0])
                self.assertEqual(list(table["periods"]), [1])

    def test_a_day_with_no_local_midnight(self):
        # on 4 November 2018 the clocks in São Paulo went from 23:59:59 to 01:00. pandas can't start a grid there:
        # bars from that day raised, and so did a week starting on it. Each day's equity is its own number, so every
        # period's last bar is known.
        for first, n_days in (("2018-11-04", 1), ("2018-11-04", 10), ("2018-11-01", 6), ("2018-10-29", 14)):
            hours = 24 * (n_days - 1) + 9      # from 10:00 on the first day to the evening of the last
            index = pd.date_range(pd.Timestamp(first + " 10:00", tz="America/Sao_Paulo"), periods=hours, freq="1h")
            days = index.tz_localize(None).normalize()
            self.assertEqual(len(days.unique()), n_days)
            eq = pd.Series(10_000.0 + 100.0 * (days - days[0]).days, index=index)
            in_november = sum(d.month == 11 for d in days.unique())
            for freq in ("B", "D", "W"):
                years, months = Account(eq).by_year(freq=freq), Account(eq).by_month(freq=freq)
                np.testing.assert_allclose(years["return_pct"], [float(n_days - 1)])
                for table in (years, months):
                    self.assertTrue(table["partial"].all(), (first, n_days, freq))
                if freq == "D":
                    self.assertEqual((list(years["periods"]), months["periods"].iloc[-1]), ([n_days], in_november))
                if n_days > 1:
                    vs = Account(eq).by_month(benchmark=eq / 2.0, freq=freq)     # half the account: the same returns
                    np.testing.assert_allclose(vs["excess_pct"].dropna(), 0.0, atol=1e-9)
                    self.assertEqual(len(vs), len(months))

    def test_a_day_with_two_local_midnights(self):
        # in Havana the clocks went from 01:00 back to 00:00 that day: comparing with a benchmark raised
        index = pd.date_range("2018-11-02 10:00", periods=80, freq="1h", tz="America/Havana")
        eq = walk(10_000.0, index, 5)
        vs = Account(eq).by_month(benchmark=eq / 2.0)
        np.testing.assert_allclose(vs["excess_pct"], 0.0, atol=1e-9)

    def test_a_few_days_of_bars_are_partial(self):
        # whichever days they are, and on both sides of a month's or a year's end
        for first in pd.date_range("2023-12-20", "2024-03-05", freq="D"):
            for n in (1, 2, 3, 5):
                index = pd.date_range(first + pd.Timedelta(hours=10), periods=n * 24, freq="1h")[:-10]
                acct = Account(walk(10_000.0, index, 5))
                for table in (acct.by_year(), acct.by_month()):
                    self.assertTrue(table["partial"].all(), (first, n))

    def test_partial_on_a_sunday_session(self):
        # FX and CME: hourly bars from Sunday 17:00 to Friday 16:00 New York, every week of 2022
        hours = pd.date_range("2022-01-02 17:00", "2022-12-30 16:00", freq="h", tz="America/New_York")
        dow, hour = hours.dayofweek, hours.hour
        open_ = (dow < 4) | ((dow == 4) & (hour <= 16)) | ((dow == 6) & (hour >= 17))
        eq = walk(10_000.0, hours[open_], 14, 0.001)
        self.assertEqual(list(Account(eq).by_year()["partial"]), [False])
        months = Account(eq).by_month()["partial"]
        self.assertFalse(months.iloc[0] or months.iloc[-1])

    def test_partial_with_a_stray_weekend_bar(self):
        days = exchange_days()                              # from 3 January 2023, plus one Saturday
        days = days.union(pd.DatetimeIndex(["2023-06-10"]))
        self.assertEqual(list(Account(walk(10_000.0, days, 15)).by_year()["partial"]), [False])

    def test_a_long_gap_in_the_data(self):
        days = pd.bdate_range("2022-01-03", "2022-12-30")
        for gap in (("2022-02-15", "2022-09-15"), ("2022-03-01", "2022-09-01")):
            kept = days[(days < gap[0]) | (days > gap[1])]
            acct = Account(walk(10_000.0, kept, 18))
            self.assertEqual(list(acct.by_year()["partial"]), [False], gap)
            months = acct.by_month()["partial"]
            self.assertFalse(months.iloc[0] or months.iloc[-1], gap)

    def test_monthly_and_weekly_bars(self):
        bme = pd.date_range("2019-01-31", "2023-12-29", freq=BME)
        self.assertEqual(list(Account(walk(10_000.0, bme, 19)).by_year(freq=BME, periods=12)["partial"]),
                         [False] * 5)
        one = pd.date_range("2022-01-31", "2022-12-30", freq=BME)
        self.assertEqual(list(Account(walk(10_000.0, one, 19)).by_year(freq=BME, periods=12)["partial"]), [False])
        self.assertEqual(list(Account(walk(10_000.0, one[1:], 19)).by_year(freq=BME, periods=12)["partial"]),
                         [True])                                              # from February
        self.assertEqual(list(Account(walk(10_000.0, one[:-1], 19)).by_year(freq=BME, periods=12)["partial"]),
                         [True])                                              # to November
        fridays = pd.date_range("2022-01-07", "2022-12-30", freq="W-FRI")
        self.assertEqual(list(Account(walk(10_000.0, fridays, 20)).by_year(freq="W-FRI", periods=52)["partial"]),
                         [False])
        self.assertEqual(list(Account(walk(10_000.0, fridays[1:], 20)).by_year(freq="W-FRI", periods=52)["partial"]),
                         [True])                                              # from 14 January

    def test_bars_dated_at_the_start_of_each_period(self):
        def years(index, freq, periods=12):
            return list(Account(walk(10_000.0, index, 23)).by_year(freq=freq, periods=periods)["partial"])

        for year in ("2021", "2022"):                       # first business day of each month: whole
            self.assertEqual(years(pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="BMS"), "BMS"), [False])
        qs = pd.date_range("2019-01-01", "2022-12-31", freq="QS")
        self.assertEqual(years(qs, "QS", 4), [False] * 4)
        self.assertEqual(years(qs[1:], "QS", 4), [True, False, False, False])        # Q1 2019 missing
        ms = pd.date_range("2019-02-01", "2022-12-01", freq="MS")
        self.assertEqual(years(ms, "MS"), [True, False, False, False])               # January 2019 missing
        mondays = pd.date_range("2024-01-08", "2024-12-30", freq="W-MON")            # crypto weeks, first missing
        self.assertEqual(years(mondays, "W-MON", 52), [True])
        months = Account(walk(10_000.0, pd.date_range("2022-02-01", "2022-12-01", freq="MS"), 24))
        self.assertFalse(months.by_month(freq="MS")["partial"].iloc[-1])            # December is whole

    def test_the_rule_is_the_same_either_side_of_a_week(self):
        # bars every 6, 7 and 8 days, starting one gap after 1 January: each misses one bar, so each is partial
        for step in (6, 7, 8):
            index = pd.date_range(pd.Timestamp("2022-01-01") + pd.Timedelta(days=step), "2022-12-31",
                                  freq=f"{step}D")
            self.assertEqual(list(Account(walk(10_000.0, index, 25)).by_year(freq="D", periods=365)["partial"]),
                             [True], step)
            whole = pd.date_range("2022-01-01", "2022-12-31", freq=f"{step}D")
            self.assertEqual(list(Account(walk(10_000.0, whole, 25)).by_year(freq="D", periods=365)["partial"]),
                             [False], step)


class Warnings(unittest.TestCase):
    def test_warnings_name_what_happened(self):
        # 09:30 to 16:00 every 30 minutes; on day 30 the data starts at 13:00. The benchmark prints daily at
        # 12:00, which that day comes before the strategy's first bar: the 12:00 print is paired with the day
        # before, so day 30 has no pair and day 29's own print is left out
        days = pd.bdate_range("2024-01-02", periods=60)
        bars = pd.DatetimeIndex([d + pd.Timedelta(minutes=570 + 30 * k) for i, d in enumerate(days)
                                 for k in range(14) if i != 30 or k >= 7])
        noon = days + pd.Timedelta(hours=12)
        _, msgs = caught(Account(walk(10_000.0, bars, 16, 0.002)).stats, benchmark=walk(100.0, noon, 17))
        self.assertEqual([m[:5] for m in msgs], ["W0941", "W0942"])
        self.assertTrue(msgs[0].startswith("W0941: 1 of the strategy's 60 periods has no benchmark print paired "
                                           "with it"))
        self.assertTrue(msgs[1].startswith("W0942: 1 of the benchmark's 60 periods has none of its prints in the "
                                           "comparison: each shared the strategy's bar, or its period, with another"))

    def test_a_benchmark_that_runs_past_the_strategy(self):
        # hourly every day, against a benchmark fixed daily at 12:00 that goes on after the strategy's last bar:
        # the last day keeps its own 12:00 print, and the next day's doesn't stand in for it
        hours = pd.date_range("2024-01-01", "2024-03-31 23:00", freq="h")
        noon = pd.date_range("2024-01-01 12:00", "2024-04-30 12:00", freq="D")
        s, msgs = caught(Account(walk(10_000.0, hours, 21, 0.002)).stats, periods=365, freq="D",
                         benchmark=walk(100.0, noon, 22))
        self.assertEqual(msgs, [])
        self.assertEqual(s["benchmark_last"], pd.Timestamp("2024-03-31"))


class Rounding(unittest.TestCase):
    def test_against_numpy(self):
        # an independent computation: least squares, its covariance matrix, numpy's correlation and spread
        rng = np.random.default_rng(13)
        for k in range(200):
            n = int(rng.integers(5, 300))
            rb = rng.normal(0, 0.01, n)
            rp = rng.normal(0, 3) * rb + rng.normal(0, 0.01, n) * rng.uniform(0.1, 2)
            f = rng.uniform(0, 0.0002, n)
            got = relative.measures(rp, rb, f, 252)
            x, y = rb - f, rp - f
            X = np.column_stack([np.ones(n), x])
            coef, ss, *_ = np.linalg.lstsq(X, y, rcond=None)
            cov = ss[0] / (n - 2) * np.linalg.inv(X.T @ X)
            a = rp - rb
            want = {"beta": coef[1], "beta_lo": coef[1] - 1.96 * math.sqrt(cov[1, 1]),
                    "alpha_pct": coef[0] * 25_200, "alpha_pct_hi": (coef[0] + 1.96 * math.sqrt(cov[0, 0])) * 25_200,
                    "correlation": np.corrcoef(x, y)[0, 1], "tracking_error_pct": a.std(ddof=1) * math.sqrt(252) * 100,
                    "information_ratio": a.mean() / a.std(ddof=1) * math.sqrt(252),
                    "active_return_pct": a.mean() * 25_200}
            for key, value in want.items():
                self.assertTrue(math.isclose(got[key], value, rel_tol=1e-8, abs_tol=1e-10), (k, key, got[key], value))

    def test_a_short_has_a_negative_beta(self):
        df = ohlc(500, seed=4)

        @strategy(size=notional(5_000), costs=Costs(), capital=10_000)
        def short(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=-1.0)

        for engine in ENGINES:
            res = short.backtest(df, engine=engine)
            s = res.stats(periods=365, freq="D", benchmark=df["close"])
            rp, rb = res.equity.pct_change().to_numpy()[1:], df["close"].pct_change().to_numpy()[1:]
            beta = np.polyfit(rb, rp, 1)[0]
            self.assertLess(beta, -0.3)
            self.assertAlmostEqual(s["beta"], beta, places=9)
            self.assertAlmostEqual(s["correlation"], np.corrcoef(rb, rp)[0, 1], places=9)

    def setUp(self):
        self.days = pd.bdate_range("2023-01-02", periods=300)
        self.e = walk(10_000.0, self.days, 6)

    def test_a_cash_like_benchmark_has_no_beta(self):
        cash = pd.Series(100 * (1 + 0.04 / 252) ** np.arange(300), index=self.days)
        s, _ = against(self.e, cash)
        self.assertTrue(all(math.isnan(s[k]) for k in ("beta", "beta_lo", "alpha_pct", "correlation")))

    def test_a_scaled_copy_has_no_information_ratio(self):
        s, _ = against(self.e, self.e * 3)
        self.assertEqual(s["tracking_error_pct"], 0.0)
        self.assertTrue(math.isnan(s["information_ratio"]))
        self.assertAlmostEqual(s["beta"], 1.0, places=12)


class RiskFree(unittest.TestCase):
    def test_the_rate_known_when_the_period_starts(self):
        days = pd.bdate_range("2023-01-02", periods=300)
        e, b = walk(10_000.0, days, 7), walk(100.0, days, 8)
        rates = pd.Series(np.where(days >= days[150], 0.5, 0.0), index=days)
        s, _ = against(e, b, rf=rates)
        ev, bv = e.to_numpy(), b.to_numpy()
        want = relative.measures(ev[1:] / ev[:-1] - 1, bv[1:] / bv[:-1] - 1, rates.to_numpy()[:-1] / 252, 252)
        self.assertTrue(same({k: s[k] for k in MEASURES}, want))

    def test_an_array_is_refused(self):
        e = walk(10_000.0, DAYS, 9)
        with self.assertRaisesRegex(TypeError, "annual rate"):
            against(e, walk(100.0, DAYS, 10), rf=np.zeros(6))


class LabelsAndReturns(unittest.TestCase):
    def test_a_ruin_between_benchmark_prints(self):
        e = pd.Series([10_000.0, 10_100.0, 10_200.0, 10_300.0, 10_400.0, -50.0, 300.0, 400.0, 500.0])
        b = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0], index=[0, 2, 4, 6, 8])
        s, codes = against(e, b, freq=None)
        self.assertIn("W0910", codes)
        self.assertEqual((s["benchmark_last"], s["benchmark_periods"]), (6, 3))
        rp = np.array([10_200 / 10_000, 10_400 / 10_200, 0.0]) - 1
        rb = np.array([101 / 100, 102 / 101, 103 / 102]) - 1
        # each return covers 2, 2 and 1 of the strategy's periods: 3 returns per 5 periods
        self.assertTrue(same({k: s[k] for k in MEASURES}, relative.measures(rp, rb, np.zeros(3), 252 * 3 / 5)))

    def test_returns_without_a_start(self):
        _, msgs = caught(Returns, pd.Series([0.01, 0.02, -0.01]))
        self.assertEqual([m[:5] for m in msgs], ["W0944"])
        _, msgs = caught(Returns, pd.Series([np.nan, 0.02, -0.01]))
        self.assertEqual(msgs, [])


# --- §6.5 real results, both engines and live ---------------------------------------------------------------
def ohlc(T=900, seed=0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, T)))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.002, T))
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.004, "low": np.minimum(o, c) * 0.996,
                         "close": c}, index=pd.date_range("2021-01-01", periods=T, freq="D"))


@strategy(size=percent_of_equity(100), costs=Costs(commission_pct=0.05), capital=10_000)
def cross(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=where(ema(close, 5) > ema(close, 20), 1.0, -1.0), when_in_position="reverse")


@strategy(size=percent_of_equity(100), costs=Costs(), capital=10_000)
def hold(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=where(isnan(lag(close, 1)), 1.0, 0.0))


@strategy(size=units(10), costs=Costs(commission_per_order=1.0), capital=30_000.0, sleeves=3)
def momentum(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=where(close > lag(close, 1), 1.0, 0.0), exit=close < lag(close, 1))


@portfolio(capital=30_000.0, costs=Costs(commission_pct=0.1))
def equal(open: Price, close: Price) -> Weights:
    return Weights(1.0 / 3, rebalance=isnan(lag(close, 1)))


def long_panel(T=400):
    frames = [ohlc(T, seed).assign(inst=name) for seed, name in enumerate("ABC")]
    df = pd.concat(frames).set_index("inst", append=True).sort_index()
    df.index.names = ["t", "inst"]
    return df


class RealResults(unittest.TestCase):
    def quiet(self, fn, *args, **kw):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", WeirWarning)
            return fn(*args, **kw)

    def test_both_engines_and_live(self):
        df = ohlc()
        bench = df["close"].rename("close")
        runs = []
        for engine in ENGINES:
            res = cross.backtest(df, engine=engine)
            live = cross.live(engine=engine).warmup(df)
            for r in (res, live):
                runs.append((r.stats(periods=365, freq="D", benchmark=bench, rf=0.02),
                             r.by_year(bench, periods=365, freq="D"), r.by_month(bench, periods=365, freq="D")))
        for s, y, m in runs[1:]:
            self.assertTrue(same(s, runs[0][0]))
            pd.testing.assert_frame_equal(y, runs[0][1], check_exact=True)
            pd.testing.assert_frame_equal(m, runs[0][2], check_exact=True)
        s, y, _ = runs[0]
        self.assertEqual(int(y["trades"].sum()), len(cross.backtest(df).trades))
        self.assertEqual(s["benchmark_name"], "close")

    def test_unchanged_without_a_benchmark(self):
        res = cross.backtest(df := ohlc())
        today = stats(res.equity, res.trades["pnl"].to_numpy(), res.capital, periods=365, freq="D")
        self.assertTrue(same(res.stats(periods=365, freq="D"), today))
        with_b = res.stats(periods=365, freq="D", benchmark=df["close"])
        self.assertEqual(list(with_b)[:len(today)], list(today))
        self.assertTrue(same({k: with_b[k] for k in today}, today))

    def test_a_result_as_benchmark(self):
        df = ohlc()
        res, held = cross.backtest(df), hold.backtest(df)
        a = res.stats(periods=365, freq="D", benchmark=held)
        b = res.stats(periods=365, freq="D", benchmark=held.equity)
        self.assertEqual(a.pop("benchmark_name"), "hold")
        b.pop("benchmark_name")
        self.assertTrue(same(a, b))

    def test_panels_and_portfolios(self):
        long = long_panel()
        bench = long["close"].xs("A", level="inst")
        for engine in ENGINES:
            for res in (self.quiet(momentum.backtest, long, engine=engine),
                        self.quiet(equal.backtest, long[["open", "close"]], engine=engine)):
                s = res.stats(periods=365, freq="D", benchmark=bench)
                base = stats(res.equity, res.trades["pnl"].to_numpy(dtype=float), res.capital, periods=365,
                             freq="D")
                self.assertTrue(same(s, relative.extend(base, res.equity, bench, 365, "D", 0.0)))
                y = res.by_year(bench, periods=365, freq="D")
                self.assertEqual(int(y["trades"].sum()), len(res.trades))
                self.assertEqual(list(y.columns)[-3:], ["compared_pct", "benchmark_pct", "excess_pct"])
            # a panel result is a benchmark too, and a sleeve is a Result
            panel = self.quiet(momentum.backtest, long, engine=engine)
            self.assertEqual(panel["A"].stats(periods=365, freq="D", benchmark=panel)["benchmark_name"], "momentum")


if __name__ == "__main__":
    unittest.main()
