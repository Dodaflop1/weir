"""Parameter sweeps at the sizes of design 0017 §5.2 (phase 2), on synthetic data.

    python bench/sweep_bench.py                 # all three rows, 4 workers
    python bench/sweep_bench.py intraday        # 2,000 settings x 4 years of 15-minute bars
    python bench/sweep_bench.py daily5000       # 5,000 settings x 200 instruments x 10 years daily
    python bench/sweep_bench.py daily20000      # 20,000 settings, the same panel
    python bench/sweep_bench.py intraday --settings 200 --workers 2   # smaller, for a quick look

Each row runs UT Bot (the TradingView case study's ATR trailing stop, a
`scan`; reversing, 0.04% commission, 100% of equity) over a random search of
its key value (0.5 to 4.0) and ATR period (5 to 30), on a driftless random
walk. The daily panel trades every instrument with its own sleeve
(`sleeves=200`); instruments list and delist at random dates, so the panel is
not survivor-only. Reports wall time, the time per setting, and peak memory:
the parent's and the largest worker's resident set (ru_maxrss), and their sum
over the parent and every worker (an upper bound on the machine's peak, since
the forked workers share the data copy-on-write). The 15-minute panel row of
§5.2 needs sparse panels (LUC-57, the design's phase 5) and is not run.
"""

from __future__ import annotations

import argparse
import os
import resource
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

import weir  # noqa: E402
from weir import (Costs, Orders, Price, ema, fillna, lag, maximum, minimum, percent_of_equity, scan,  # noqa: E402
                  strategy, where)
from weir.research import integers, random_settings, uniform  # noqa: E402


def _ut_bot(high, low, close, key, atr_period):
    pc = lag(close, 1)
    tr = maximum(maximum(high - low, abs(high - pc)), abs(pc - low))
    loss = key * ema(tr, 2 * atr_period - 1)  # Wilder's RMA

    def trail(stop):
        up = (close > stop) & (pc > stop)
        down = (close < stop) & (pc < stop)
        return where(up, maximum(stop, close - loss),
                     where(down, minimum(stop, close + loss), where(close > stop, close - loss, close + loss)))

    stop = scan(0.0, trail, unit=Price)
    prev_stop = lag(stop, 1)
    buy = (close > stop) & (pc <= prev_stop)
    sell = (close < stop) & (pc >= prev_stop)
    return fillna(where(buy, 1.0, where(sell, -1.0, 0.0)), 0.0)


def ut_bot_single(key=1.0, atr_period=10):
    @strategy(size=percent_of_equity(100), costs=Costs(commission_pct=0.04), capital=10_000.0)
    def ut_bot_trades(open: Price, high: Price, low: Price, close: Price) -> Orders:
        return Orders(entry=_ut_bot(high, low, close, key, atr_period), when_in_position="reverse")
    return ut_bot_trades


def ut_bot_panel(key=1.0, atr_period=10):
    @strategy(size=percent_of_equity(100), costs=Costs(commission_pct=0.04), capital=1_000_000.0, sleeves=200)
    def ut_bot_sleeves(open: Price, high: Price, low: Price, close: Price) -> Orders:
        return Orders(entry=_ut_bot(high, low, close, key, atr_period), when_in_position="reverse")
    return ut_bot_sleeves


def ohlc(close, rng):
    o = close * np.exp(rng.normal(0, 0.002, len(close)))
    wick = np.exp(np.abs(rng.normal(0, 0.003, (2, len(close)))))
    return o, np.maximum(o, close) * wick[0], np.minimum(o, close) / wick[1]


def intraday_data(seed=0, years=4):
    """One instrument, 15-minute bars, around the clock (crypto): 140,256 bars."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=years * 365 * 96 + 96, freq="15min", tz="UTC")
    c = 30_000.0 * np.exp(np.cumsum(rng.normal(0, 0.004, len(idx))))
    o, h, lo = ohlc(c, rng)
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c}, index=idx)


def daily_panel(seed=0, n=200, years=10):
    """A long panel: n instruments x 10 years of business days (2,610 dates),
    some listing late and some delisting early: about 504,000 rows."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", periods=years * 261)
    T = len(dates)
    parts = []
    for j in range(n):
        a = int(rng.integers(0, T // 3)) if rng.random() < 0.2 else 0
        b = int(rng.integers(2 * T // 3, T)) if rng.random() < 0.2 else T
        c = 50.0 * np.exp(np.cumsum(rng.normal(0, 0.02, b - a)))
        o, h, lo = ohlc(c, rng)
        idx = pd.MultiIndex.from_arrays([dates[a:b], [f"S{j:03d}"] * (b - a)], names=["date", "symbol"])
        parts.append(pd.DataFrame({"open": o, "high": h, "low": lo, "close": c}, index=idx))
    return pd.concat(parts).sort_index(level=0, sort_remaining=False)


ROWS = {
    "intraday": ("2,000 settings x 1 instrument x 4 years of 15-minute bars", ut_bot_single, intraday_data, 2_000,
                 365, "D"),
    "daily5000": ("5,000 settings x 200 instruments x 10 years daily, sleeves", ut_bot_panel, daily_panel, 5_000,
                  252, "B"),
    "daily20000": ("20,000 settings, the same panel", ut_bot_panel, daily_panel, 20_000, 252, "B"),
}


def _maxrss_mb(who) -> float:
    r = resource.getrusage(who).ru_maxrss
    return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024


def run(name, settings=None, workers=4, start_method=None):
    title, make, data_fn, n, periods, freq = ROWS[name]
    n = settings or n
    data = data_fn()
    space = {"key": uniform(0.5, 4.0), "atr_period": integers(5, 30)}
    grid = random_settings(space, n=n, seed=1)
    base = _maxrss_mb(resource.RUSAGE_SELF)
    t0 = time.perf_counter()
    sw = weir.sweep(make, data, settings=grid, periods=periods, freq=freq, workers=workers,
                    start_method=start_method, keep=20)
    wall = time.perf_counter() - t0
    swept = _maxrss_mb(resource.RUSAGE_SELF)
    t1 = time.perf_counter()
    rep = sw.report()
    stats_s = time.perf_counter() - t1
    parent = _maxrss_mb(resource.RUSAGE_SELF)
    child = _maxrss_mb(resource.RUSAGE_CHILDREN)  # the largest worker (ru_maxrss of waited-for children)
    rows = len(data)
    print(f"{name}: {title}")
    print(f"  data: {rows:,} rows; settings run: {int(sw.table['error'].isna().sum()):,} of {n:,}; "
          f"returns {sw.returns.shape[0]:,} periods x {sw.returns.shape[1]:,} settings "
          f"({sw.returns.to_numpy().nbytes / 2**20:.0f} MB)")
    print(f"  sweep: {wall:.1f} s on {workers} workers ({wall / n * 1000:.1f} ms per setting); "
          f"report (DSR, N_eff, p_max, PBO): {stats_s:.1f} s")
    print(f"  peak memory: parent {swept:.0f} MB during the sweep, {parent:.0f} MB with the report "
          f"(after loading the data: {base:.0f} MB); largest worker {child:.0f} MB")
    print(f"  best Sharpe {rep['best_sharpe']:.2f}, trials {rep['trials']}, DSR {rep['dsr']:.3f}, "
          f"p_max {rep['p_max']:.3f}, PBO {rep['pbo']:.2f}")
    return {"name": name, "wall": wall, "per_setting_ms": wall / n * 1000, "parent_mb": parent, "swept_mb": swept,
            "child_mb": child,
            "report_s": stats_s}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", nargs="*", default=list(ROWS))
    ap.add_argument("--settings", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--start-method", default=None)
    a = ap.parse_args()
    assert weir.engine() == "rust", "build the engine first: python scripts/build_engine.py"
    for r in a.rows:
        run(r, a.settings, a.workers, a.start_method)
