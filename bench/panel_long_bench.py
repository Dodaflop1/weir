"""The long panel entry point against the dense one, on a nearly dense panel.

    python scripts/build_engine.py
    python bench/panel_long_bench.py                          # this build
    python bench/panel_long_bench.py --lib OLD.so             # and another build, interleaved

The panel and the strategy are `bench/sweep_bench.py`'s daily row (LUC-68):
200 instruments x 2,610 business days, some listing late and some delisting
early (484,375 rows, 92% of the grid), and UT Bot with one sleeve per
instrument (`sleeves=200`), Rust engine. One backtest from the long frame
records the arrays it hands the engine; the script then times the engine
calls alone on those arrays, many times, interleaved:

- ``batch_panel_long``: the long layout (LUC-57), what backtests call;
- ``batch_panel``: the dense timestamps x instruments grid, laid out lane-major
  as ``panel.lay_out`` does (what backtests called before LUC-57).

``--lib`` loads another build of the engine library (say, one built from an
older commit) next to this one, for a before/after in the same process. Every
call's outputs are checked bit for bit against the first's before timing.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

from weir import (Costs, Orders, Price, ema, engine_rust, fillna, lag, maximum, minimum,  # noqa: E402
                  percent_of_equity, scan, strategy, where)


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


def ut_bot_panel(key=1.0, atr_period=10):
    @strategy(size=percent_of_equity(100), costs=Costs(commission_pct=0.04), capital=1_000_000.0, sleeves=200)
    def ut_bot_sleeves(open: Price, high: Price, low: Price, close: Price) -> Orders:
        return Orders(entry=_ut_bot(high, low, close, key, atr_period), when_in_position="reverse")
    return ut_bot_sleeves


def _ohlc(close, rng):
    o = close * np.exp(rng.normal(0, 0.002, len(close)))
    wick = np.exp(np.abs(rng.normal(0, 0.003, (2, len(close)))))
    return o, np.maximum(o, close) * wick[0], np.minimum(o, close) / wick[1]


def daily_panel(seed=0, n=200, years=10):
    """A long panel: n instruments x 10 years of business days (2,610 dates),
    some listing late and some delisting early: 484,375 rows."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", periods=years * 261)
    T = len(dates)
    parts = []
    for j in range(n):
        a = int(rng.integers(0, T // 3)) if rng.random() < 0.2 else 0
        b = int(rng.integers(2 * T // 3, T)) if rng.random() < 0.2 else T
        c = 50.0 * np.exp(np.cumsum(rng.normal(0, 0.02, b - a)))
        o, h, lo = _ohlc(c, rng)
        idx = pd.MultiIndex.from_arrays([dates[a:b], [f"S{j:03d}"] * (b - a)], names=["date", "symbol"])
        parts.append(pd.DataFrame({"open": o, "high": h, "low": lo, "close": c}, index=idx))
    return pd.concat(parts).sort_index(level=0, sort_remaining=False)


def _program(ir, lib):
    """A `RustProgram` of `ir` in the engine library at `lib`."""
    engine_rust._LIB_PATH, engine_rust._lib, engine_rust._load_error = lib, None, None
    return engine_rust.RustProgram(ir)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lib", action="append", default=[], help="another engine library to time next to this one")
    ap.add_argument("--rounds", type=int, default=30)
    args = ap.parse_args()
    this = engine_rust._LIB_PATH

    data, strat = daily_panel(), ut_bot_panel(1.0, 10)
    seen = {}
    call = engine_rust.RustProgram.batch_panel_long

    def record(self, columns, t, lane, lanes, rows, cells=None):
        seen.update(ir=self.ir, columns=columns, t=t, lane=lane, lanes=lanes, rows=rows, cells=cells)
        return call(self, columns, t, lane, lanes, rows, cells)

    engine_rust.RustProgram.batch_panel_long = record
    t0 = time.perf_counter()
    strat.backtest(data, engine="rust")
    backtest = time.perf_counter() - t0
    engine_rust.RustProgram.batch_panel_long = call

    c, t, lane, N, T, cells = (seen[k] for k in ("columns", "t", "lane", "lanes", "rows", "cells"))
    presence = np.zeros((T, N), bool)
    presence[t, lane] = True
    grids = []
    for col in c:  # (T, N) views of lane-major (N, T) arrays, NaN where absent, as `panel.lay_out` builds them
        g = np.full((N, T), np.nan)
        g[lane, t] = col
        grids.append(g.T)

    calls = {}
    for lib in [this] + args.lib:
        name = "this build" if lib == this else os.path.basename(lib)
        p = _program(seen["ir"], lib)
        calls[f"{name}: batch_panel_long"] = lambda p=p: p.batch_panel_long(c, t, lane, N, T, cells)
        calls[f"{name}: batch_panel"] = lambda p=p: p.batch_panel(grids, presence)
    first = None
    for name, f in calls.items():
        out = f()
        out = out if out.ndim == 2 else np.ascontiguousarray(out[:, t, lane])
        first = out if first is None else first
        if not np.array_equal(out.view(np.uint64), first.view(np.uint64)):
            raise SystemExit(f"{name}: outputs differ from the first call's")

    print(f"{len(t):,} cells, {N} instruments x {T:,} rows ({len(t) / (N * T):.1%} present), {len(c)} inputs, "
          f"{first.shape[0]} outputs; every call's outputs bit-identical")
    print(f"one backtest from the long frame (this build): {backtest * 1e3:.0f} ms\n")
    times = {k: [] for k in calls}
    gc.disable()
    for _ in range(args.rounds):
        for k, f in calls.items():
            t0 = time.perf_counter()
            f()
            times[k].append(time.perf_counter() - t0)
    gc.enable()
    print(f"| Engine call ({args.rounds} rounds, interleaved) | Min | Median |")
    print("|---|---:|---:|")
    for k, v in times.items():
        v = np.array(v) * 1e3
        print(f"| {k} | {v.min():.1f} ms | {np.median(v):.1f} ms |")


if __name__ == "__main__":
    main()
