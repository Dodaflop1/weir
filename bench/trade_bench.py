"""What reading the trade costs (design 0036, phase 4, §8): a bracketed strategy with and without a ``Trade``.

    python bench/trade_bench.py [--rows 1000000 10000000] [--engine rust python] [--runs 5]

Three versions of one strategy (an EMA cross, a stop and a target relative to the entry):

- ``none``: no ``Trade``. Its program is the one Weir wrote before phase 4.
- ``one read``: its exit reads the bars in the trade (``trade.bars >= 200``). The feedback region is the trade, one
  comparison and the broker; the indicators still run as columns.
- ``five reads``: its exit reads R, the bars, a rolling mean and a lag of the open profit in money, and the best price:
  a region of 13 nodes, two of them with state (its kernels; the broker is the third).

The time is the engine's own, one run over arrays already laid out (``PyProgram`` or ``RustProgram``'s ``batch``), the
best of ``--runs``; the versions of a size are timed in turn, so that a slow moment of the machine falls on all of
them. The live row is one tick through the Rust row schedule. The Python engine keeps every column as Python floats, so
it is timed at up to a million rows. The results are in ``bench/results.md``.
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

from weir import Costs, Orders, Price, crossover, crossunder, ema, engine_py, from_entry, lag, rolling_mean, units, where  # noqa: E402
from weir.orders import Strategy  # noqa: E402

try:
    from weir import Trade
except ImportError:  # a checkout from before phase 4: only `none`
    Trade = None


def entry(close):
    fast, slow = ema(close, 20), ema(close, 80)
    return where(crossover(fast, slow), 1.0, where(crossunder(fast, slow), -1.0, 0.0))


def versions() -> dict:
    kw = {"size": units(10), "costs": Costs(commission_pct=0.02, slippage=0.01)}
    brackets = {"stop": from_entry(-0.01), "target": from_entry(0.02)}

    def none(open: Price, high: Price, low: Price, close: Price) -> Orders:
        return Orders(entry=entry(close), **brackets)
    out = {"none": Strategy(none, "none", **kw)}
    if Trade is None:
        return out

    def one(open: Price, high: Price, low: Price, close: Price, trade: Trade) -> Orders:
        return Orders(entry=entry(close), exit=trade.bars >= 200.0, **brackets)

    def five(open: Price, high: Price, low: Price, close: Price, trade: Trade) -> Orders:
        fading = rolling_mean(trade.open_pnl, 10) < lag(trade.open_pnl, 5)
        given_back = (trade.best - close) * trade.side > close * 0.01
        return Orders(entry=entry(close), exit=(trade.open_r > 0.5) & (trade.bars >= 20.0) & fading & given_back,
                      **brackets)
    return {**out, "one read": Strategy(one, "one", **kw), "five reads": Strategy(five, "five", **kw)}


def columns(rows) -> list:
    rng = np.random.default_rng(36)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.001, rows)))
    open_ = np.r_[close[:1], close[:-1]]
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.0005, rows)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.0005, rows)))
    return [open_, high, low, close]


def program(s, engine):
    if engine == "python":
        return engine_py.PyProgram(s.ir)
    from weir.engine_rust import RustProgram
    return RustProgram(s.ir)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", type=int, nargs="+", default=[1_000_000, 10_000_000])
    ap.add_argument("--engine", nargs="+", default=["rust", "python"])
    ap.add_argument("--runs", type=int, default=5)
    args = ap.parse_args()
    strategies = versions()
    print("| Engine | Rows | Version | Trades | Time | ns a bar | Against none |\n|---|---|---|---|---|---|---|")
    for engine in args.engine:
        for rows in args.rows if engine == "rust" else [min(1_000_000, min(args.rows))]:
            cols = columns(rows)
            programs = {k: program(s, engine) for k, s in strategies.items()}
            best, trades = dict.fromkeys(programs, float("inf")), {}
            for _ in range(args.runs if engine == "rust" else min(args.runs, 2)):
                for k, p in programs.items():
                    t0 = time.perf_counter()
                    out = p.batch(cols)
                    best[k] = min(best[k], time.perf_counter() - t0)
                    trades[k] = int(np.isfinite(out[4]).sum())
                    del out
            for k, t in best.items():
                print(f"| {engine} | {rows:,} | {k} | {trades[k]:,} | {t * 1e3:,.1f} ms | {t / rows * 1e9:,.1f} | "
                      f"{t / best['none']:.2f}x |", flush=True)
    if "rust" in args.engine:
        cols = np.column_stack(columns(200_000))
        best = dict.fromkeys(strategies, float("inf"))
        for _ in range(args.runs):
            for k, s in strategies.items():
                live = program(s, "rust").stream()
                t0 = time.perf_counter()
                live.feed(list(cols.T))
                best[k] = min(best[k], time.perf_counter() - t0)
        for k, t in best.items():
            print(f"| rust, live rows | 200,000 | {k} | | {t * 1e3:,.1f} ms | {t / 200_000 * 1e9:,.1f} | "
                  f"{t / best['none']:.2f}x |")


if __name__ == "__main__":
    main()
