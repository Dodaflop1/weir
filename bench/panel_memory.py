"""Panel memory benchmark (LUC-57): peak memory and time of a panel backtest
on a sparse panel shaped like case study 3b (15-minute bars of the coins
that were ever in a monthly top 20: many timestamps, many instruments, few
present cells).

    python scripts/build_engine.py
    python bench/panel_memory.py                       # 50,000 x 200, 15% present, Rust engine
    python bench/panel_memory.py --engine python --T 5000
    python bench/panel_memory.py --T 100000            # doubling T at the same density

Each case runs in a fresh subprocess, twice: once for the time and the
process's peak RSS (``VmHWM``), once under ``tracemalloc`` for the peak of
Python-side allocations (numpy reports its buffers to tracemalloc; the Rust
engine's own allocations show only in the RSS) and the breakdown of the
peak into the stages of a backtest:

- **layout**: the long table, the grid (or the long rows' grid positions),
  the input arrays as the engine takes them;
- **engine**: the RSS the engine call adds beyond its output array (the
  engine's working buffers: gathered inputs, node buffers, step lists);
- **output**: the engine's output array (dense (k, T, N) or long (k, R));
- **result**: the frames the backtest returns (``PanelResult`` / Series).

The panel: N instruments over T timestamps, each listed for one to three
episodes covering ``density`` of the timestamps on average (listings and
delistings staggered over the history), random-walk OHLC. Four programs:
a plain signal, a ``cs_*`` signal, a ``@strategy(sleeves=N)`` and a
``@portfolio``.
"""

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

CASES = ("signal", "cs_signal", "strategy", "portfolio")


def make_panel(T: int, N: int, density: float, seed: int = 0):
    """A long (timestamp, instrument) OHLC frame with about density * T * N rows."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    times = pd.date_range("2020-01-01", periods=T, freq="15min", tz="UTC")
    t_parts, i_parts = [], []
    for j in range(N):
        total = max(50, int(rng.uniform(0.3, 1.7) * density * T))
        k = int(rng.integers(1, 4))
        lens = np.maximum(20, (rng.dirichlet(np.ones(k)) * total).astype(int))
        for ln in lens:
            ln = min(int(ln), T)
            start = int(rng.integers(0, T - ln + 1))
            t_parts.append(np.arange(start, start + ln))
            i_parts.append(np.full(ln, j))
    t = np.concatenate(t_parts)
    i = np.concatenate(i_parts)
    key = np.unique(i.astype(np.int64) * T + t)  # episodes of one instrument may overlap: one row per cell
    i, t = key // T, key % T
    order = np.lexsort((i, t))  # timestamp-major, as data usually comes
    t, i = t[order], i[order]
    R = len(t)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.004, R)))  # one walk; the order of the rows makes it noisy
    close = np.round(close, 2)
    open_ = np.round(close * np.exp(rng.normal(0, 0.001, R)), 2)
    high = np.maximum(open_, close) + np.round(np.abs(rng.normal(0, 0.1, R)), 2)
    low = np.minimum(open_, close) - np.round(np.abs(rng.normal(0, 0.1, R)), 2)
    names = np.array([f"C{j:03d}" for j in range(N)], dtype=object)
    index = pd.MultiIndex.from_arrays([times[t], names[i]], names=["date", "instrument"])
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=index)


def build(case: str, N: int):
    from weir import (Orders, Price, Ratio, Time, Weights, cs_rank, cs_sum, cs_zscore, ema, hour, lag,
                      percent_of_equity, portfolio, rolling_mean, signal, strategy, where)

    if case == "signal":
        @signal
        def plain(close: Price) -> Ratio:
            return (ema(close, 20) - rolling_mean(close, 100)) / lag(close, 1)
        return plain
    if case == "cs_signal":
        @signal
        def xs(close: Price) -> Ratio:
            return cs_zscore(close / lag(close, 20) - 1.0)
        return xs
    if case == "strategy":
        @strategy(size=percent_of_equity(10), capital=10_000.0 * N, sleeves=N)
        def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
            a = rolling_mean(high - low, 14)
            up = close > ema(close, 100) + 2 * a
            dn = close < ema(close, 100) - 2 * a
            return Orders(entry=where(up, 1.0, where(dn, -1.0, 0.0)), exit=abs(close - ema(close, 20)) < 0.1 * a,
                          when_in_position="ignore")
        return trend
    if case == "portfolio":
        @portfolio(capital=1_000_000.0)
        def top(t: Time, open: Price, close: Price) -> Weights:
            mom = close / lag(close, 96) - 1.0
            pick = where(cs_rank(mom, pct=True) > 0.9, 1.0, 0.0)
            return Weights(pick / cs_sum(pick), rebalance=hour(t, "UTC") == 0)
        return top
    raise ValueError(case)


# --- one case, in its own process ---------------------------------------------------
def _rss():
    """(VmRSS, VmHWM) in bytes."""
    out = {}
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(("VmRSS", "VmHWM")):
                k, v = line.split(":")
                out[k] = int(v.split()[0]) * 1024
    return out["VmRSS"], out["VmHWM"]


def _reset_hwm():
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")  # resets VmHWM to the current RSS
        return True
    except OSError:
        return False


def _instrument(stages):
    """Wrap the stages of a panel backtest to record their sizes and the engine call's RSS growth."""
    import numpy as np

    import importlib

    import weir.compiler as comp
    from weir import engine_py, engine_rust, panel
    orders, portfolio = importlib.import_module("weir.orders"), importlib.import_module("weir.portfolio")

    def wrap(owner, name, record):
        fn = getattr(owner, name)

        def wrapper(*a, **k):
            r0, _ = _rss()
            _reset_hwm()
            out = fn(*a, **k)
            r1, hwm = _rss()
            record(out, hwm - r0, r1 - r0)
            return out

        setattr(owner, name, wrapper)

    def nbytes(x):
        if isinstance(x, np.ndarray):
            return x.base.nbytes if x.base is not None and isinstance(x.base, np.ndarray) else x.nbytes
        return 0

    for owner in (engine_rust.RustProgram, engine_py.PyProgram):
        for name in ("batch_panel", "batch_panel_long"):
            if hasattr(owner, name):
                def rec(out, grow, kept, name=name):
                    stages["output"] = stages.get("output", 0) + nbytes(out)
                    stages["engine"] = stages.get("engine", 0) + max(0, grow - nbytes(out))
                wrap(owner, name, rec)
    for name in ("lay_out",):
        if hasattr(panel, name):
            wrap(panel, name, lambda out, g, k: stages.__setitem__("input grids", stages.get("input grids", 0) + nbytes(out)))
    for owner, name in ((orders, "PanelResult"), (portfolio, "PortfolioResult")):
        cls = getattr(owner, name)
        init = cls.__init__

        def init_wrapper(self, *a, __init=init, **k):
            import tracemalloc
            before = tracemalloc.get_traced_memory()[0] if tracemalloc.is_tracing() else 0
            __init(self, *a, **k)
            after = tracemalloc.get_traced_memory()[0] if tracemalloc.is_tracing() else 0
            stages["result frames"] = stages.get("result frames", 0) + after - before
        cls.__init__ = init_wrapper
    return comp


def child(args) -> dict:
    import warnings

    import numpy as np  # noqa: F401
    import weir
    warnings.simplefilter("ignore")
    df = make_panel(args.T, args.N, args.density, args.seed)
    prog = build(args.case, args.N)
    eng = args.engine
    stages: dict = {}
    if args.trace:
        import tracemalloc
        _instrument(stages)
        tracemalloc.start()
        base = tracemalloc.get_traced_memory()[0]
        t0 = time.perf_counter()
        res = prog.backtest(df, engine=eng)
        elapsed = time.perf_counter() - t0
        cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        out = {"traced_peak": peak - base, "traced_kept": cur - base, "stages": stages}
    else:
        _reset_hwm()
        r0, _ = _rss()
        t0 = time.perf_counter()
        res = prog.backtest(df, engine=eng)
        elapsed = time.perf_counter() - t0
        _, hwm = _rss()
        out = {"rss_peak": hwm, "rss_before": r0}
    out.update(T=args.T, N=args.N, R=len(df), case=args.case, engine=eng, seconds=elapsed,
               engine_name=weir.engine())
    del res
    return out


def run_case(case, engine, T, N, density, seed=0) -> dict:
    out = {}
    for trace in (False, True):
        cmd = [sys.executable, __file__, "--child", "--case", case, "--engine", engine, "--T", str(T), "--N", str(N),
               "--density", str(density), "--seed", str(seed)] + (["--trace"] if trace else [])
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(p.stderr)
        r = json.loads(p.stdout.strip().splitlines()[-1])
        if trace:
            out["traced_peak"], out["stages"] = r["traced_peak"], r["stages"]
        else:
            out.update(r)
    return out


def mb(x) -> str:
    return f"{x / 2**20:,.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--case", default=None)
    ap.add_argument("--engine", default="rust")
    ap.add_argument("--T", type=int, default=50_000)
    ap.add_argument("--N", type=int, default=200)
    ap.add_argument("--density", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None, help="append the results to this file")
    args = ap.parse_args()
    if args.child:
        print(json.dumps(child(args)))
        return
    cases = [args.case] if args.case else CASES
    rows = []
    print(f"T={args.T:,} N={args.N} density={args.density} engine={args.engine}")
    print("| case | R | time (s) | peak RSS added (MB) | traced peak (MB) | input grids | engine | output | result frames |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for case in cases:
        r = run_case(case, args.engine, args.T, args.N, args.density, args.seed)
        s = r["stages"]
        print(f"| {case} | {r['R']:,} | {r['seconds']:.2f} | {mb(r['rss_peak'] - r['rss_before'])} | {mb(r['traced_peak'])} | "
              f"{mb(s.get('input grids', 0))} | {mb(s.get('engine', 0))} | {mb(s.get('output', 0))} | "
              f"{mb(s.get('result frames', 0))} |", flush=True)
        rows.append(r)
    if args.json:
        with open(args.json, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
