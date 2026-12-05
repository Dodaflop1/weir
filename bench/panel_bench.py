"""Panel benchmark (design 0004, phase 3): a cross-sectional momentum signal
over 100 to 500 instruments, on Weir's Rust engine, Weir's Python reference
engine and the pandas ``groupby`` code a competent pandas user would write.

    python scripts/build_engine.py
    python bench/panel_bench.py            # rewrites the panel table in bench/results.md
    python bench/panel_bench.py --quick    # smaller panels, prints only

The signal is a 20-bar momentum, z-scored across the instruments present at
each timestamp: ``cs_zscore(close / lag(close, 20) - 1)``. The panels are
daily bars with listings, delistings and missing bars (about 10% of cells
absent), in a long frame indexed by (timestamp, instrument).

Before anything is timed, the three results are checked: Weir's two engines
bit for bit, and pandas to 1e-12 (it sums each cross-section in its own
order). Timings are medians of several runs (one run for the Python engine,
which takes seconds), single-threaded, and include everything each user
would run: for Weir, ``signal.backtest(df)`` from the long frame to the
result Series; for pandas, the ``groupby`` expressions.
"""

import os
import platform
import re
import statistics
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

import weir  # noqa: E402
from weir import Orders, Price, Ratio, cs_zscore, lag, panel, signal, strategy, units, where  # noqa: E402

assert weir.engine() == "rust", "build the engine first: python scripts/build_engine.py"

LOOKBACK = 20


@signal
def xs_momentum(close: Price) -> Ratio:
    return cs_zscore(close / lag(close, LOOKBACK) - 1.0)


def xs_strategy(n: int):
    """A panel strategy on the same momentum: long the top z-scores, short the bottom, one sleeve each."""
    @strategy(size=units(10), capital=1_000_000.0, sleeves=n)
    def xs_momentum_strategy(open: Price, high: Price, low: Price, close: Price) -> Orders:
        z = cs_zscore(close / lag(close, LOOKBACK) - 1.0)
        return Orders(entry=where(z > 1.0, 1.0, where(z < -1.0, -1.0, 0.0)), exit=(z > -0.5) & (z < 0.5))

    return xs_momentum_strategy


def with_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"].to_numpy()
    return df.assign(open=close * 0.999, high=close * 1.01, low=close * 0.99)


def xs_momentum_pd(df: pd.DataFrame) -> pd.Series:
    """The same signal in pandas: each instrument's own 20-bar momentum, then a z-score per timestamp."""
    close = df["close"]
    mom = close / close.groupby(level=1).shift(LOOKBACK) - 1.0
    by_t = mom.groupby(level=0)
    return (mom - by_t.transform("mean")) / by_t.transform("std")


def make_panel(n: int, T: int, seed: int = 0) -> pd.DataFrame:
    """Daily bars for `n` instruments over `T` days: a quarter list late, a quarter delist early, 3% of bars missing."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2015-01-02", periods=T)
    start = np.where(rng.random(n) < 0.25, rng.integers(0, T // 2, n), 0)
    end = np.where(rng.random(n) < 0.25, rng.integers(T // 2, T, n), T)
    t_idx, i_idx = [], []
    for j in range(n):
        keep = np.arange(start[j], end[j])
        keep = keep[rng.random(len(keep)) >= 0.03]
        t_idx.append(keep)
        i_idx.append(np.full(len(keep), j))
    t_idx, i_idx = np.concatenate(t_idx), np.concatenate(i_idx)
    order = np.lexsort((i_idx, t_idx))  # timestamp-major, as data usually arrives
    t_idx, i_idx = t_idx[order], i_idx[order]
    names = np.array([f"S{j:04d}" for j in range(n)], dtype=object)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.02, (T, n)), axis=0))[t_idx, i_idx]
    index = pd.MultiIndex.from_arrays([days[t_idx], names[i_idx]], names=["date", "symbol"])
    return pd.DataFrame({"close": close}, index=index)


def median_time(fn, repeat):
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def check(df):
    rust = xs_momentum.backtest(df, engine="rust").to_numpy()
    py = xs_momentum.backtest(df, engine="python").to_numpy()
    pdz = xs_momentum_pd(df).to_numpy()
    assert np.array_equal(rust.view(np.uint64), py.view(np.uint64)) or (
        np.array_equal(np.isnan(rust), np.isnan(py)) and np.array_equal(rust[~np.isnan(rust)], py[~np.isnan(py)])), \
        "Weir's engines disagree"
    assert np.array_equal(np.isnan(rust), np.isnan(pdz)), "NaN positions differ from pandas"
    ok = ~np.isnan(rust)
    err = np.max(np.abs(rust[ok] - pdz[ok]) / np.maximum(1.0, np.abs(pdz[ok]))) if ok.any() else 0.0
    assert err <= 1e-12, f"pandas differs by {err:g}"
    return err


def engine_only(df):
    """The Rust engine's own time: `Program::backtest_panel` on the laid-out grid, without the
    long-frame bookkeeping."""
    long = panel.from_long(df, {})
    g = panel.grid(long)
    grids = [panel.lay_out(g, np.asarray(long.src["close"], dtype=float))]
    program = xs_momentum._program(weir.engine_rust)
    return median_time(lambda: program.batch_panel(grids, g.presence, g.rows), 7)


def live_per_cross_section(df, n_rows=200):
    """One cross-section per `update` through the C ABI (`weir_stream_update_panel`), from Python."""
    long = panel.from_long(df, {})
    g = panel.grid(long)
    grid = panel.lay_out(g, np.asarray(long.src["close"], dtype=float))
    T, N = g.presence.shape
    stream = xs_momentum._program(weir.engine_rust).panel_stream()
    warm = T - n_rows
    for t in range(warm):
        stream.update(grid[t].reshape(N, 1), g.presence[t])
    t0 = time.perf_counter()
    for t in range(warm, T):
        stream.update(grid[t].reshape(N, 1), g.presence[t])
    return (time.perf_counter() - t0) / n_rows


def machine():
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            cpu = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    try:
        rustc = subprocess.run(["rustc", "--version"], capture_output=True, text=True).stdout.split()[1]
    except (OSError, IndexError):
        rustc = "?"
    return (f"{platform.system()} {platform.release()}, {cpu} ({os.cpu_count()} logical CPUs), "
            f"Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, "
            f"weir {weir.__version__} (rustc {rustc})")


def fmt_ratio(r):
    return f"{r:,.1f}× faster" if r >= 1 else f"{1 / r:.1f}× slower"


def fmt_ms(t):
    return f"{t * 1e3:,.0f} ms" if t >= 1 else f"{t * 1e3:.1f} ms"


def main():
    quick = "--quick" in sys.argv[1:]
    sizes = [(100, 250), (100, 2520), (500, 2520)] if not quick else [(50, 200), (200, 400)]
    rows = []
    for n, T in sizes:
        df = make_panel(n, T)
        err = check(df)
        rust = median_time(lambda: xs_momentum.backtest(df, engine="rust"), 7)
        py = median_time(lambda: xs_momentum.backtest(df, engine="python"), 1)
        pdt = median_time(lambda: xs_momentum_pd(df), 7)
        core = engine_only(df)
        live = live_per_cross_section(df, min(200, T // 2))
        strat, ohlc = xs_strategy(n), with_ohlc(df)
        strat_t = median_time(lambda: strat.backtest(ohlc), 3)
        rows.append((n, T, len(df), rust, core, py, pdt, err, live, strat_t))
        print(f"{n} instruments x {T} days ({len(df):,} rows): weir rust {fmt_ms(rust)} (engine {fmt_ms(core)}), "
              f"weir python {fmt_ms(py)}, pandas {fmt_ms(pdt)}, max rel err vs pandas {err:.1e}, "
              f"live {live * 1e6:.1f} us per cross-section, strategy {fmt_ms(strat_t)}")
    lines = [
        "<!-- generated by bench/panel_bench.py: everything between these markers is rewritten -->",
        "",
        f"Machine: {machine()}.",
        "",
        "| Instruments × days | Rows | Weir, Rust engine | of which the engine | Weir, Python engine "
        "| pandas `groupby` "
        "| Weir (Rust) vs pandas | engine alone vs pandas | Rust vs Python engine | Live, per cross-section "
        "| Panel strategy, Rust engine |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n, T, R, rust, core, py, pdt, err, live, strat_t in rows:
        lines.append(f"| {n} × {T:,} | {R:,} | {fmt_ms(rust)} | {fmt_ms(core)} | {fmt_ms(py)} | {fmt_ms(pdt)} "
                     f"| {fmt_ratio(pdt / rust)} | {fmt_ratio(pdt / core)} | {fmt_ratio(py / rust)} "
                     f"| {live * 1e6:.0f} µs | {fmt_ms(strat_t)} |")
    lines += ["", "<!-- end generated -->"]
    if quick:
        print("\n".join(lines))
        return
    path = os.path.join(HERE, "results.md")
    old = open(path, encoding="utf-8").read()
    pat = re.compile(re.escape(lines[0]) + r".*?<!-- end generated -->", re.S)
    block = "\n".join(lines)
    new = pat.sub(lambda _: block, old) if pat.search(old) else old.rstrip() + "\n\n" + block + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(new)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
