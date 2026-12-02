"""Benchmarks: Weir vs pandas, on backtests and on live per-tick updates.

    python bench/bench.py            # writes bench/results.md

Each pandas version is the idiomatic vectorised implementation of the same
signal, and results are checked to agree before anything is timed.
"""

import os
import platform
import statistics
import sys
import time
from collections import deque

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import Price, Ratio, Volume, ema, rolling_mean, rolling_std, rolling_vwap, signal, zscore  # noqa: E402

assert weir.engine() == "rust", "build the engine first: python scripts/build_engine.py"


# ---------------------------------------------------------------- signals
@signal
def mean_rev(close: Price, vol: Volume) -> Ratio:
    z = (close - ema(close, 20)) / rolling_std(close, 20)
    return z.where(vol > rolling_mean(vol, 50))


def mean_rev_pd(df):
    c, v = df["close"], df["vol"]
    z = (c - c.ewm(span=20, adjust=False).mean()) / c.rolling(20).std()
    return z.where(v > v.rolling(50).mean())


@signal
def vwap_dev(close: Price, vol: Volume) -> Ratio:
    """Deviation from 100-tick VWAP, z-scored over 200 ticks."""
    return zscore(close / rolling_vwap(close, vol, 100) - 1.0, 200)


def vwap_dev_pd(df):
    c, v = df["close"], df["vol"]
    dev = c / ((c * v).rolling(100).sum() / v.rolling(100).sum()) - 1.0
    return (dev - dev.rolling(200).mean()) / dev.rolling(200).std()


SIGNALS = [("mean_rev", mean_rev, mean_rev_pd, 50), ("vwap_dev", vwap_dev, vwap_dev_pd, 300)]


def make_data(T, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 2e-4, T)))
    vol = rng.lognormal(5, 1, T)
    return pd.DataFrame({"close": close, "vol": vol})


def exact_at(name, df, idx):
    """Exact values at sampled ticks, from two-pass statistics on each window."""
    c, v = df["close"].to_numpy(), df["vol"].to_numpy()
    out = np.full(len(idx), np.nan)
    if name == "mean_rev":
        e = df["close"].ewm(span=20, adjust=False).mean().to_numpy()  # same recurrence as weir
        for j, i in enumerate(idx):
            w = c[i - 19:i + 1]
            mv = v[i - 49:i + 1].mean()
            if abs(v[i] - mv) < 1e-9 * mv:  # skip knife-edge mask decisions
                continue
            out[j] = (c[i] - e[i]) / np.std(w - w[0], ddof=1) if v[i] > mv else np.nan
    else:
        for j, i in enumerate(idx):
            dev = np.empty(200)
            for k, t in enumerate(range(i - 199, i + 1)):
                dev[k] = c[t] / (np.sum(c[t - 99:t + 1] * v[t - 99:t + 1]) / np.sum(v[t - 99:t + 1])) - 1.0
            out[j] = (dev[-1] - dev.mean()) / dev.std(ddof=1)
    return out


def max_rel_err(got, exact):
    m = np.isfinite(exact)
    return float(np.max(np.abs(got[m] - exact[m]) / np.abs(exact[m])))


def best_of(fn, repeat=5):
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


def per_tick(fn, n):
    t0 = time.perf_counter()
    for i in range(n):
        fn(i)
    return (time.perf_counter() - t0) / n


def main():
    rows_bt, rows_live = [], []
    for T in (100_000, 1_000_000, 10_000_000):
        df = make_data(T)
        arrays = {"close": df["close"].to_numpy(), "vol": df["vol"].to_numpy()}
        for name, sig, pdfn, _ in SIGNALS:
            # Correctness first: both against exact recomputation at 2,000 sampled ticks
            # (pandas is not used as the reference: its rolling std drifts on long series).
            expect = pdfn(df).to_numpy()
            got = sig.backtest(arrays)
            idx = np.sort(np.random.default_rng(T).choice(np.arange(400, T), 2_000, replace=False))
            exact = exact_at(name, df, idx)
            err_w, err_pd = max_rel_err(got[idx], exact), max_rel_err(expect[idx], exact)
            assert err_w < 1e-9, f"weir disagrees with exact recomputation: {err_w:.2e}"
            t_pd = best_of(lambda: pdfn(df))
            t_w = best_of(lambda: sig.backtest(arrays))
            rows_bt.append((name, T, t_pd, t_w, err_pd, err_w))
            print(f"backtest {name:9s} T={T:>10,}  pandas {t_pd * 1e3:8.1f} ms (err {err_pd:.1e})   "
                  f"weir {t_w * 1e3:8.1f} ms (err {err_w:.1e})   x{t_pd / t_w:5.1f}")

    # ---- live: one new tick arrives, produce the signal value for it
    df = make_data(200_000, seed=1)
    close, vol = df["close"].to_numpy(), df["vol"].to_numpy()
    for name, sig, pdfn, lookback in SIGNALS:
        warm = 5_000
        # Weir: O(1) update through the Python binding
        live = sig.live()
        live.warmup(close=close[:warm], vol=vol[:warm])
        n = 100_000
        t_w = per_tick(lambda i: live.update(close[warm + i], vol[warm + i]), n)

        # Weir: engine-only cost per tick (row schedule inside Rust, no Python call per tick)
        live2 = sig.live()
        t0 = time.perf_counter()
        live2.warmup(close=close, vol=vol)
        t_core = (time.perf_counter() - t0) / len(close)

        # pandas: keep a trailing buffer and recompute the signal on it each tick
        # (the buffer must be long enough for the EMA to have converged as well)
        buf_len = max(4 * lookback, 400)
        bc, bv = deque(close[:warm][-buf_len:], maxlen=buf_len), deque(vol[:warm][-buf_len:], maxlen=buf_len)

        def pd_tick(i):
            bc.append(close[warm + i])
            bv.append(vol[warm + i])
            return pdfn(pd.DataFrame({"close": bc, "vol": bv})).iat[-1]

        m = 2_000
        t_pd = per_tick(pd_tick, m)
        rows_live.append((name, t_pd, t_w, t_core))
        print(f"live     {name:9s}  pandas {t_pd * 1e6:9.1f} us/tick   weir {t_w * 1e6:6.2f} us/tick   "
              f"engine-only {t_core * 1e9:6.1f} ns/tick")

    # ---- write results
    cpu = platform.processor() or platform.machine()
    lines = [
        "# Benchmark results",
        "",
        f"Machine: {platform.system()} {platform.release()}, {cpu}, Python {platform.python_version()}, "
        f"numpy {np.__version__}, pandas {pd.__version__}. Best of 5 runs. Single thread.",
        "",
        "## Backtest (full history)",
        "",
        "Max relative error is measured against exact two-pass recomputation at 2,000 sampled ticks.",
        "",
        "| signal | ticks | pandas | weir | speed-up | pandas max rel. error | weir max rel. error |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, T, t_pd, t_w, e_pd, e_w in rows_bt:
        lines.append(f"| `{name}` | {T:,} | {t_pd * 1e3:.1f} ms | {t_w * 1e3:.1f} ms | {t_pd / t_w:.1f}x "
                     f"| {e_pd:.1e} | {e_w:.1e} |")
    lines += [
        "",
        "## Live (one new tick -> one signal value)",
        "",
        "pandas has no incremental mode, so the usual approach is to recompute the signal on a trailing "
        "buffer every tick. Weir updates O(1) state.",
        "",
        "| signal | pandas (recompute buffer) | weir via Python | weir engine only |",
        "|---|---:|---:|---:|",
    ]
    for name, t_pd, t_w, t_core in rows_live:
        lines.append(f"| `{name}` | {t_pd * 1e6:,.0f} µs | {t_w * 1e6:.2f} µs | {t_core * 1e9:.0f} ns |")
    out = os.path.join(os.path.dirname(__file__), "results.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
