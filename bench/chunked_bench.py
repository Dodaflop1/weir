"""Backtests read from Parquet in chunks (design 0032, §5): time per row and peak memory against the whole backtest.

    python scripts/build_engine.py
    python bench/chunked_bench.py single 10000000              # one instrument, 10M rows
    python bench/chunked_bench.py single 1000000000 --chunk 1000000
    python bench/chunked_bench.py panel 5000 250               # 5,000 instruments x 250 days of 390 one-minute bars

The data is generated once into ``--cache`` (outside the repository; 1B rows take about 33 GB). Every case runs in a
process of its own, which reports the time, the reading included, the peak RSS the backtest added to the imports,
and what ``trades`` and ``stats()`` give. ``whole`` is ``backtest(pd.read_parquet(path, columns=...))``, run when
``--whole`` rows or fewer; ``--hash`` runs each case again and compares a SHA-256 of every per-row output.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, os.path.join(HERE, "..", "case-studies", "tradingview-strategies"))
BLOCK = 1_000_000
INPUTS = {"zscore_100": ["close"], "ut_bot": ["high", "low", "close"], "strategy": ["open", "high", "low", "close"],
          "cs_signal": ["close"], "panel_strategy": ["open", "high", "low", "close"]}
CASES = {"single": ["zscore_100", "ut_bot", "strategy"], "panel": ["cs_signal", "panel_strategy"]}


# --- the data ---------------------------------------------------------------------------------------------------
def bars(rng, close0, n, step):
    """``n`` bars that continue a walk at ``close0``."""
    import numpy as np
    close = close0 * np.exp(np.cumsum(rng.normal(0, step, n)))
    prev = np.r_[close0, close[:-1]]
    high = np.maximum(prev, close) * (1 + np.abs(rng.normal(0, step, n)))
    low = np.minimum(prev, close) * (1 - np.abs(rng.normal(0, step, n)))
    return prev, high, low, close


def write(path, frames_):
    """One Parquet file from frames that continue each other, a row group each."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    writer = None
    for df in frames_:
        table = pa.Table.from_pandas(df)
        if writer is None:
            writer = pq.ParquetWriter(path + ".partial", table.schema)
        writer.write_table(table)
    writer.close()
    os.replace(path + ".partial", path)


def single(rows):
    """One instrument: ``rows`` bars a second apart, around 100 (each block pulls back towards it)."""
    import numpy as np
    import pandas as pd
    close = 100.0
    for k in range(0, rows, BLOCK):
        n = min(BLOCK, rows - k)
        rng = np.random.default_rng(k)
        o, h, lo, c = bars(rng, close, n, 2e-4)
        c0 = c[-1]
        close = 100.0 * (c0 / 100.0) ** 0.5
        index = pd.DatetimeIndex(np.datetime64("1990-01-01T00:00:00", "us") + np.arange(k, k + n) * 1_000_000,
                                 name="t")
        yield pd.DataFrame({"open": o, "high": h, "low": lo, "close": c}, index=index)


def panel(lanes, days, minutes=390):
    """``lanes`` instruments' one-minute bars, a row group a day: one in five lists or delists inside the sample, and
    2% of the bars are missing."""
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(1)
    names = np.array([f"S{j:05d}" for j in range(lanes)], dtype=object)
    start = np.where(rng.random(lanes) < 0.1, rng.integers(0, days, lanes), 0)
    end = np.where(rng.random(lanes) < 0.1, rng.integers(1, days + 1, lanes), days)
    px = 20.0 + 100.0 * rng.random(lanes)
    dates = pd.bdate_range("2024-01-02", periods=days)
    for d in range(days):
        live = np.flatnonzero((start <= d) & (d < end))
        step = np.exp(rng.normal(0, 5e-4, (minutes, len(live))))
        close = px[live] * np.cumprod(step, axis=0)
        open_ = np.vstack([px[live], close[:-1]])
        px[live] = close[-1]
        high = np.maximum(open_, close) * 1.0003
        low = np.minimum(open_, close) * 0.9997
        here = rng.random(close.shape) >= 0.02
        t, j = np.nonzero(here)
        times = (dates[d] + pd.Timedelta("14:30:00") + pd.to_timedelta(np.arange(minutes), unit="min")).as_unit("us")
        index = pd.MultiIndex(levels=[times, names], codes=[t, live[j]], names=["t", "instrument"])
        yield pd.DataFrame({"open": open_[here], "high": high[here], "low": low[here], "close": close[here]},
                           index=index)


# --- the programs -------------------------------------------------------------------------------------------------
def build(case, lanes):
    from weir import (Costs, Orders, Price, Ratio, cs_zscore, ema, from_entry, lag, notional, rolling_mean, signal,
                      strategy, where, zscore)
    if case == "ut_bot":
        from ut_bot import ut_bot
        return ut_bot
    if case == "zscore_100":
        @signal
        def zscore_100(close: Price) -> Ratio:
            return zscore(close, 100)
        return zscore_100
    if case == "cs_signal":
        @signal
        def cs_signal(close: Price) -> Ratio:
            return cs_zscore(close / lag(close, 20) - 1.0)
        return cs_signal

    if case == "panel_strategy":
        def slow(open: Price, high: Price, low: Price, close: Price) -> Orders:  # a few trades a month on minute bars
            f, s = ema(close, 390), ema(close, 1950)
            return Orders(entry=where(f > s * 1.002, 1.0, where(f < s * 0.998, -1.0, 0.0)), stop=from_entry(-0.02),
                          exit=abs(f - s) < 0.0002 * s)
        return strategy(size=notional(5_000), costs=Costs(commission_pct=0.001), capital=10_000.0 * lanes,
                        sleeves=lanes)(slow)

    def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
        a = rolling_mean(high - low, 14)
        up, dn = close > ema(close, 100) + 2 * a, close < ema(close, 100) - 2 * a
        return Orders(entry=where(up, 1.0, where(dn, -1.0, 0.0)), stop=from_entry(-0.01),
                      exit=abs(close - ema(close, 20)) < 0.1 * a)
    return strategy(size=notional(5_000), costs=Costs(commission_pct=0.001), capital=10_000.0)(trend)


# --- one case, in its own process ------------------------------------------------------------------------------------
def peak():
    with open("/proc/self/status") as f:
        return next(int(x.split()[1]) * 1024 for x in f if x.startswith("VmHWM"))


def run(case, path, chunk, lanes, digest):
    import warnings

    import pandas as pd
    import pyarrow.parquet  # noqa: F401

    import weir
    from weir import chunked
    warnings.simplefilter("ignore")
    prog = build(case, lanes)
    hashes = []

    def take(self, chunk_, out):
        hashes.extend(hashlib.sha256() for _ in range(len(out) - len(hashes)))
        for h, c in zip(hashes, out):
            h.update(memoryview(c.copy()))
    if digest:  # every per-row output through the hashes instead of into memory
        chunked._Rows.take, chunked._Run._outputs = take, lambda self: None
    weir.engine()
    before = peak()
    t0 = time.perf_counter()
    if chunk:
        res = prog.backtest(weir.read_parquet(path, chunk_rows=chunk), keep=digest)
    else:
        res = prog.backtest(pd.read_parquet(path, columns=INPUTS[case]))
    seconds = time.perf_counter() - t0
    out = {"seconds": seconds, "peak": peak() - before, "before": before}
    if digest and not chunk:
        frame = res if isinstance(res, pd.Series) else res.bars
        cols = [frame] if isinstance(frame, pd.Series) else [frame[c] for c in frame.columns]
        hashes = [hashlib.sha256(memoryview(c.to_numpy().copy())) for c in cols]
    if digest:
        assert hashes, "nothing was hashed"
        out["hash"] = hashlib.sha256("".join(h.hexdigest() for h in hashes).encode()).hexdigest()[:16]
    if hasattr(res, "trades"):
        t0 = time.perf_counter()
        stats = res.stats()
        out |= {"trades": len(res.trades), "stats": hashlib.sha256(repr(stats).encode()).hexdigest()[:16],
                "pnl": float(res.trades["pnl"].sum()), "stats_seconds": time.perf_counter() - t0}
    print(json.dumps(out))


def child(case, path, chunk, lanes, digest=False):
    cmd = [sys.executable, os.path.abspath(__file__), "case", case, path, str(chunk), str(lanes)]
    got = subprocess.run(cmd + (["--hash"] if digest else []), capture_output=True, text=True)
    if got.returncode:
        raise SystemExit(got.stderr)
    return json.loads(got.stdout.splitlines()[-1])


def bound(case, chunk, lanes):
    """D6's bound without the state, which is small here: the chunk's columns, in MB."""
    from weir import chunked
    return chunk * 8 * chunked._columns_per_row(build(case, lanes)) / 1e6


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["single", "panel", "case"])
    ap.add_argument("args", nargs="+")
    ap.add_argument("--cache", default=os.path.join(tempfile.gettempdir(), "weir-chunked-bench"))
    ap.add_argument("--chunk", type=int, nargs="*", default=[100_000, 1_000_000, 10_000_000])
    ap.add_argument("--whole", type=int, default=100_000_000, help="run the whole backtest up to this many rows")
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--repeat", type=int, default=1, help="the best time of this many runs")
    ap.add_argument("--hash", action="store_true")
    a = ap.parse_args()
    if a.what == "case":
        case, path, chunk, lanes = a.args
        run(case, path, int(chunk), int(lanes), a.hash)
        return
    os.makedirs(a.cache, exist_ok=True)
    sizes = [int(x) for x in a.args]
    lanes = sizes[0] if a.what == "panel" else 0
    path = os.path.join(a.cache, f"{a.what}-{'x'.join(a.args)}.parquet")
    if not os.path.exists(path):
        write(path, single(*sizes) if a.what == "single" else panel(*sizes))
    import pyarrow.parquet as pq
    rows = pq.read_metadata(path).num_rows
    print(f"{path}: {rows:,} rows, {os.path.getsize(path) / 1e9:.2f} GB\n")
    print("| program | run | time | ns/row | peak added | D6's columns | trades | same as whole |")
    print("|---|---|---:|---:|---:|---:|---:|---|", flush=True)
    for case in a.cases or CASES[a.what]:
        whole = None
        for chunk in ([0] if rows <= a.whole else []) + [c for c in a.chunk if c < rows]:
            got = min((child(case, path, chunk, lanes) for _ in range(a.repeat)), key=lambda g: g["seconds"])
            if a.hash:
                got["hash"] = child(case, path, chunk, lanes, True)["hash"]
            whole = got if not chunk else whole
            same = "" if whole is None or got is whole else "yes" if all(
                got.get(k) == whole.get(k) for k in ("hash", "trades", "stats", "pnl")) else "**NO**"
            print(f"| `{case}` | {f'chunks of {chunk:,}' if chunk else 'whole'} | {got['seconds']:.1f} s | "
                  f"{got['seconds'] / rows * 1e9:.0f} | {got['peak'] / 1e6:,.0f} MB | "
                  f"{f'{bound(case, chunk, lanes):,.0f} MB' if chunk else ''} | {got.get('trades', '')} | {same} |",
                  flush=True)


if __name__ == "__main__":
    main()
