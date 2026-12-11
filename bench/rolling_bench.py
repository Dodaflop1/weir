"""Benchmark of design 0019's rolling operators (D14): Weir against pandas and Polars.

    pip install -r bench/requirements.txt    # pandas, Polars
    python scripts/build_engine.py           # Weir's Rust engine
    python bench/rolling_bench.py            # 1M ticks; rewrites its section of bench/results.md
    python bench/rolling_bench.py --rows 10000000 --windows 20,200

Every new operator over count windows of 20, 200 and 2,000 ticks and over time
windows holding as many points (one tick a second: 20 s, 200 s, 2,000 s), on
prices on a cent grid (many ties) with 200 NaN. Weir's backtest is timed
against ``pandas.Series.rolling`` and Polars' ``rolling_*`` (``rolling_*_by``
for time windows, ``pl.rolling_cov`` / ``pl.rolling_corr``), and its live
cost per tick through Python (``update``) and inside the engine (``warmup``,
the row schedule in Rust).

Before anything is timed, every result is checked against an oracle (D12):
order statistics against pandas bit for bit (-0.0 and +0.0 equal), and
against Polars where Polars follows the same conventions; co-moments against
exact rational arithmetic on sampled windows, with the largest relative error
of Weir, pandas and Polars reported side by side (pandas is not the reference:
its raw sums drift); ``rolling_meandev`` and ``rolling_weighted`` against numpy
on sampled windows. A check that fails stops the run.

Fairness rules, as ``bench.py``: the same float64 data for everyone, one
thread (Polars pinned with POLARS_MAX_THREADS=1 unless set), best of
``--repeat`` runs (5 by default).
"""

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")  # before polars is imported

import argparse  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from fractions import Fraction  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

try:
    import polars as pl  # noqa: E402
except ImportError:  # pragma: no cover
    sys.exit("the benchmark needs Polars: pip install -r bench/requirements.txt")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

import weir  # noqa: E402
from weir import Ratio, Time, signal  # noqa: E402

assert weir.engine() == "rust", "build the engine first: python scripts/build_engine.py"
warnings.simplefilter("ignore")

SEC = 1_000_000


# --- data ---------------------------------------------------------------------------------------
def make_data(rows, seed=0):
    rng = np.random.default_rng(seed)
    x = np.round(100.0 + np.cumsum(rng.normal(0, 0.05, rows)), 2)            # a cent grid: many ties
    y = np.round(50.0 + 0.5 * (x - 100.0) + np.cumsum(rng.normal(0, 0.03, rows)), 2)
    for v in (x, y):
        v[rng.choice(rows, 100, replace=False)] = np.nan                     # 200 NaN in all
    t = (1_700_000_000 * SEC + np.arange(rows) * SEC).astype(np.float64)     # one tick a second
    return x, y, t


# --- the operators --------------------------------------------------------------------------------
OPS = ["median", "quantile", "rank", "cov", "corr", "slope", "meandev", "weighted"]


def weir_signal(op, n, timed):
    w = f"{n}s" if timed else n

    @signal
    def s(x: Ratio, y: Ratio, t: Time):
        kw = {"t": t} if timed else {}
        if op == "median":
            return weir.rolling_median(x, w, **kw)
        if op == "quantile":
            return weir.rolling_quantile(x, w, 0.9, **kw)
        if op == "rank":
            return weir.rolling_rank(x, w, **kw)
        if op == "cov":
            return weir.rolling_cov(x, y, w, **kw)
        if op == "corr":
            return weir.rolling_corr(x, y, w, **kw)
        if op == "slope":
            return weir.rolling_regression(y, w, x=x, **kw).slope
        if op == "meandev":
            return weir.rolling_meandev(x, n)
        return weir.rolling_weighted(x, list(np.arange(1.0, n + 1) / (n * (n + 1) / 2)))
    return s


def pandas_op(op, n, timed, x, y, t):
    idx = pd.to_datetime(t.astype(np.int64), unit="us") if timed else None
    sx, sy = pd.Series(x, index=idx), pd.Series(y, index=idx)
    w = f"{n}s" if timed else n
    if op == "median":
        return sx.rolling(w).median().to_numpy()
    if op == "quantile":
        return sx.rolling(w).quantile(0.9).to_numpy()
    if op == "rank":
        return sx.rolling(w).rank().to_numpy()
    if op == "cov":
        return sx.rolling(w).cov(sy).to_numpy()
    if op == "corr":
        return sx.rolling(w).corr(sy).to_numpy()
    if op == "slope":  # x's variance over the complete pairs, as the covariance has them
        return (sx.rolling(w).cov(sy) / sx.where(sy.notna()).rolling(w).var()).to_numpy()
    if op == "meandev":
        return sx.rolling(n).apply(lambda v: np.abs(v - v.mean()).mean(), raw=True).to_numpy()
    return None  # weighted: no pandas rolling form (numpy's convolve is its oracle below)


def polars_op(op, n, timed, x, y, t):
    sx = pl.Series(x, nan_to_null=True)
    sy = pl.Series(y, nan_to_null=True)
    if timed:
        if op not in ("median", "quantile", "rank"):
            return None  # Polars has no time-window covariance, correlation or regression
        df = pl.DataFrame({"x": sx, "t": pl.Series(t.astype(np.int64)).cast(pl.Datetime("us"))})
        e = {"median": pl.col("x").rolling_median_by("t", f"{n}s"),
             "quantile": pl.col("x").rolling_quantile_by("t", f"{n}s", quantile=0.9, interpolation="linear"),
             "rank": pl.col("x").rolling_rank_by("t", f"{n}s")}[op]
        return df.select(e).to_series().to_numpy().astype(np.float64)
    if op == "median":
        out = sx.rolling_median(n)
    elif op == "quantile":
        out = sx.rolling_quantile(0.9, interpolation="linear", window_size=n)
    elif op == "rank":
        out = sx.rolling_rank(n)
    elif op in ("cov", "corr", "slope"):
        df = pl.DataFrame({"x": sx, "y": sy})
        if op == "slope":  # x's variance over the complete pairs
            e = (pl.rolling_cov("x", "y", window_size=n)
                 / pl.when(pl.col("y").is_not_null()).then(pl.col("x")).rolling_var(n))
        else:
            e = (pl.rolling_cov if op == "cov" else pl.rolling_corr)("x", "y", window_size=n)
        out = df.select(e).to_series()
    else:
        return None
    return out.to_numpy().astype(np.float64)


# --- oracles --------------------------------------------------------------------------------------
def zeros_equal(a, b) -> bool:
    return bool(np.all((np.isnan(a) & np.isnan(b)) | (a == b)))


def window_of(i, n, timed, t):
    if timed:
        lo = int(np.searchsorted(t, t[i] - n * SEC, side="right"))
        return lo, i + 1
    return i + 1 - n, i + 1


def exact(op, xs, ys):
    """Exact covariance / correlation / slope of complete pairs, as a float."""
    pairs = [(Fraction(a), Fraction(b)) for a, b in zip(xs, ys) if not (math.isnan(a) or math.isnan(b))]
    k = len(pairs)
    if k < 2:
        return math.nan
    mx = sum(a for a, _ in pairs) / k
    my = sum(b for _, b in pairs) / k
    cxx = sum((a - mx) ** 2 for a, _ in pairs)
    cyy = sum((b - my) ** 2 for _, b in pairs)
    cxy = sum((a - mx) * (b - my) for a, b in pairs)
    if op == "cov":
        return float(cxy / (k - 1))
    if op == "slope":
        return float(cxy / cxx) if cxx else math.nan
    return float(cxy) / math.sqrt(float(cxx) * float(cyy)) if cxx and cyy else math.nan


def rel_error(got, want):
    if math.isnan(want) or math.isnan(got):
        return 0.0 if math.isnan(want) == math.isnan(got) else math.inf
    return abs(got - want) / max(abs(want), 1e-300)


def check(op, n, timed, x, y, t, got, pdv, plv, samples=60):
    """Stops the run on a failed check; returns the accuracy note for co-moments."""
    label = f"{op} {'time' if timed else 'count'} {n}"
    rng = np.random.default_rng(n)
    rows = rng.choice(np.arange(min(len(x) - 1, 3 * n), len(x)), samples, replace=False)
    if op in ("median", "quantile", "rank"):
        if not zeros_equal(got, pdv):
            raise SystemExit(f"{label}: Weir differs from pandas")
        return "= pandas, bit for bit"
    if op in ("cov", "corr", "slope"):
        errs = {"weir": 0.0, "pandas": 0.0, "polars": 0.0}
        for i in rows:
            lo, hi = window_of(int(i), n, timed, t)
            xs, ys = x[lo:hi], y[lo:hi]
            if not timed and (np.isnan(xs).any() or np.isnan(ys).any()):
                continue
            want = exact(op, xs, ys)
            for name, v in (("weir", got), ("pandas", pdv), ("polars", plv)):
                if v is not None:
                    errs[name] = max(errs[name], rel_error(v[i], want))
        if errs["weir"] > 1e-9:
            raise SystemExit(f"{label}: Weir's relative error {errs['weir']:.1e} against exact arithmetic")
        parts = [f"Weir {errs['weir']:.0e}", f"pandas {errs['pandas']:.0e}"]
        if plv is not None:
            parts.append(f"Polars {errs['polars']:.0e}")
        return "max rel. error vs exact: " + ", ".join(parts)
    w = np.arange(1.0, n + 1) / (n * (n + 1) / 2)
    for i in rows:
        v = x[i + 1 - n:i + 1]
        if np.isnan(v).any():
            continue
        want = np.abs(v - v.mean()).mean() if op == "meandev" else float(np.dot(w, v))
        if rel_error(got[i], want) > 1e-12:
            raise SystemExit(f"{label}: Weir differs from numpy at row {i}")
    return "= numpy to 1e-12"


# --- timing ---------------------------------------------------------------------------------------
def best(fn, repeat):
    times, out = [], None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return min(times), out


def fmt_ms(s):
    return "—" if s is None else f"{s * 1e3:,.0f} ms"


def run(rows, windows, repeat, live_ticks):
    x, y, t = make_data(rows)
    cols = {"x": x, "y": y, "t": t}
    lines = []
    for timed in (False, True):
        for op in OPS:
            if timed and op in ("meandev", "weighted"):
                continue  # count windows only (§3.3, §3.4)
            for n in windows:
                if op == "meandev" and n > 200:
                    continue  # O(n) per tick, and pandas' `apply` takes minutes
                s = weir_signal(op, n, timed)
                tw, got = best(lambda: np.asarray(s.backtest(cols), dtype=np.float64), repeat)
                tp, pdv = best(lambda: pandas_op(op, n, timed, x, y, t), 1 if op == "meandev" else repeat)
                tq, plv = best(lambda: polars_op(op, n, timed, x, y, t), repeat)
                note = check(op, n, timed, x, y, t, got, pdv, plv)
                if op in ("median", "quantile", "rank") and plv is not None and not zeros_equal(got, plv):
                    note += "; Polars differs (its NaN handling)"
                faster = min(v for v in (tp if pdv is not None else None, tq if plv is not None else None)
                             if v is not None) if (pdv is not None or plv is not None) else None
                ratio = "" if faster is None else f"{faster / tw:.1f}×"
                lines.append(f"| {op} | {'time ' + str(n) + ' s' if timed else n} | {fmt_ms(tw)} | "
                             f"{fmt_ms(tp if pdv is not None else None)} | {fmt_ms(tq if plv is not None else None)} | "
                             f"{ratio} | {note} |")
                print(lines[-1], flush=True)
    live = []
    for op in OPS:
        n = 20
        s = weir_signal(op, n, False)
        stream = s.live()
        k = min(live_ticks, rows)
        t0 = time.perf_counter()
        for i in range(k):
            stream.update(x[i], y[i], t[i])
        per_py = (time.perf_counter() - t0) / k
        engine, _ = best(lambda: s.live().warmup(**cols), max(1, repeat // 2))
        live.append(f"| {op} | 20 | {per_py * 1e6:.1f} µs | {engine / rows * 1e9:.0f} ns |")
        print(live[-1], flush=True)
    return lines, live


def write_results(rows, repeat, lines, live):
    """Write (or rewrite) this run's section of results.md: one section per number of ticks."""
    BEGIN, END = f"<!-- rolling_bench {rows}:begin -->", f"<!-- rolling_bench {rows}:end -->"
    table = [BEGIN, "",
             f"## Rolling order statistics, co-moments and filters (design 0019), {rows:,} ticks", "",
             f"Generated by `python bench/rolling_bench.py` ({rows:,} ticks, one a second, prices on a cent grid "
             f"with 200 NaN; best of {repeat}; one thread). Python {platform.python_version()}, pandas "
             f"{pd.__version__}, Polars {pl.__version__}, {platform.machine()}, {os.cpu_count()} CPUs.", "",
             "Backtest of the whole column. \"Faster\" is the faster of pandas and Polars divided by Weir "
             "(above 1: Weir is faster). \"—\": the library has no such operator (Polars has no time-window "
             "covariance, correlation or regression, and no mean deviation or weighted sum; pandas has no "
             "weighted sum, and its mean deviation is a Python `apply`, timed once).", "",
             "| op | window | Weir | pandas | Polars | faster | check |", "|---|---|---:|---:|---:|---:|---|",
             *lines, "",
             "Live, per tick: through Python (`update`, one call per tick) and inside the engine (the row schedule "
             "in Rust, `warmup` over the whole column).", "",
             "| op | window | `update` | in the engine |", "|---|---|---:|---:|", *live, "", END]
    path = os.path.join(HERE, "results.md")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    block = "\n".join(table)
    if BEGIN in text:
        text = re.sub(re.escape(BEGIN) + ".*?" + re.escape(END), lambda _: block, text, flags=re.S)
    else:
        text = text.rstrip("\n") + "\n\n" + block + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--windows", default="20,200,2000")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--live-ticks", type=int, default=100_000)
    ap.add_argument("--no-write", action="store_true", help="print the tables without touching results.md")
    a = ap.parse_args()
    lines, live = run(a.rows, [int(w) for w in a.windows.split(",")], a.repeat, a.live_ticks)
    if not a.no_write:
        write_results(a.rows, a.repeat, lines, live)


if __name__ == "__main__":
    main()
