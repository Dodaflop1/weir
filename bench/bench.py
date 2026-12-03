"""Benchmarks: Weir vs pandas, Polars and Numba, on backtests and on live per-tick updates.

    pip install -r bench/requirements.txt    # benchmark-only: pandas, polars, pyarrow, numba
    python scripts/build_engine.py           # Weir's Rust engine
    python bench/bench.py                    # rewrites the tables in bench/results.md

Polars, pyarrow and Numba are needed only here; they are not dependencies of
Weir (which reads Polars and Arrow input through its optional extras).

Each competitor is written the way a competent user of that library would
write it: pandas and Polars use their vectorised rolling / ewm expressions,
Numba uses one ``@njit`` loop over O(1) per-tick state (ring buffers, running
sums, Welford variance), which also serves as its live update. Before anything
is timed, every implementation is checked: continuous outputs against exact
two-pass recomputation at sampled ticks, discrete outputs (+1/-1/0 signals,
booleans) for exact agreement with every other implementation, and the UT Bot
stop against a line-by-line transcription of the Pine script.

Fairness rules: same float64 data for everyone, Numba's JIT is warmed (and its
compile time reported separately), every timing is the median of several runs,
and everything runs on one thread: Polars is pinned with POLARS_MAX_THREADS=1
unless you set that variable yourself (Weir, Numba and pandas are single-threaded).
"""

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")  # must be set before polars is imported

import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import deque  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

try:
    import numba  # noqa: E402
    import polars as pl  # noqa: E402
    import pyarrow as pa  # noqa: E402
    from numba import njit  # noqa: E402
except ImportError as e:  # pragma: no cover
    sys.exit(f"{e}\nthe benchmark needs its own extras: pip install -r bench/requirements.txt")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, os.path.join(HERE, "..", "case-studies", "tradingview-strategies"))

import weir  # noqa: E402
from weir import (Bool, Price, Ratio, Volume, ema, fillna, lag, rolling_mean, rolling_std, rolling_vwap,  # noqa: E402
                  signal, where, zscore)
from ut_bot import pine_reference, ut_bot  # noqa: E402  (the case study's Weir port and Pine transcription)

assert weir.engine() == "rust", "build the engine first: python scripts/build_engine.py"

NAN = np.nan


# =================================================================== Weir signals
@signal
def mean_rev(close: Price, vol: Volume) -> Ratio:
    z = (close - ema(close, 20)) / rolling_std(close, 20)
    return z.where(vol > rolling_mean(vol, 50))


@signal
def vwap_dev(close: Price, vol: Volume) -> Ratio:
    """Deviation from 100-tick VWAP, z-scored over 200 ticks."""
    return zscore(close / rolling_vwap(close, vol, 100) - 1.0, 200)


@signal
def zscore_100(close: Price) -> Ratio:
    """Plain rolling z-score of the price over 100 ticks."""
    return zscore(close, 100)


@signal
def ema_cross(close: Price) -> Ratio:
    """+1 when EMA(12) crosses above EMA(26), -1 when it crosses below, else 0."""
    f, s = ema(close, 12), ema(close, 26)
    up = (f > s) & (lag(f, 1) <= lag(s, 1))
    down = (f < s) & (lag(f, 1) >= lag(s, 1))
    return fillna(where(up, 1.0, where(down, -1.0, 0.0)), 0.0)


@signal
def bands(close: Price, vol: Volume) -> {"z": Ratio, "entry": Bool, "exit": Bool, "ma": Price}:
    """Four outputs from one program (shared rolling mean / std)."""
    ma = rolling_mean(close, 20)
    z = (close - ma) / rolling_std(close, 20)
    return {"z": z, "entry": (z < -2.0) & (vol > rolling_mean(vol, 20)), "exit": abs(z) < 0.5, "ma": ma}


# ut_bot (ATR trailing stop written with `scan`) is imported from the case study.


# =================================================================== pandas
# Each returns a (k, T) float64 array: one row per output.
def mean_rev_pd(df):
    c, v = df["close"], df["vol"]
    z = (c - c.ewm(span=20, adjust=False).mean()) / c.rolling(20).std()
    return z.where(v > v.rolling(50).mean()).to_numpy()[None]


def vwap_dev_pd(df):
    c, v = df["close"], df["vol"]
    dev = c / ((c * v).rolling(100).sum() / v.rolling(100).sum()) - 1.0
    return ((dev - dev.rolling(200).mean()) / dev.rolling(200).std()).to_numpy()[None]


def zscore_100_pd(df):
    c = df["close"]
    return ((c - c.rolling(100).mean()) / c.rolling(100).std()).to_numpy()[None]


def ema_cross_pd(df):
    c = df["close"]
    f, s = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    up = (f > s) & (f.shift() <= s.shift())
    down = (f < s) & (f.shift() >= s.shift())
    return np.where(up, 1.0, np.where(down, -1.0, 0.0))[None]


def bands_pd(df):
    c, v = df["close"], df["vol"]
    ma = c.rolling(20).mean()
    z = (c - ma) / c.rolling(20).std()
    ok = z.notna()
    entry = ((z < -2.0) & (v > v.rolling(20).mean())).astype(float).where(ok)
    exit_ = (z.abs() < 0.5).astype(float).where(ok)
    return np.vstack([z.to_numpy(), entry.to_numpy(), exit_.to_numpy(), ma.to_numpy()])


def ut_bot_loop(df):
    """No vectorised form exists (the stop depends on its own previous value),
    so pandas and Polars users fall back to a Python loop: the Pine transcription."""
    return pine_reference(df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy())[None]


# =================================================================== Polars
C, V = pl.col("close"), pl.col("vol")


def _pl(df, *exprs):
    return df.select(*exprs).to_numpy().T  # nulls become NaN in a float64 array


def mean_rev_pl(df):
    z = (C - C.ewm_mean(span=20, adjust=False)) / C.rolling_std(20)
    return _pl(df, pl.when(V > V.rolling_mean(50)).then(z).alias("x"))


def vwap_dev_pl(df):
    dev = C / ((C * V).rolling_sum(100) / V.rolling_sum(100)) - 1.0
    return _pl(df, ((dev - dev.rolling_mean(200)) / dev.rolling_std(200)).alias("x"))


def zscore_100_pl(df):
    return _pl(df, ((C - C.rolling_mean(100)) / C.rolling_std(100)).alias("x"))


def ema_cross_pl(df):
    f, s = C.ewm_mean(span=12, adjust=False), C.ewm_mean(span=26, adjust=False)
    up = (f > s) & (f.shift(1) <= s.shift(1))
    down = (f < s) & (f.shift(1) >= s.shift(1))
    return _pl(df, pl.when(up).then(1.0).when(down).then(-1.0).otherwise(0.0).alias("x"))


def bands_pl(df):
    ma = C.rolling_mean(20)
    z = (C - ma) / C.rolling_std(20)
    ok = z.is_not_null()
    return _pl(df, z.alias("z"),
               pl.when(ok).then(((z < -2.0) & (V > V.rolling_mean(20))).cast(pl.Float64)).alias("entry"),
               pl.when(ok).then((z.abs() < 0.5).cast(pl.Float64)).alias("exit"),
               ma.alias("ma"))


# =================================================================== Numba
# Streaming kernels: state lives in a float64 vector `s` plus ring buffers, and
# `*_step` consumes one tick. The batch function is a jitted loop over the same
# step, so batch and live share code (as they do in Weir). Inputs are assumed
# NaN-free (the benchmark data has no gaps); Weir's kernels also handle NaNs.
@njit(cache=False)
def _ema(s, o, alpha, x):
    if s[o + 1] == 0.0:
        s[o], s[o + 1] = x, 1.0
    else:
        s[o] = (1.0 - alpha) * s[o] + alpha * x
    return s[o]


@njit(cache=False)
def _rvar(buf, s, o, x):
    """Sliding-window mean and sample variance (Welford add / replace). NaN until full."""
    w = buf.size
    n, h, mean, m2 = s[o], int(s[o + 1]), s[o + 2], s[o + 3]
    if n < w:
        buf[h] = x
        n += 1.0
        d = x - mean
        mean += d / n
        m2 += d * (x - mean)
    else:
        y = buf[h]
        buf[h] = x
        d = x - y
        old = mean
        mean += d / w
        m2 += d * (x - mean + y - old)
    s[o], s[o + 1], s[o + 2], s[o + 3] = n, (h + 1) % w, mean, m2
    if n < w:
        return NAN, NAN
    return mean, max(m2, 0.0) / (w - 1)


@njit(cache=False)
def _rsum(buf, s, o, x):
    """Sliding-window running sum. NaN until full."""
    w = buf.size
    n, h = s[o], int(s[o + 1])
    if n < w:
        n += 1.0
    else:
        s[o + 2] -= buf[h]
    buf[h] = x
    s[o + 2] += x
    s[o], s[o + 1] = n, (h + 1) % w
    return s[o + 2] if n == w else NAN


# ---- mean_rev
def mean_rev_new():
    return np.zeros(9), np.zeros(20), np.zeros(50)


@njit(cache=False)
def mean_rev_step(s, bc, bv, c, v):
    e = _ema(s, 0, 2.0 / 21.0, c)
    _, var = _rvar(bc, s, 2, c)
    sv = _rsum(bv, s, 6, v)
    z = (c - e) / math.sqrt(var)
    return z if v > sv / 50.0 else NAN


@njit(cache=False)
def mean_rev_nb(c, v, s, bc, bv):
    out = np.empty(c.size)
    for i in range(c.size):
        out[i] = mean_rev_step(s, bc, bv, c[i], v[i])
    return out


# ---- vwap_dev
def vwap_dev_new():
    return np.zeros(10), np.zeros(100), np.zeros(100), np.zeros(200)


@njit(cache=False)
def vwap_dev_step(s, bcv, bv, bd, c, v):
    scv = _rsum(bcv, s, 0, c * v)
    sv = _rsum(bv, s, 3, v)
    if math.isnan(scv):
        return NAN
    dev = c / (scv / sv) - 1.0
    mean, var = _rvar(bd, s, 6, dev)
    return (dev - mean) / math.sqrt(var)


@njit(cache=False)
def vwap_dev_nb(c, v, s, bcv, bv, bd):
    out = np.empty(c.size)
    for i in range(c.size):
        out[i] = vwap_dev_step(s, bcv, bv, bd, c[i], v[i])
    return out


# ---- zscore_100
def zscore_100_new():
    return np.zeros(4), np.zeros(100)


@njit(cache=False)
def zscore_100_step(s, bc, c):
    mean, var = _rvar(bc, s, 0, c)
    return (c - mean) / math.sqrt(var)


@njit(cache=False)
def zscore_100_nb(c, s, bc):
    out = np.empty(c.size)
    for i in range(c.size):
        out[i] = zscore_100_step(s, bc, c[i])
    return out


# ---- ema_cross
def ema_cross_new():
    return (np.zeros(7),)


@njit(cache=False)
def ema_cross_step(s, c):
    f = _ema(s, 0, 2.0 / 13.0, c)
    sl = _ema(s, 2, 2.0 / 27.0, c)
    out = 0.0
    if s[6] == 1.0:
        if f > sl and s[4] <= s[5]:
            out = 1.0
        elif f < sl and s[4] >= s[5]:
            out = -1.0
    s[4], s[5], s[6] = f, sl, 1.0
    return out


@njit(cache=False)
def ema_cross_nb(c, s):
    out = np.empty(c.size)
    for i in range(c.size):
        out[i] = ema_cross_step(s, c[i])
    return out


# ---- ut_bot (KEY = 1, ATR period 10 -> Wilder alpha 0.1, as in the case study)
def ut_bot_new():
    return (np.array([0.0, 0.0, NAN, 0.0, NAN]),)  # atr, atr_seeded, prev_close, stop, prev_stop_out


@njit(cache=False)
def ut_bot_step(s, h, lo, c):
    pc = s[2]
    s[2] = c
    if math.isnan(pc):
        return 0.0  # no true range on the first bar
    tr = max(max(h - lo, abs(h - pc)), abs(pc - lo))
    loss = _ema(s, 0, 0.1, tr)
    stop = s[3]
    if c > stop and pc > stop:
        stop = max(stop, c - loss)
    elif c < stop and pc < stop:
        stop = min(stop, c + loss)
    else:
        stop = c - loss if c > stop else c + loss
    s[3] = stop
    prev = s[4]
    s[4] = stop
    if math.isnan(prev):
        return 0.0
    if c > stop and pc <= prev:
        return 1.0
    if c < stop and pc >= prev:
        return -1.0
    return 0.0


@njit(cache=False)
def ut_bot_nb(h, lo, c, s):
    out = np.empty(c.size)
    for i in range(c.size):
        out[i] = ut_bot_step(s, h[i], lo[i], c[i])
    return out


# ---- bands (four outputs)
def bands_new():
    return np.zeros(7), np.zeros(20), np.zeros(20)


@njit(cache=False)
def bands_step(s, bc, bv, c, v):
    mean, var = _rvar(bc, s, 0, c)
    sv = _rsum(bv, s, 4, v)
    z = (c - mean) / math.sqrt(var)
    if math.isnan(z):
        return NAN, NAN, NAN, NAN
    entry = 1.0 if (z < -2.0 and v > sv / 20.0) else 0.0
    exit_ = 1.0 if abs(z) < 0.5 else 0.0
    return z, entry, exit_, mean


@njit(cache=False)
def bands_nb(c, v, s, bc, bv):
    out = np.empty((4, c.size))
    for i in range(c.size):
        out[0, i], out[1, i], out[2, i], out[3, i] = bands_step(s, bc, bv, c[i], v[i])
    return out


# =================================================================== exact references
def _std(w):
    return np.std(w - w[0], ddof=1)


def exact_at(name, a, idx):
    """Exact continuous outputs at sampled ticks, from two-pass statistics on
    each window: a (k, len(idx)) array, NaN where an output is discrete or masked."""
    c, v = a["close"], a["vol"]
    if name == "mean_rev":
        out = np.full((1, len(idx)), NAN)
        e = pd.Series(c).ewm(span=20, adjust=False).mean().to_numpy()  # same recurrence everywhere
        for j, i in enumerate(idx):
            mv = v[i - 49:i + 1].mean()
            if abs(v[i] - mv) < 1e-9 * mv:  # skip knife-edge mask decisions
                continue
            out[0, j] = (c[i] - e[i]) / _std(c[i - 19:i + 1]) if v[i] > mv else NAN
        return out
    if name == "vwap_dev":
        out = np.full((1, len(idx)), NAN)
        for j, i in enumerate(idx):
            dev = np.empty(200)
            for k, t in enumerate(range(i - 199, i + 1)):
                dev[k] = c[t] / (np.sum(c[t - 99:t + 1] * v[t - 99:t + 1]) / np.sum(v[t - 99:t + 1])) - 1.0
            out[0, j] = (dev[-1] - dev.mean()) / dev.std(ddof=1)
        return out
    if name == "zscore_100":
        out = np.full((1, len(idx)), NAN)
        for j, i in enumerate(idx):
            w = c[i - 99:i + 1]
            out[0, j] = (c[i] - w.mean()) / _std(w)
        return out
    if name == "bands":
        out = np.full((4, len(idx)), NAN)
        for j, i in enumerate(idx):
            w = c[i - 19:i + 1]
            out[0, j] = (c[i] - w.mean()) / _std(w)
            out[3, j] = w.mean()
        return out
    return None


def max_rel_err(got, exact):
    m = np.isfinite(exact)
    if not m.any():
        return NAN
    return float(np.max(np.abs(got[m] - exact[m]) / np.abs(exact[m])))


def same_nan_and_discrete(a, b, discrete, edge=None):
    """NaN positions agree everywhere, and discrete rows agree exactly, except
    at knife-edge ticks (``edge``: a boolean mask over ticks) where a threshold
    decision is closer than rounding error. Returns (problem or None, excused)."""
    if a.shape != b.shape:
        return f"shape {a.shape} != {b.shape}", 0
    na, nb = np.isnan(a), np.isnan(b)
    if (na != nb).any():
        r, i = np.argwhere(na != nb)[0]
        return f"NaN pattern differs: {int((na != nb).sum())} cells, first at output {r}, tick {i}", 0
    excused = 0
    for r in discrete:
        bad = ~na[r] & (a[r] != b[r])
        if edge is not None:
            excused += int((bad & edge).sum())
            bad &= ~edge
        if bad.any():
            return f"output {r} differs at {int(bad.sum())} ticks, first at {int(np.argmax(bad))}", excused
    return None, excused


def bands_edge(a, ref):
    """`entry` / `exit` threshold decisions too close to call in float64."""
    z = ref[0]
    with np.errstate(invalid="ignore"):
        return (np.abs(np.abs(z) - 0.5) < 1e-6) | (np.abs(z + 2.0) < 1e-6)


# =================================================================== cases
@dataclass
class Case:
    name: str
    sig: object
    inputs: tuple
    pd_fn: object
    pl_fn: object
    nb_batch: object
    nb_new: object
    nb_step: object
    lookback: int
    discrete: tuple = ()  # rows that are +1/-1/0 or booleans
    pd_is_loop: bool = False  # pandas / Polars have no vectorised form: Python loop
    outputs: list = field(default_factory=lambda: ["x"])
    edge: object = None  # (data, weir output) -> knife-edge tick mask for discrete rows

    def weir_batch(self, a):
        out = self.sig.backtest({k: a[k] for k in self.inputs})
        return np.asarray(out, dtype=np.float64).T if self.sig.output_names else np.asarray(out)[None]

    def numba_batch(self, a):
        out = self.nb_batch(*(a[k] for k in self.inputs), *self.nb_new())
        return out if out.ndim == 2 else out[None]


CASES = [
    Case("mean_rev", mean_rev, ("close", "vol"), mean_rev_pd, mean_rev_pl, mean_rev_nb, mean_rev_new,
         mean_rev_step, 50),
    Case("vwap_dev", vwap_dev, ("close", "vol"), vwap_dev_pd, vwap_dev_pl, vwap_dev_nb, vwap_dev_new,
         vwap_dev_step, 300),
    Case("zscore_100", zscore_100, ("close",), zscore_100_pd, zscore_100_pl, zscore_100_nb, zscore_100_new,
         zscore_100_step, 100),
    Case("ema_cross", ema_cross, ("close",), ema_cross_pd, ema_cross_pl, ema_cross_nb, ema_cross_new,
         ema_cross_step, 26, discrete=(0,)),
    Case("ut_bot", ut_bot, ("high", "low", "close"), ut_bot_loop, ut_bot_loop, ut_bot_nb, ut_bot_new,
         ut_bot_step, 10, discrete=(0,), pd_is_loop=True),
    Case("bands", bands, ("close", "vol"), bands_pd, bands_pl, bands_nb, bands_new, bands_step, 20,
         discrete=(1, 2), outputs=["z", "entry", "exit", "ma"], edge=bands_edge),
]
LOOP_MAX_T = 1_000_000  # the Python-loop fallback is too slow to time beyond this


def make_data(T, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 2e-4, T)))
    vol = rng.lognormal(5, 1, T)
    spread = np.abs(rng.normal(0, 2e-4, (2, T)))
    prev = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(prev, close) * (1 + spread[0])
    low = np.minimum(prev, close) * (1 - spread[1])
    return {"close": close, "vol": vol, "high": high, "low": low}


def median_time(fn, repeat=5):
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def per_tick(fn, n, repeat=3):
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        for i in range(n):
            fn(i)
        times.append((time.perf_counter() - t0) / n)
    return statistics.median(times)


# =================================================================== batch
def run_batch(sizes):
    rows = []
    for T in sizes:
        a = make_data(T)
        pdf, pldf = pd.DataFrame(a), pl.DataFrame(a)
        idx = np.sort(np.random.default_rng(T).choice(np.arange(400, T), 2_000, replace=False))
        for case in CASES:
            loop_ok = not case.pd_is_loop or T <= LOOP_MAX_T
            impls = {"weir": lambda: case.weir_batch(a), "numba": lambda: case.numba_batch(a)}
            if loop_ok:
                impls["pandas"] = lambda: case.pd_fn(pdf)
            if not case.pd_is_loop:  # (for ut_bot, pandas and Polars run the same Python loop)
                impls["polars"] = lambda: case.pl_fn(pldf)
            outs = {k: f() for k, f in impls.items()}

            # ---- correctness, before any timing
            ref = outs["weir"]
            edge = case.edge(a, ref) if case.edge else None
            excused = {}
            for k, o in outs.items():
                problem, excused[k] = same_nan_and_discrete(o, ref, case.discrete, edge)
                assert problem is None, f"{case.name} T={T}: {k} disagrees with weir: {problem}"
            if case.name == "ut_bot" and "pandas" not in outs:  # still check against Pine on a prefix
                n = LOOP_MAX_T
                pine = pine_reference(a["high"][:n], a["low"][:n], a["close"][:n])
                assert np.array_equal(ref[0, :n], pine), "ut_bot: weir disagrees with the Pine transcription"
            exact = exact_at(case.name, a, idx)
            errs = {k: (max_rel_err(o[:, idx], exact) if exact is not None else 0.0) for k, o in outs.items()}
            for k, e in errs.items():
                assert e < 1e-4, f"{case.name} T={T}: {k} max rel. error {e:.1e}"

            # ---- timing (median of 5; 3 for the Python loop)
            times = {k: median_time(f, 3 if (case.pd_is_loop and k == "pandas") else 5) for k, f in impls.items()}
            if case.pd_is_loop and "pandas" in times:
                times["polars"] = times["pandas"]  # same Python loop
                errs["polars"] = errs["pandas"]
            rows.append((case.name, T, times, errs, excused))
            print(f"batch {case.name:10s} T={T:>10,}  " + "  ".join(
                f"{k} {times[k] * 1e3:9.2f} ms (err {errs[k]:.1e})" for k in ("pandas", "polars", "numba", "weir")
                if k in times))
    return rows


# =================================================================== input formats
INPUT_SIG = mean_rev  # two float64 inputs, one output
INPUT_REPEAT = 7


def input_variants(a):
    """The same `close` / `vol` data in each input format Weir's ``backtest`` takes.
    Each entry: (label, data, how weir should read it, reference inputs as numpy).
    The last two need a conversion: one null in `vol` (becomes NaN), and an Arrow
    table in 16 record batches (each column is chunked, so the chunks are joined)."""
    cols = {k: a[k] for k, _ in INPUT_SIG.inputs}
    T = len(cols["close"])
    hole = T // 2
    vol_nan = cols["vol"].copy()
    vol_nan[hole] = NAN
    chunks = pa.Table.from_pydict(cols).to_batches(max_chunksize=-(-T // 16))
    return [
        ("pandas DataFrame", pd.DataFrame(cols), "zero-copy", cols),
        ("Polars DataFrame", pl.DataFrame(cols), "zero-copy", cols),
        ("Arrow Table (1 chunk)", pa.table(cols), "zero-copy", cols),
        ("Polars, one null in `vol`", pl.DataFrame({"close": cols["close"],
                                                    "vol": pl.Series("vol", cols["vol"]).scatter(hole, None)}),
         "converted", {"close": cols["close"], "vol": vol_nan}),
        ("Arrow Table (16 chunks)", pa.Table.from_batches(chunks), "converted", cols),
    ]


def _source_buffers(data):
    """numpy views of the input's own column memory, to check what Weir reads is that memory."""
    if isinstance(data, pd.DataFrame):
        return {k: data[k].to_numpy() for k in data.columns}
    if isinstance(data, pl.DataFrame):
        return {k: s.to_numpy(allow_copy=True) for k, s in data.to_dict().items()}
    return {k: c.chunk(0).to_numpy(zero_copy_only=False) for k, c in zip(data.schema.names, data.columns)}


def run_inputs(sizes):
    """Weir's backtest fed the same data as pandas, Polars and Arrow. `convert` is
    the step that turns the frame into the float64 arrays the engine reads (the
    first thing ``backtest`` does); `total` is the whole ``backtest`` call,
    including building the result in the input's own type."""
    rows = []
    names = [n for n, _ in INPUT_SIG.inputs]
    for T in sizes:
        a = make_data(T)
        for label, data, expect, ref_cols in input_variants(a):
            # ---- correctness, before any timing
            arrays, _ = INPUT_SIG._columns(data, {})
            src = _source_buffers(data)
            copied = [n for n, arr in zip(names, arrays) if not np.shares_memory(arr, src[n])]
            assert (not copied) == (expect == "zero-copy"), f"inputs {label}: copied {copied}, expected {expect}"
            for n, arr in zip(names, arrays):
                assert np.array_equal(arr, ref_cols[n], equal_nan=True), f"inputs {label}: `{n}` differs"
            want = np.asarray(INPUT_SIG.backtest(ref_cols))
            got = np.asarray(INPUT_SIG.backtest(data), dtype=np.float64)
            assert np.array_equal(got, want, equal_nan=True), f"inputs {label}: result differs from numpy input"

            # ---- timing
            t_conv = median_time(lambda: INPUT_SIG._columns(data, {}), INPUT_REPEAT)
            t_total = median_time(lambda: INPUT_SIG.backtest(data), INPUT_REPEAT)
            rows.append((label, T, expect, ", ".join(f"`{c}`" for c in copied) or "none", t_conv, t_total))
            print(f"input {label:28s} T={T:>10,}  convert {t_conv * 1e3:8.3f} ms  total {t_total * 1e3:8.2f} ms"
                  f"  copied: {copied or 'none'}")
    return rows


# =================================================================== live
def run_live():
    a = make_data(200_000, seed=1)
    T, warm = 200_000, 5_000
    rows = []
    for case in CASES:
        cols = [a[k] for k in case.inputs]
        ref = case.weir_batch(a)  # the value each live implementation must produce for tick t

        # Weir through the Python binding: one update() call per tick
        live = case.sig.live()
        live.warmup(**{k: a[k][:warm] for k in case.inputs})
        multi = case.sig.output_names is not None

        def weir_tick(i, live=live):
            return live.update(*(c[warm + i] for c in cols))

        # Numba: the jitted step called from Python once per tick
        state = case.nb_new()
        case.nb_batch(*(c[:warm] for c in cols), *state)  # warm the state (and the JIT)
        step = case.nb_step

        def nb_tick(i, state=state, step=step):
            return step(*state, *(c[warm + i] for c in cols))

        # pandas / Polars: recompute the signal on a trailing buffer every tick
        buf_len = max(4 * case.lookback, 400)
        bufs = [deque(c[warm - buf_len:warm], maxlen=buf_len) for c in cols]

        def push(i):
            for b, c in zip(bufs, cols):
                b.append(c[warm + i])
            return {k: np.fromiter(b, np.float64, len(b)) for k, b in zip(case.inputs, bufs)}

        def pd_tick(i):
            return case.pd_fn(pd.DataFrame(push(i)))[:, -1]

        def pl_tick(i):
            return case.pl_fn(pl.DataFrame(push(i)))[:, -1]

        # ---- correctness: the first 500 live values of each must match the batch values
        check = 500
        as_vec = (lambda r: np.array(list(r.values()), dtype=np.float64)) if multi else np.atleast_1d
        got = {"weir": np.array([as_vec(weir_tick(i)) for i in range(check)]).T,
               "numba": np.array([np.atleast_1d(nb_tick(i)) for i in range(check)], dtype=np.float64).T}
        if not case.pd_is_loop:
            got["pandas"] = np.array([pd_tick(i) for i in range(check)]).T
            for b, c in zip(bufs, cols):  # rewind the buffers for the Polars check
                b.clear()
                b.extend(c[warm - buf_len:warm])
            got["polars"] = np.array([pl_tick(i) for i in range(check)]).T
        want = ref[:, warm:warm + check]
        for k, g in got.items():
            problem, _ = same_nan_and_discrete(g, want, case.discrete)
            assert problem is None, f"live {case.name}: {k} disagrees with batch: {problem}"
            m = np.isfinite(want)
            rel = np.max(np.abs(g[m] - want[m]) / np.maximum(np.abs(want[m]), 1e-300))
            assert rel < 1e-7, f"live {case.name}: {k} rel. error {rel:.1e}"

        # ---- timing: 3 passes over the same 100,000 ticks, each from freshly warmed state
        n = 100_000
        t_w = statistics.median(_fresh_weir(case, cols, warm, n) for _ in range(3))
        t_nb = statistics.median(_fresh_numba(case, cols, warm, n) for _ in range(3))
        if case.pd_is_loop:
            t_pd = t_pl = None
        else:
            m = 1_000
            t_pd = per_tick(lambda i: pd_tick(check + i), m)
            t_pl = per_tick(lambda i: pl_tick(check + i), m)

        # in-loop cost: whole stream inside compiled code, no Python call per tick
        core_w = median_time(lambda: case.sig.live().warmup(**{k: a[k] for k in case.inputs}), 5) / T
        core_nb = median_time(lambda: case.nb_batch(*cols, *case.nb_new()), 5) / T
        rows.append((case.name, t_pd, t_pl, t_nb, t_w, core_nb, core_w))
        fmt = (lambda t: f"{t * 1e6:9.1f} us" if t is not None else "      n/a")
        print(f"live  {case.name:10s}  pandas {fmt(t_pd)}  polars {fmt(t_pl)}  numba {t_nb * 1e6:6.2f} us  "
              f"weir {t_w * 1e6:6.2f} us   in-loop: numba {core_nb * 1e9:6.1f} ns  weir {core_w * 1e9:6.1f} ns")
    return rows


def _fresh_weir(case, cols, warm, n):
    live = case.sig.live()
    live.warmup(**{k: c[:warm] for k, c in zip(case.inputs, cols)})
    return per_tick(lambda i: live.update(*(c[warm + i] for c in cols)), n, repeat=1)


def _fresh_numba(case, cols, warm, n):
    state = case.nb_new()
    case.nb_batch(*(c[:warm] for c in cols), *state)
    step = case.nb_step
    return per_tick(lambda i: step(*state, *(c[warm + i] for c in cols)), n, repeat=1)


# =================================================================== JIT cost
def jit_compile_times():
    """Numba compiles on first call. Measured in a fresh process per signal so
    the shared helpers are compiled each time too."""
    out = {}
    for case in CASES:
        code = (f"import sys,time; sys.argv=['x']; sys.path.insert(0, {HERE!r}); import bench as b; "
                f"c=[case for case in b.CASES if case.name=={case.name!r}][0]; a=b.make_data(1000); "
                f"t=time.perf_counter(); c.numba_batch(a); print(time.perf_counter()-t)")
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        out[case.name] = float(r.stdout.strip().splitlines()[-1])
    return out


# =================================================================== report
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
            f"polars {pl.__version__} (POLARS_MAX_THREADS={os.environ['POLARS_MAX_THREADS']}), "
            f"pyarrow {pa.__version__}, "
            f"numba {numba.__version__}, weir {weir.__version__} (rustc {rustc})")


def fmt_ms(t):
    return "—" if t is None else (f"{t * 1e3:,.0f} ms" if t >= 1 else f"{t * 1e3:.1f} ms" if t >= 1e-3
                                  else f"{t * 1e3:.2f} ms")


def fmt_ratio(r):
    return f"{r:.2f}× faster" if r >= 1 else f"{1 / r:.1f}× slower"


def fmt_us(t):
    return "—" if t is None else (f"{t * 1e6:,.0f} µs" if t >= 1e-4 else f"{t * 1e6:.2f} µs")


def fmt_conv(t):
    return f"{t * 1e6:,.0f} µs" if t >= 1e-5 else f"{t * 1e6:.1f} µs"


def report(batch, inputs, live, jit):
    L = [
        "<!-- generated by bench/bench.py: everything between these markers is rewritten -->",
        "",
        f"Machine: {machine()}.",
        "",
        "Batch timings are the median of 5 runs (3 for the Python loop); per-tick timings are the median of 3 "
        "passes. Single thread throughout. Every implementation is checked before it is timed (see "
        "[bench.py](bench.py)).",
        "",
        "### Batch (full history)",
        "",
        "| signal | ticks | pandas | Polars | Numba | Weir | Weir vs fastest other |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, T, t, *_ in batch:
        loop = name == "ut_bot"
        others = [t[k] for k in ("pandas", "polars", "numba") if k in t]
        best = min(others)
        ratio = best / t["weir"]

        def cell(k, t=t, loop=loop):
            return fmt_ms(t.get(k)) + ("¹" if loop and k in t else "")
        L.append(f"| `{name}` | {T:,} | {cell('pandas')} | {cell('polars')} | {fmt_ms(t['numba'])} "
                 f"| {fmt_ms(t['weir'])} | {fmt_ratio(ratio)} |")
    L += [
        "",
        "¹ No vectorised form exists, because the stop depends on its own previous value; this is the "
        "plain-Python loop a pandas or Polars user falls back to (the Pine transcription in "
        "`case-studies/tradingview-strategies/ut_bot.py`). Not timed above 1,000,000 ticks.",
        "",
        "### Accuracy (max relative error vs exact two-pass recomputation, 2,000 sampled ticks)",
        "",
        "Discrete outputs (`ema_cross`, `ut_bot`, and `entry` / `exit` of `bands`) must match exactly across all "
        "implementations; the error below is over the continuous outputs. The only exception allowed is a "
        "knife-edge tick, where Weir's `z` is within 1e-6 of an `entry` / `exit` threshold, so the decision "
        "depends on rounding: " + (", ".join(
            f"{ {'pandas': 'pandas', 'polars': 'Polars', 'numba': 'Numba'}.get(k, k)} flipped {n} of {T:,} at {name} T={T:,}" for name, T, *_, ex in batch for k, n in ex.items() if n)
            or "none occurred in this run") + ".",
        "",
        "| signal | ticks | pandas | Polars | Numba | Weir |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, T, _, e, _ in batch:
        if name in ("ema_cross", "ut_bot"):
            continue

        def ce(k):
            return "—" if k not in e else f"{e[k]:.1e}"
        L.append(f"| `{name}` | {T:,} | {ce('pandas')} | {ce('polars')} | {ce('numba')} | {ce('weir')} |")
    L += [
        "",
        f"### Input formats (Weir `backtest` of `{INPUT_SIG.name}`)",
        "",
        "The same float64 `close` / `vol` columns passed as each kind of frame. *Convert* is the step that turns "
        "the frame into the arrays the engine reads; *total* is the whole `backtest` call, including the result "
        "in the input's own type (a pandas Series, a Polars Series, an Arrow array). *Copied* is checked, not "
        "assumed: a column counts as not copied only if the engine's array shares memory with the frame's own "
        "buffer. Every variant's result is checked against the same data passed as numpy arrays. "
        f"Median of {INPUT_REPEAT} runs.",
        "",
        "| input | ticks | columns copied | convert | total | total vs pandas |",
        "|---|---:|---|---:|---:|---:|",
    ]
    base = {T: tot for label, T, _, _, _, tot in inputs if label == "pandas DataFrame"}
    for label, T, _, copied, conv, tot in inputs:
        L.append(f"| {label} | {T:,} | {copied} | {fmt_conv(conv)} | {fmt_ms(tot)} | {tot / base[T]:.2f}× |")
    L += [
        "",
        "### Live (one new tick → one signal value)",
        "",
        "pandas and Polars have no incremental mode, so they recompute the signal on a trailing buffer each tick. "
        "Numba runs the same jitted O(1) step as its batch loop, called once per tick from Python, like Weir's "
        "`update()`. The last two columns run the whole stream inside compiled code (Numba's batch loop, Weir's "
        "`warmup()`), so they show the per-tick cost without a Python call.",
        "",
        "| signal | pandas (recompute) | Polars (recompute) | Numba step via Python | Weir via Python "
        "| Numba in-loop | Weir in-loop |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    loop_bar = {name: t.get("pandas") / T for name, T, t, *_ in batch if name == "ut_bot" and "pandas" in t}
    for name, t_pd, t_pl, t_nb, t_w, c_nb, c_w in live:
        if t_pd is None:
            pd_cell = pl_cell = f"{fmt_us(loop_bar.get(name))}²"
        else:
            pd_cell, pl_cell = fmt_us(t_pd), fmt_us(t_pl)
        L.append(f"| `{name}` | {pd_cell} | {pl_cell} | {fmt_us(t_nb)} | {fmt_us(t_w)} "
                 f"| {c_nb * 1e9:.0f} ns | {c_w * 1e9:.0f} ns |")
    L += [
        "",
        "² The plain-Python loop's cost per bar (from the batch run), since that loop is already incremental.",
        "",
        "### Numba compile time (first call, fresh process)",
        "",
        "| " + " | ".join(f"`{k}`" for k in jit) + " |",
        "|" + "---:|" * len(jit),
        "| " + " | ".join(f"{v:.2f} s" for v in jit.values()) + " |",
        "",
        "<!-- end generated -->",
    ]
    block = "\n".join(L)
    path = os.path.join(HERE, "results.md")
    old = open(path, encoding="utf-8").read() if os.path.exists(path) else "# Benchmark results\n\n"
    pat = re.compile(r"<!-- generated by bench/bench\.py.*?<!-- end generated -->", re.S)
    new = pat.sub(lambda _: block, old) if pat.search(old) else old.rstrip() + "\n\n" + block + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(new)
    print(f"\nwrote {path}")


def main():
    sizes = [int(s.replace("_", "")) for s in sys.argv[1:]] or [100_000, 1_000_000, 10_000_000]
    batch = run_batch(sizes)
    inputs = run_inputs(sizes)
    live = run_live()
    jit = jit_compile_times()
    report(batch, inputs, live, jit)


if __name__ == "__main__":
    main()
