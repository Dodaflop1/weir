"""Digests of the random strategies' saved programs and outputs, for design
0016's compatibility check (tests/test_two_exits.py, ``Compatibility``).

``digests()`` uses only what existed before the second exit slot (``saved_ir``,
``ir.to_text``, the engine's own output columns, the trade list), so the same
code runs on the old and the new version. Every digest must be the same on any
machine: the data are made with exact IEEE arithmetic only (see ``bars``), and a
program with ``log`` / ``exp`` / ``pow`` (libm, which differs between platforms)
records only its saved text. ``tests/fixtures/two_exits_compat.json`` holds the
result on main before LUC-54 (generated once, never regenerated):

    git worktree add /tmp/before d67e734   # main before LUC-54
    cp tests/two_exits_compat.py /tmp/before/tests/
    cd /tmp/before && python scripts/build_engine.py && python tests/two_exits_compat.py > two_exits_compat.json
"""

import hashlib
import json
import math
import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import WeirError, WeirWarning  # noqa: E402
from weir.orders import Strategy  # noqa: E402

TRANSCENDENTAL = {"log", "exp", "pow"}  # as test_guarantees: not bit-identical across platforms


def _sha(x) -> str:
    if isinstance(x, str):
        return hashlib.sha256(x.encode()).hexdigest()
    return hashlib.sha256(np.ascontiguousarray(np.asarray(x, dtype=np.float64)).tobytes()).hexdigest()


def _trades(t) -> str:
    cols = ["entry_bar", "exit_bar", "side", "qty", "entry_price", "exit_price", "pnl"]
    return _sha(json.dumps([t[c].to_numpy(dtype=float).tolist() for c in cols] + [list(map(str, t["reason"]))]))


# Data from +, -, *, / and round only: IEEE arithmetic gives the same bits on every
# machine. np.exp / math.exp (and the normal draws built on them) don't: numpy's
# SIMD exp differs with the CPU's features (AVX-512 or not, ARM), so data made with
# them, and every output computed from it, differ between CI runners.
def bars(T, seed, nan_rate=0.0, tick=None):
    """Random OHLC with low <= open, close <= high, and gaps between a close and the next open."""
    rng = np.random.default_rng(seed)
    step = rng.uniform(-0.006, 0.006, T) + np.where(rng.random(T) < 0.5, 0.0004, -0.0004)
    close = np.empty(T)
    px = 1000.0
    for i in range(T):
        px = px * (1.0 + step[i])
        close[i] = px
    gap = np.where(rng.random(T) < 0.03, rng.uniform(-0.006, 0.006, T), 0.0)
    open_ = np.r_[close[:1], close[:-1]] * (1.0 + gap)
    wick = rng.uniform(0.0, 0.003, (2, T))
    high = np.maximum(open_, close) * (1.0 + wick[0])
    low = np.minimum(open_, close) * (1.0 - wick[1])
    if tick:
        open_, high, low, close = (np.round(x / tick) * tick for x in (open_, high, low, close))
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close},
                      index=pd.date_range("2024-01-01", periods=T, freq="15min", tz="UTC"))
    if nan_rate:
        df.loc[rng.random(T) < nan_rate, ["open", "high", "low", "close"]] = np.nan
    return df


def panel_bars(seed):
    """A long OHLC panel: 1 to 8 instruments listing and delisting at random rows, missing bars, a few
    NaN bars, coarse prices half the time."""
    rng = np.random.default_rng(seed)
    n, T = int(rng.integers(1, 9)), int(rng.choice([30, 90, 200]))
    coarse = bool(rng.integers(2))
    times = pd.date_range("2024-01-02", periods=T, freq="1h")
    keys, vals = [], []
    for j in range(n):
        a, b = sorted(int(v) for v in rng.integers(0, T + 1, 2))
        a = 0 if rng.random() < 0.35 else a
        b = T if rng.random() < 0.35 else max(b, a + 1)
        miss = rng.random(T) < rng.choice([0.0, 0.1, 0.3])
        px = 50.0 + 100.0 * rng.random()
        for t in range(a, min(b, T)):
            px = max(1.0, px * (1.0 + rng.uniform(-0.03, 0.03)))
            if miss[t] and t != a:
                continue
            c, o = px, px * (1.0 + rng.uniform(-0.01, 0.01))
            h, lo = max(o, c) * (1.0 + rng.uniform(0, 0.01)), min(o, c) * (1.0 - rng.uniform(0, 0.01))
            if coarse:
                o, h, lo, c = (round(x * 2) / 2 for x in (o, h, lo, c))
                h, lo = max(h, o, c), min(lo, o, c)
            if rng.random() < 0.01:
                o = h = lo = c = math.nan
            keys.append((times[t], f"X{j}"))
            vals.append((o, h, lo, c))
    order = sorted(range(len(keys)), key=lambda i: keys[i][0])
    idx = pd.MultiIndex.from_tuples([keys[i] for i in order], names=["t", "inst"])
    return pd.DataFrame(np.array([vals[i] for i in order], dtype=float).reshape(-1, 4), index=idx,
                        columns=["open", "high", "low", "close"])


def _with_sleeves(s, n):
    """``s``'s rules with sleeves, or None where they reverse (refused before design 0016, a second exit
    slot after it: either way not a program this check covers)."""
    try:
        out = Strategy(s.fn, f"{s.name}_x{n}", size=s.size, costs=s.costs, capital=s.capital, sleeves=n)
    except WeirError:
        return None
    return None if getattr(out.ir, "two_exits", False) else out


def cases():
    """(name, strategy, data): every random strategy the order-layer tests draw (both policies), the
    non-reversing ones with sleeves on panels, and hand-made ones with market-on-close and sleeves."""
    from test_orders import program_strategy, random_strategy

    out = []
    for seed in range(24):
        s = random_strategy(seed)
        out.append((s.name, s, bars(400, 5000 + seed, nan_rate=0.01 * (seed % 3), tick=[None, 0.5, 2.0][seed % 3])))
    for seed in range(60):
        s = program_strategy(seed)
        out.append((s.name, s, bars(300, 6000 + seed)))
    for seed in range(40):
        df = panel_bars(8000 + seed)
        base = (random_strategy if seed % 2 else program_strategy)(seed)
        s = _with_sleeves(base, df.index.get_level_values(1).nunique() + seed % 3)
        if s is not None:
            out.append((f"panel{seed}", s, df))
    for seed in range(8):
        out.append((f"momentum_panel{seed}", _momentum(seed), panel_bars(7000 + seed)))
    return out


def _momentum(seed):
    from weir import Costs, Orders, Price, lag, units, where

    def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
        up = close > lag(close, 1 + seed % 3)
        return Orders(entry=where(up, 1.0, -1.0), exit=~up, exit_on_close=open < lag(close, 1) * 0.995)

    return Strategy(rules, f"momentum{seed}", size=units(1), costs=Costs(commission_per_order=0.5), sleeves=9)


def digests() -> dict:
    engines = ["python", "rust"] if weir.engine() == "rust" else ["python"]
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        for name, s, df in cases():
            saved = "".join(line for line in s.saved_ir().splitlines(True) if not line.startswith("writer "))
            d = {"saved": _sha(saved), "text": _sha(s.ir.to_text())}  # the writer line names the package version
            if any(n.op in TRANSCENDENTAL for n in s.ir.walk()):
                out[name] = d  # log / exp / pow come from each platform's libm: their bits differ
                continue
            for engine in engines:
                res = s.backtest(df, engine=engine)
                d[f"bars_{engine}"] = _sha(res.bars[list(s.output_names)].to_numpy())
                d[f"trades_{engine}"] = _trades(res.trades)
            out[name] = d
    return out


if __name__ == "__main__":
    json.dump(digests(), sys.stdout, indent=1, sort_keys=True)
    print()
