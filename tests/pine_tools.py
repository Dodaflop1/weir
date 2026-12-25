"""Shared by the importer's tests: the corpus, price data, and the comparison of a translation with the reference
interpreter (design 0033, §9.2)."""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

from weir import engine  # noqa: E402

CORPUS = os.path.join(HERE, "pine")
CLOCK = {"tz": "America/New_York", "tick": 0.25}
OPTIONS = {"session_clock.pine": CLOCK, "daily_filter.pine": {"bar": "1h", "calendar": "24/7"},
           "excursions.pine": {"partial": True}}   # by script; the others need none
NO_ORACLE = {"session_clock.pine", "daily_filter.pine", "date_range.pine", "excursions.pine"}        # read the clock, or need a column
ENGINES = ("python", "rust") if engine() == "rust" else ("python",)


def corpus() -> dict:
    """name -> text of every strategy in ``tests/pine``."""
    out = {}
    for f in sorted(os.listdir(CORPUS)):
        if f.endswith(".pine"):
            with open(os.path.join(CORPUS, f), encoding="utf-8") as fh:
                out[f] = fh.read()
    return out


def bars(n=600, seed=0, nan_rate=0.0, volume_nan=0.0) -> pd.DataFrame:
    """Random prices on a 0.25 grid, with gaps between bars, ties, and (at ``nan_rate``) missing values in any column."""
    rng = np.random.default_rng(seed)
    vol = np.repeat(rng.choice([0.5, 1.0, 2.5], n // 40 + 1), 40)[:n]
    close = 100 + np.cumsum(np.round(vol * rng.standard_normal(n) * 4) / 4)
    close += max(0.0, 40.0 - close.min())
    gap = np.where(rng.random(n) < 0.25, np.round(rng.standard_normal(n) * 4) / 4, 0.0)
    open_ = np.r_[close[:1], close[:-1]] + gap
    high = np.maximum(open_, close) + np.round(np.abs(rng.standard_normal(n)) * vol * 4) / 4
    low = np.minimum(open_, close) - np.round(np.abs(rng.standard_normal(n)) * vol * 4) / 4
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                       "volume": rng.integers(1, 1000, n).astype(float)})
    if nan_rate:
        for c in ("open", "high", "low", "close", "volume"):
            df.loc[rng.random(n) < nan_rate, c] = np.nan
    return df


def clock(program, df) -> dict:
    """The time input of a program that reads one: the index."""
    return {"t": df.index} if any(n == "t" for n, _ in program.inputs) else {}


def weir_trades(strategy, df, engine) -> tuple:
    """(closed trades, the open one or None), in the interpreter's form."""
    res = strategy.backtest(df, engine=engine, **clock(strategy, df))
    t, b = res.trades, res.bars
    closed = [(int(a), int(s), float(p), int(x), float(q), r) for a, s, p, x, q, r in
              zip(t.entry_bar, t.side, t.entry_price, t.exit_bar, t.exit_price, t.reason)]
    side = float(np.sign(b["position"].iloc[-1])) if len(b) else 0.0
    if not side:
        return closed, None
    at = int(np.flatnonzero(b["entry_price"].notna())[-1])
    return closed, (at, int(side), float(b["entry_price"].iloc[at]))


def weir_values(translation, df, engine) -> dict:
    """Every variable of the script on every bar, as the output file computes it: the same text, returning its
    variables instead of its orders."""
    head, _, _ = translation.source.partition("        return Orders(")
    text = head.replace("    @strategy(size=SIZE, costs=COSTS, capital=CAPITAL)", "    @signal").replace(") -> Orders:", "):")
    name = next(line for line in text.split("\n") if line.startswith("    def ")).split("(")[0].split()[-1]
    text += ("        return {k: v for k, v in locals().items() if isinstance(v, Expr) and v.op != 'input'} "
             "or {'close': close}\n\n"
             f"    return {name}\n")
    module = {}
    exec(compile("from weir import signal\nfrom weir.expr import Expr\n" + text, "<variables>", "exec"), module)
    variables = module["make"]()
    out = variables.backtest(df, engine=engine, **clock(variables, df))
    return {k: out[k].to_numpy(dtype=float) for k in out}
