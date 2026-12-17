"""The programs and data of ``tests/golden/v18_splits*`` and ``v18_portfolio_splits*`` (design 0020, phase 3).
Imported by the tests (``tests/test_broker_splits.py``, ``Goldens``), which check that the golden files still
describe them; the files themselves were written once by the Python engine (``write``) and are never regenerated.

- ``v18_splits`` (``.golden``): one instrument on a cent grid, a broker with splits (flag bit 1) and capacity:
  frozen stops from the data, targets ``from_entry``, resting limit entries, market-on-close exits; splits of
  2-for-1, 3-for-1, 10-for-1, 1-for-4, 1-for-3 and 1-for-20 with positions held, entries pending and limits resting
  across them (levels re-rounded by direction, averages a fraction of a cent), one on a bar without prices, and an
  exit's rest carried across one (the open reference's pending factor).
- ``v18_splits_panel`` (``.panel-golden``): the same rules with sleeves on four instruments, one listing late, one
  delisting with a position open, gaps, each instrument's own splits.
- ``v18_portfolio_splits`` (``.golden`` and ``.panel-golden``): a long/short portfolio on a cent grid with lots, a
  minimum notional and splits on held lanes and on lanes with an order waiting (units and orders rounded toward
  zero to lots, the remainder paid in cash at the open; marks a fraction of a cent).

The data come from integer draws only (prices in whole cents), so the module gives the same bits on every
platform.
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

from weir import (Bool, Capacity, Costs, Orders, Price, Ratio, Volume, Weights, cs_rank, from_entry, lag,  # noqa: E402
                  limit, portfolio, units)
from weir import panel as _panel  # noqa: E402
from weir.orders import Strategy, delist_flags  # noqa: E402

CENT = Price(tick=0.01)
ROWS = 240
LANES, PANEL_ROWS = 4, 120
SPLITS = (2.0, 3.0, 10.0, 0.25, 1.0 / 3.0, 0.05)


def _rules(open: CENT, high: CENT, low: CENT, close: CENT, volume: Volume, sig: Ratio, sl: CENT, lim: CENT,
           moc: Bool) -> Orders:
    return Orders(entry=sig, entry_type=limit(lim), stop=sl, target=from_entry(0.03), frozen=True,
                  exit_on_close=lag(moc, 1))


def strategy() -> Strategy:
    return Strategy(_rules, "v18_splits", size=units(300), costs=Costs(commission_pct=0.02, slippage_ticks=1),
                    capital=1_000_000.0, capacity=Capacity(0.2, impact=0.01), splits=True)


def panel_strategy() -> Strategy:
    return Strategy(_rules, "v18_splits_panel", size=units(300), costs=Costs(commission_pct=0.02, slippage_ticks=1),
                    capital=250_000.0 * LANES, sleeves=LANES, capacity=Capacity(0.2, impact=0.01), splits=True)


def _lane(rng, T, n_splits, qs=None):
    """One instrument's columns: prices in whole cents, ``n_splits`` splits at random rows (the prices from there
    divided by q and rounded to the cent; ``qs`` in turn, else drawn from ``SPLITS``), ``_split`` on their rows."""
    cents = np.empty(T, dtype=np.int64)
    c = int(rng.integers(2_000, 6_000))
    for i in range(T):
        c = max(c + int(rng.integers(-60, 61)), 100)
        cents[i] = c
    split = np.ones(T)
    for i, k in enumerate(sorted(rng.choice(np.arange(3, T), n_splits, replace=False).tolist())):
        q = float(rng.choice(SPLITS)) if qs is None else qs[i]
        cents[k:] = np.maximum(np.round(cents[k:] / q).astype(np.int64), 1)
        split[k] *= q
    gap = np.where(rng.random(T) < 0.06, rng.integers(-40, 41, T), 0)
    open_c = np.maximum(np.r_[cents[:1], cents[:-1]] + gap, 1)
    open_c[split != 1.0] = cents[split != 1.0] + gap[split != 1.0]  # a split bar opens in the new shares
    open_c = np.maximum(open_c, 1)
    high_c = np.maximum(open_c, cents) + rng.integers(0, 40, T)
    low_c = np.maximum(np.minimum(open_c, cents) - rng.integers(0, 40, T), 1)
    sig = np.zeros(T)
    flips = np.flatnonzero(rng.random(T) < 0.15)
    sig[flips] = rng.choice([-1.0, 1.0], len(flips))
    sl = np.where(sig < 0, cents + rng.integers(20, 120, T), cents - rng.integers(20, 120, T)) / 100.0
    lim = np.where(rng.random(T) < 0.4, (cents - sig * rng.integers(0, 30, T)) / 100.0, np.nan)
    volume = rng.integers(0, 6_000, T).astype(np.float64)
    moc = (rng.random(T) < 0.08).astype(float)
    return {"open": open_c / 100.0, "high": high_c / 100.0, "low": low_c / 100.0, "close": cents / 100.0,
            "volume": volume, "sig": sig, "sl": sl, "lim": lim, "moc": moc, "_split": split}


def frame() -> pd.DataFrame:
    rng = np.random.default_rng(1830)
    df = pd.DataFrame(_lane(rng, ROWS, 6, qs=(2.0, 0.25, 3.0, 0.05, 10.0, 1.0 / 3.0)), index=pd.date_range("2024-03-01", periods=ROWS, freq="1h", tz="UTC"))
    nan_rows = rng.random(ROWS) < 0.02
    nan_rows[int(np.flatnonzero(df["_split"].to_numpy() != 1.0)[2])] = True  # a split on a bar without prices
    df.loc[nan_rows, ["open", "high", "low", "close"]] = np.nan
    return df


def panel_frame() -> pd.DataFrame:
    """Four lanes: one listing late, one delisting with a position open, gaps; each lane's own splits."""
    rng = np.random.default_rng(1831)
    times = pd.date_range("2024-03-01", periods=PANEL_ROWS, freq="1h", tz="UTC")
    spans = [(0, PANEL_ROWS), (0, 80), (30, PANEL_ROWS), (0, PANEL_ROWS)]
    parts = []
    for j, (a, b) in enumerate(spans):
        cols = _lane(rng, b - a, 3)
        keep = (rng.random(b - a) >= 0.1) | (cols["_split"] != 1.0)  # a split row stays: no folding here
        keep[0] = keep[-1] = True
        parts.append(pd.DataFrame(cols, index=pd.MultiIndex.from_arrays([times[a:b], [f"L{j}"] * (b - a)],
                                                                         names=["time", "inst"]))[keep])
    return pd.concat(parts).sort_index()


@portfolio(name="v18_portfolio_splits", capital=100_000.0, long_only=False, max_gross=1.5, cash_buffer=0.0,
           min_notional=200.0, costs=Costs(commission_per_order=1.0, slippage_ticks=1), splits=True)
def pf(open: CENT, close: CENT, x: Ratio, lot: Volume, flag: Bool) -> Weights:
    return Weights(cs_rank(x, pct=True) - 0.45, rebalance=flag, lot=lot)


def portfolio_frame() -> pd.DataFrame:
    """Five lanes with lots of 1, 5 and 0.5 and fractional units, rebalancing on a third of the rows."""
    rng = np.random.default_rng(1832)
    times = pd.date_range("2024-03-01", periods=PANEL_ROWS, freq="1D", tz="UTC")
    spans = [(0, PANEL_ROWS), (0, PANEL_ROWS), (20, PANEL_ROWS), (0, 90), (0, PANEL_ROWS)]
    lots = [1.0, 5.0, 0.5, 1.0, 0.0]
    parts = []
    for j, (a, b) in enumerate(spans):
        cols = _lane(rng, b - a, 3)
        keep = (rng.random(b - a) >= 0.08) | (cols["_split"] != 1.0)
        keep[0] = keep[-1] = True
        x = rng.integers(-100, 101, b - a) / 64.0
        flag = (rng.random(b - a) < 0.35).astype(float)
        parts.append(pd.DataFrame({"open": cols["open"], "close": cols["close"], "x": x, "lot": lots[j],
                                   "flag": flag, "_split": cols["_split"]},
                                  index=pd.MultiIndex.from_arrays([times[a:b], [f"P{j}"] * (b - a)],
                                                                  names=["time", "inst"]))[keep])
    return pd.concat(parts).sort_index()


def columns(s=None, df=None):
    """A one-instrument golden's engine inputs (prices as cent counts), one array per input."""
    s = strategy() if s is None else s
    arrays, _ = s._columns(frame() if df is None else df, {})
    return s, arrays


def panel_columns(s, df):
    """A panel golden's engine inputs: (program, (T, N) grids per input, presence (T, N))."""
    long = _panel.from_long(df, {})
    g = _panel.grid(long)
    long.src[Strategy.DELIST_INPUT] = delist_flags(g)
    arrays = []
    for name, ty in s.inputs:
        a = np.asarray(long.src[name], dtype=float)
        if ty.tick is not None:
            from weir import ticks
            a = ticks.tick_counts(a, ty.tick, name)
        arrays.append(a)
    return s, [_panel.lay_out(g, a) for a in arrays], g.presence


def portfolio_one():
    """The portfolio's ``.golden``: lane P0 alone, delisting on its last bar."""
    df = portfolio_frame().xs("P0", level=1)
    df = df.assign(_delist=0.0)
    df.iloc[-1, df.columns.get_loc("_delist")] = 1.0
    return columns(pf, df)


def _hex(v) -> str:
    return f"{np.float64(v).view(np.uint64):016x}"


HEADER = "# Never regenerate it: a change to these bits is a change to what saved programs compute.\n"
ROW_HELP = ("# One row per tick: each input's f64 bits, `->`, each output's f64 bits (16 hex digits). Outputs match bit "
            "for bit, NaNs included.\n")
CELL_HELP = ("# `lanes N rows T`, then one line per present cell, by row then lane:\n# `row lane: each input's f64 bits "
             "-> each output's f64 bits` (16 hex digits). Outputs match bit for bit, NaNs included.\n")


def _write_one(path, prog_text, prog, cols, comment, what):
    from weir import engine_py
    with open(path + ".weir-ir", "w") as f:
        f.write(comment)
        f.write(prog_text)
    out = np.asarray(engine_py.PyProgram(prog.ir, prog.program_text).batch(cols))
    with open(path + ".golden", "w") as f:
        f.write(f"# Expected output of {os.path.basename(path)}.weir-ir, written once by Weir's Python reference "
                f"engine (the Rust engine agreed).\n# {what}\n" + HEADER + ROW_HELP)
        for i in range(len(cols[0])):
            f.write(" ".join(_hex(c[i]) for c in cols) + " -> " + " ".join(_hex(v) for v in out[:, i]) + "\n")


def _write_panel(path, prog, grids, presence, what):
    from weir import engine_py
    cube = engine_py.PyProgram(prog.ir, prog.program_text).batch_panel(grids, presence)
    T, N = presence.shape
    with open(path + ".panel-golden", "w") as f:
        f.write(f"# Expected output of {os.path.basename(path)}.weir-ir on a panel, written once by Weir's Python "
                f"reference engine (the Rust engine agreed).\n# {what}\n" + HEADER + CELL_HELP)
        f.write(f"lanes {N} rows {T}\n")
        for r in range(T):
            for lane in range(N):
                if presence[r, lane]:
                    ins = " ".join(_hex(c[r, lane]) for c in grids)
                    f.write(f"{r} {lane}: {ins} -> " + " ".join(_hex(v) for v in cube[:, r, lane]) + "\n")


def write(golden_dir):  # pragma: no cover - run once, by hand
    """Write the files with the Python engine."""
    import warnings
    warnings.simplefilter("ignore")
    s, cols = columns()
    _write_one(os.path.join(golden_dir, "v18_splits"), s.saved_ir(), s, cols,
               "# design 0020's broker across splits (IR 18, flag bit 1) with capacity, on a cent grid\n",
               "Six splits from 1-for-20 to 10-for-1, one on a bar without prices; frozen stops, limits, rests.")
    p = panel_strategy()
    _, grids, presence = panel_columns(p, panel_frame())
    path = os.path.join(golden_dir, "v18_splits_panel")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0020's broker across splits (IR 18, flag bit 1) with sleeves and capacity, on a cent "
                "grid\n")
        f.write(p.saved_ir())
    _write_panel(path, p, grids, presence, "Four instruments, one listing late, one delisting, each with its "
                 "own splits.")
    _, cols = portfolio_one()
    path = os.path.join(golden_dir, "v18_portfolio_splits")
    _write_one(path, pf.saved_ir(), pf, cols,
               "# design 0020's portfolio across splits (IR 18, flag bit 1): lots, cash in lieu, a cent grid\n",
               "Lane P0 alone, delisting on its last bar.")
    _, grids, presence = panel_columns(pf, portfolio_frame())
    _write_panel(path, pf, grids, presence, "Five instruments with lots of 1, 5 and 0.5 and fractional units, "
                 "one listing late, one delisting, each with its own splits.")


if __name__ == "__main__":  # pragma: no cover
    write(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "golden"))
