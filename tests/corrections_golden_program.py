"""The programs and data of ``tests/golden/v27_*`` (IR 27: LUC-176 and LUC-178). Imported by
``tests/test_corrections_ir27.py``, which checks that the golden files still describe them; the files themselves were
written once by the Python engine (``write``) and are never regenerated.

- ``v27_portfolio_missing`` (``.golden`` and ``.panel-golden``): a long/short portfolio of six instruments whose
  rebalances often fall on a day when a held instrument has no row: weights above and below what ``max_gross`` leaves,
  shorts held aside, costs.
- ``v27_rest_funding`` (``.golden``): one instrument with capacity, a funding series and stops and targets that gap at
  the open on thin bars, so that a part of the position stays and pays that bar's funding; brackets on the entry's bar.

The data come from integer draws only (prices in quarters), so the module gives the same bits on every platform."""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

from weir import Capacity, Costs, Orders, Price, Ratio, Volume, Weights, from_entry, portfolio, units  # noqa: E402
from weir import panel as _panel  # noqa: E402
from weir.orders import Strategy, delist_flags  # noqa: E402

LANES, PANEL_ROWS, ROWS = 6, 90, 240


@portfolio(name="v27_portfolio_missing", capital=100_000.0, long_only=False, max_gross=1.25, cash_buffer=0.0,
           costs=Costs(commission_pct=0.1))
def pf(open: Price, close: Price, w: Ratio, go: Ratio) -> Weights:
    return Weights(w, rebalance=go > 0.0)


def _walk(rng, T):
    c = 200 + np.cumsum(rng.integers(-5, 6, T))
    o = c + rng.integers(-3, 4, T)
    return np.maximum(o, 40) * 0.25, np.maximum(c, 40) * 0.25


def portfolio_frame() -> pd.DataFrame:
    rng = np.random.default_rng(176)
    times = pd.date_range("2024-01-01", periods=PANEL_ROWS, freq="1D", tz="UTC")
    go = (rng.random(PANEL_ROWS) < 0.5).astype(float)
    parts = []
    for j in range(LANES):
        o, c = _walk(rng, PANEL_ROWS)
        df = pd.DataFrame({"open": o, "close": c, "w": rng.integers(-3, 6, PANEL_ROWS) / 8.0, "go": go})
        df["t"], df["instrument"] = times, f"L{j}"
        keep = rng.random(PANEL_ROWS) >= 0.2
        keep[0] = j < 5
        keep[-1] = True
        parts.append(df[keep])
    return pd.concat(parts).set_index(["t", "instrument"]).sort_index()


def strategy() -> Strategy:
    def rules(open: Price, high: Price, low: Price, close: Price, volume: Volume, sig: Ratio, fund: Price) -> Orders:
        return Orders(entry=sig, stop=from_entry(-0.015625), target=from_entry(0.03125), funding=fund,
                      exits_on_fill_bar=True)
    return Strategy(rules, "v27_rest_funding", size=units(1000), capital=1_000_000.0, bar="1h",
                    capacity=Capacity(0.1))


def frame() -> pd.DataFrame:
    rng = np.random.default_rng(178)
    o, c = _walk(rng, ROWS)
    up, down = rng.integers(0, 3, ROWS) * 0.25, rng.integers(0, 3, ROWS) * 0.25
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + up, "low": np.minimum(o, c) - down, "close": c,
                         "volume": rng.choice([0.0, 2000.0, 6000.0, 1e6], ROWS),
                         "sig": rng.integers(-1, 2, ROWS).astype(float), "fund": rng.integers(-4, 9, ROWS) / 64.0},
                        index=pd.date_range("2024-01-01", periods=ROWS, freq="1h", tz="UTC"))


def _inputs(prog, df):
    times = df.index.get_level_values(0) if isinstance(df.index, pd.MultiIndex) else df.index
    us = np.asarray(times.as_unit("us").asi8).astype(float)
    return [None if n == "_delist" else us if ty.is_time else df[n].to_numpy(dtype=float) for n, ty in prog.inputs]


def columns():
    s = strategy()
    return s, _inputs(s, frame())


def portfolio_one():
    """The portfolio on one instrument, delisting on its last bar."""
    df = portfolio_frame().xs("L0", level=1)
    last = np.r_[np.zeros(len(df) - 1), 1.0]
    return pf, [last if a is None else a for a in _inputs(pf, df)]


def panel_columns():
    df = portfolio_frame()
    g = _panel.grid(_panel.from_long(df, {}))
    flags = delist_flags(g).astype(float)
    return pf, [_panel.lay_out(g, flags if a is None else a) for a in _inputs(pf, df)], g.presence


def _hex(v) -> str:
    return f"{np.float64(v).view(np.uint64):016x}"


HEADER = "# Never regenerate it: a change to these bits is a change to what saved programs compute.\n"


def write(golden_dir):  # pragma: no cover - run once, by hand
    """Write the files with the Python engine."""
    from weir import engine_py
    for (prog, cols), what in ((columns(), "funding on the rest of an exit part-filled at the open (IR 27, LUC-178)"),
                               (portfolio_one(), "a portfolio that sizes on the whole account when a held instrument "
                                                 "has no row (IR 27, LUC-176)")):
        path = os.path.join(golden_dir, prog.name)
        with open(path + ".weir-ir", "w") as f:
            f.write(f"# {what}\n" + prog.saved_ir())
        out = np.asarray(engine_py.PyProgram(prog.ir, prog.program_text).batch(cols))
        with open(path + ".golden", "w") as f:
            f.write(f"# Expected output of {prog.name}.weir-ir, written once by Weir's Python reference engine "
                    "(the Rust engine agreed).\n" + HEADER +
                    "# One row per tick: each input's f64 bits, `->`, each output's f64 bits (16 hex digits). "
                    "Outputs match bit for bit, NaNs included.\n")
            for i in range(len(cols[0])):
                f.write(" ".join(_hex(c[i]) for c in cols) + " -> " + " ".join(_hex(v) for v in out[:, i]) + "\n")
    prog, grids, presence = panel_columns()
    T, N = presence.shape
    cube = engine_py.PyProgram(prog.ir, prog.program_text).batch_panel(grids, presence)
    with open(os.path.join(golden_dir, prog.name + ".panel-golden"), "w") as f:
        f.write(f"# Expected output of {prog.name}.weir-ir on a panel, written once by Weir's Python reference engine "
                "(the Rust engine agreed).\n# Six instruments, a fifth of their rows missing.\n" + HEADER +
                "# `lanes N rows T`, then one line per present cell, by row then lane:\n"
                "# `row lane: each input's f64 bits -> each output's f64 bits` (16 hex digits). Outputs match bit for "
                "bit, NaNs included.\n")
        f.write(f"lanes {N} rows {T}\n")
        for r in range(T):
            for lane in range(N):
                if presence[r, lane]:
                    f.write(f"{r} {lane}: " + " ".join(_hex(c[r, lane]) for c in grids) + " -> "
                            + " ".join(_hex(v) for v in cube[:, r, lane]) + "\n")
