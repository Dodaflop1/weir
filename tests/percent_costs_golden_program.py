"""The programs and data of ``tests/golden/v21_percent_costs*`` (design 0039,
phase 1). Imported by the tests (``tests/test_percent_costs.py``,
``Goldens``), which check that the golden files still describe them and that
the data holds what §8 asks of them; the files themselves were written once by
the Python engine (``write``) and are never regenerated.

- ``v21_percent_costs`` (``.golden``): one instrument on a quarter grid,
  stop-and-reverse with a market-on-close argument (two exit slots, so all
  three adverse columns), ``slippage_pct`` and ``half_spread_pct`` on top of a
  whole tick of slippage and an off-grid half spread (D9: one round-up per
  fill), capacity with impact (which joins that round-up), brackets from the
  fill, gaps through them, and bars without prices.
- ``v21_percent_costs_panel`` (``.panel-golden``): sleeves on five instruments
  off a grid, a resting limit entry, ``slippage`` plus ``slippage_pct``,
  margin with liquidations (a percent of the liquidation level), lanes listing
  late, delisting with a position open, and gaps in a lane's rows.
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

from weir import (Capacity, Costs, Margin, Orders, Price, Ratio, Volume, from_entry, lag, limit,  # noqa: E402
                  percent_of_equity, units)
from weir.orders import Strategy, delist_flags  # noqa: E402
from weir import panel as _panel  # noqa: E402

from entry_orders_golden_program import _prices  # noqa: E402
from margin_golden_program import HEADER, _hex, _inputs  # noqa: E402

QUARTER = Price(tick=0.25)
ROWS = 400
LANES, PANEL_ROWS = 5, 200


def strategy() -> Strategy:
    def rules(open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER, volume: Volume, sig: Ratio) -> Orders:
        return Orders(entry=sig, stop=from_entry(-0.015), target=from_entry(0.02), when_in_position="reverse",
                      exit_on_close=lag(sig, 2) < 0.0)
    return Strategy(rules, "v21_percent_costs", size=units(20),
                    costs=Costs(commission_pct=0.03, slippage_ticks=1, half_spread=0.1, slippage_pct=0.04,
                                half_spread_pct=0.015),
                    capacity=Capacity(0.25, impact=0.02), capital=10_000.0)


def panel_strategy() -> Strategy:
    def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio) -> Orders:
        return Orders(entry=sig, entry_type=limit(close * (1.0 - 0.004 * sig)), stop=from_entry(-0.08),
                      target=from_entry(0.04))
    return Strategy(rules, "v21_percent_costs_panel", size=percent_of_equity(400),
                    costs=Costs(commission_per_unit=0.01, slippage=0.01, slippage_pct=0.08),
                    margin=Margin(0.25, 0.22, 0.5), capital=10_000.0 * LANES, sleeves=LANES)


def _signals(rng, T, flip=0.3):
    return np.where(rng.random(T) < flip, rng.choice([1.0, -1.0], T), 0.0)


def frame() -> pd.DataFrame:
    rng = np.random.default_rng(3_939)
    o, h, lo, c = _prices(rng, ROWS, tick=0.25)
    sig = _signals(rng, ROWS)
    volume = rng.choice([20.0, 60.0, 400.0, 5_000.0], ROWS)
    nan = np.zeros(ROWS, bool)
    nan[[51, 52, 200, 317]] = True
    for x in (o, h, lo, c):
        x[nan] = np.nan
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": volume, "sig": sig},
                        index=pd.date_range("2024-03-01", periods=ROWS, freq="1h"))


def panel_frame() -> pd.DataFrame:
    rng = np.random.default_rng(3_940)
    times = pd.date_range("2024-03-01", periods=PANEL_ROWS, freq="1h")
    spans = [(0, PANEL_ROWS), (0, 150), (30, PANEL_ROWS), (60, 170), (0, 120)]
    parts = []
    for j, (a, b) in enumerate(spans):
        o, h, lo, c = _prices(rng, b - a)
        df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "sig": _signals(rng, b - a, flip=0.35)})
        keep = rng.random(b - a) >= 0.06
        keep[0] = keep[-1] = True
        df = df[keep]
        df.index = pd.MultiIndex.from_arrays([times[a:b][keep], [f"X{j}"] * int(keep.sum())], names=["t", "inst"])
        parts.append(df)
    return pd.concat(parts).sort_index(level=0, kind="stable")


def columns():
    s, df = strategy(), frame()
    return s, [a for _, a in _inputs(s, df)]


def panel_columns():
    s, df = panel_strategy(), panel_frame()
    g = _panel.grid(_panel.from_long(df, {}))
    flags = delist_flags(g)
    arrays = []
    for name, a in _inputs(s, df):
        arrays.append(_panel.lay_out(g, flags.astype(float) if name == s.DELIST_INPUT else a))
    return s, arrays, g.presence


def write(golden_dir):  # pragma: no cover - run once, by hand
    """Write the four files with the Python engine."""
    from weir import engine_py
    s, cols = columns()
    prog = engine_py.PyProgram(s.ir, s.program_text)
    path = os.path.join(golden_dir, "v21_percent_costs")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0039's percent costs (IR 21): stop-and-reverse on a quarter grid with a market-on-close, "
                "percent slippage and half spread rounded once per fill with an off-grid half spread and impact\n")
        f.write(s.saved_ir())
    out = np.asarray(prog.batch(cols))
    with open(path + ".golden", "w") as f:
        f.write("# Expected output of v21_percent_costs.weir-ir, written once by Weir's Python reference engine "
                "(the Rust engine agreed).\n" + HEADER +
                "# One row per tick: each input's f64 bits, `->`, each output's f64 bits (16 hex digits). "
                "Outputs match bit for bit, NaNs included.\n")
        for i in range(len(cols[0])):
            f.write(" ".join(_hex(c[i]) for c in cols) + " -> " + " ".join(_hex(v) for v in out[:, i]) + "\n")
    s, grids, presence = panel_columns()
    prog = engine_py.PyProgram(s.ir, s.program_text)
    T, N = presence.shape
    cube = prog.batch_panel(grids, presence)   # (outputs, T, N)
    path = os.path.join(golden_dir, "v21_percent_costs_panel")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0039's percent costs (IR 21) with sleeves: a resting limit entry, slippage plus a percent, "
                "margin with liquidations, on five instruments with late listings, delistings and gaps\n")
        f.write(s.saved_ir())
    with open(path + ".panel-golden", "w") as f:
        f.write("# Expected output of v21_percent_costs_panel.weir-ir on a panel, written once by Weir's Python "
                "reference engine (the Rust engine agreed).\n# Five instruments, one listing late, three delisting, "
                "gaps in each one's rows.\n" + HEADER +
                "# `lanes N rows T`, then one line per present cell, by row then lane:\n"
                "# `row lane: each input's f64 bits -> each output's f64 bits` (16 hex digits). Outputs match bit for bit, "
                "NaNs included.\n")
        f.write(f"lanes {N} rows {T}\n")
        for r in range(T):
            for lane in range(N):
                if presence[r, lane]:
                    ins = " ".join(_hex(c[r, lane]) for c in grids)
                    f.write(f"{r} {lane}: {ins} -> " + " ".join(_hex(v) for v in cube[:, r, lane]) + "\n")


if __name__ == "__main__":  # pragma: no cover
    write(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "golden"))
