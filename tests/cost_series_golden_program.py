"""The programs and data of ``tests/golden/v23_cost_series*`` (design 0039,
phase 2). Imported by the tests (``tests/test_cost_series.py``, ``Goldens``),
which check that the golden files still describe them and that the data holds
what §8 asks of them; the files themselves were written once by the Python
engine (``write``) and are never regenerated.

- ``v23_cost_series`` (``.golden``): one instrument on a quarter grid, 15-minute
  bars across New York's spring DST change, stop-and-reverse with a
  market-on-close argument (all three adverse columns), capacity with impact;
  ``slippage`` a New York timetable heavy at the open with ``bar=`` (a
  market-on-close priced at its bar's end), ``half_spread`` a ticked series
  with NaN runs, ``slippage_pct`` a percent series with invalid values and
  ``max_age=3``, and a constant ``half_spread_pct``, all rounded once per
  fill with impact; bars without prices.
- ``v23_cost_series_panel`` (``.panel-golden``): sleeves on four instruments off
  a grid, a resting limit entry, margin with liquidations; ``slippage`` a series
  per instrument with a warm-up and invalid runs, ``half_spread_pct`` a London
  timetable crossing midnight on weekdays, a constant ``slippage_pct``; lanes
  listing late, delisting, and gaps in a lane's rows.
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

from weir import (Calendar, Capacity, Costs, Margin, Orders, Price, Ratio, Volume, by_time, from_entry,  # noqa: E402
                  lag, limit, percent_of_equity, units)
from weir.orders import Strategy, delist_flags  # noqa: E402
from weir import panel as _panel  # noqa: E402

from entry_orders_golden_program import _prices  # noqa: E402
from margin_golden_program import HEADER, _hex, _inputs  # noqa: E402

QUARTER = Price(tick=0.25)
ROWS = 400
LANES, PANEL_ROWS = 4, 180
NEW_YORK = Calendar("America/New_York", start="2000-01-01", end="2040-12-31")
LONDON = Calendar("Europe/London", start="2000-01-01", end="2040-12-31")


def open_heavy():
    # windows that end inside a 15-minute bar: its start and its end (a market-on-close's) read different values
    return by_time([("09:30", "09:40", 0.75), ("09:40", "10:30", 0.5), ("15:50", "16:00", 0.4)], 0.1,
                   calendar=NEW_YORK, bar="15min")


def overnight():
    return by_time([("22:00", "02:00", 0.06, "Mon-Fri"), ("08:00", "08:30", 0.03)], 0.01, calendar=LONDON)


def strategy() -> Strategy:
    def rules(open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER, volume: Volume, sig: Ratio,
              spread: QUARTER, slip_pct: Ratio) -> Orders:
        return Orders(entry=sig, stop=from_entry(-0.015), target=from_entry(0.02), when_in_position="reverse",
                      exit_on_close=lag(sig, 2) < 0.0,
                      costs=Costs(commission_pct=0.03, slippage=open_heavy(), half_spread=spread,
                                  slippage_pct=slip_pct, half_spread_pct=0.01, max_age=3))
    return Strategy(rules, "v23_cost_series", size=units(20), capacity=Capacity(0.25, impact=0.02),
                    capital=10_000.0)


def panel_strategy() -> Strategy:
    def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio, slip: Price) -> Orders:
        return Orders(entry=sig, entry_type=limit(close * (1.0 - 0.004 * sig)), stop=from_entry(-0.08),
                      target=from_entry(0.04),
                      costs=Costs(commission_per_unit=0.01, slippage=slip, half_spread_pct=overnight(),
                                  slippage_pct=0.02))
    return Strategy(rules, "v23_cost_series_panel", size=percent_of_equity(400), margin=Margin(0.25, 0.22, 0.5),
                    capital=10_000.0 * LANES, sleeves=LANES)


def _signals(rng, T, flip=0.3):
    return np.where(rng.random(T) < flip, rng.choice([1.0, -1.0], T), 0.0)


def _invalid(rng, v, runs=3):
    v = v.copy()
    u = rng.random(len(v))
    v[u < 0.05] = np.nan
    v[(u >= 0.05) & (u < 0.07)] = -1.0
    for _ in range(runs):
        a = int(rng.integers(0, len(v)))
        v[a:a + int(rng.integers(3, 8))] = np.nan
    return v


def frame() -> pd.DataFrame:
    rng = np.random.default_rng(3_941)
    o, h, lo, c = _prices(rng, ROWS, tick=0.25)
    sig = _signals(rng, ROWS)
    volume = rng.choice([20.0, 60.0, 400.0, 5_000.0], ROWS)
    nan = np.zeros(ROWS, bool)
    nan[[51, 52, 200, 317]] = True
    for x in (o, h, lo, c):
        x[nan] = np.nan
    spread = _invalid(rng, rng.integers(0, 3, ROWS) * 0.25)
    spread[spread < 0] = -0.25  # on the grid
    slip_pct = _invalid(rng, rng.choice([0.0, 0.02, 0.05], ROWS))
    slip_pct[rng.random(ROWS) < 0.02] = 120.0  # a percent of 100 or more is invalid
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": volume, "sig": sig,
                         "spread": spread, "slip_pct": slip_pct},
                        index=pd.date_range("2024-03-08 13:00", periods=ROWS, freq="15min"))


def panel_frame() -> pd.DataFrame:
    rng = np.random.default_rng(3_942)
    times = pd.date_range("2024-03-27 18:00", periods=PANEL_ROWS, freq="1h")  # across London's spring change
    spans = [(0, PANEL_ROWS), (0, 140), (30, PANEL_ROWS), (50, 160)]
    parts = []
    for j, (a, b) in enumerate(spans):
        o, h, lo, c = _prices(rng, b - a)
        slip = _invalid(rng, rng.random(b - a) * 0.03)
        slip[:int(rng.integers(3, 12))] = np.nan  # a warm-up
        df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "sig": _signals(rng, b - a, flip=0.35),
                           "slip": slip})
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
    path = os.path.join(golden_dir, "v23_cost_series")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0039's cost series (IR 23): stop-and-reverse on a quarter grid with a market-on-close and "
                "capacity; a timetable, a ticked series and a percent series with max_age, rounded once per fill\n")
        f.write(s.saved_ir())
    out = np.asarray(prog.batch(cols))
    with open(path + ".golden", "w") as f:
        f.write("# Expected output of v23_cost_series.weir-ir, written once by Weir's Python reference engine "
                "(the Rust engine agreed).\n" + HEADER +
                "# One row per tick: each input's f64 bits, `->`, each output's f64 bits (16 hex digits). "
                "Outputs match bit for bit, NaNs included.\n")
        for i in range(len(cols[0])):
            f.write(" ".join(_hex(c[i]) for c in cols) + " -> " + " ".join(_hex(v) for v in out[:, i]) + "\n")
    s, grids, presence = panel_columns()
    prog = engine_py.PyProgram(s.ir, s.program_text)
    T, N = presence.shape
    cube = prog.batch_panel(grids, presence)   # (outputs, T, N)
    path = os.path.join(golden_dir, "v23_cost_series_panel")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0039's cost series (IR 23) with sleeves: a series per instrument and a timetable crossing "
                "midnight, a resting limit entry, margin with liquidations, on four instruments\n")
        f.write(s.saved_ir())
    with open(path + ".panel-golden", "w") as f:
        f.write("# Expected output of v23_cost_series_panel.weir-ir on a panel, written once by Weir's Python "
                "reference engine (the Rust engine agreed).\n# Four instruments, one listing late, delistings, "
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
