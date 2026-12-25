"""The programs and data of ``tests/golden/v30_sizing*`` (design 0036, phase
3). Imported by the tests (``tests/test_sizing.py``, ``Goldens``), which check
that the golden files still describe them and that the data holds what §8 asks
of them; the files themselves were written once by the Python engine
(``write``) and are never regenerated.

- ``v30_sizing`` (``.golden``): one instrument on a quarter grid, buy and sell
  stops good for three bars, sized by ``risk()`` of a series at the decision
  (their own level against a stop relative to the fill), in lots of 5 (sizes
  that round to 0, that are NaN, 0, negative or infinite, and buys that cost
  more than the cash after a gap), and bars without prices while an entry
  waits.
- ``v30_sizing_panel`` (``.panel-golden``): sleeves on five instruments off a
  grid, stop-and-reverse market entries sized by a percent of equity series at
  the decision (the open position marked), each instrument's lot an input,
  with margin cutting some at the fill, lanes listing late, delisting with a
  position open, and gaps in a lane's rows.
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

from weir import (Costs, Margin, Orders, Price, Ratio, Volume, as_float, from_entry, percent_of_equity,  # noqa: E402
                  risk, stop, where)
from weir.orders import Strategy, delist_flags  # noqa: E402
from weir import panel as _panel  # noqa: E402

from entry_orders_golden_program import _prices  # noqa: E402
from margin_golden_program import HEADER, _hex, _inputs  # noqa: E402

QUARTER = Price(tick=0.25)
ROWS = 400
LANES, PANEL_ROWS = 5, 200


def strategy() -> Strategy:
    def rules(open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER, sig: Ratio, x: Ratio) -> Orders:
        level = where(sig > 0.0, as_float(high), as_float(low)) * (1.0 + 0.001 * sig)
        return Orders(entry=sig, entry_type=stop(level), expire=3, stop=from_entry(-0.01), target=from_entry(0.02),
                      size=risk(x))
    return Strategy(rules, "v30_sizing", size_at="decision", lot=5, capital=8_000.0,
                    costs=Costs(commission_pct=0.03, slippage_ticks=1))


def panel_strategy() -> Strategy:
    def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio, x: Ratio, lots: Volume) -> Orders:
        return Orders(entry=sig, when_in_position="reverse", stop=from_entry(-0.02), size=percent_of_equity(x))
    return Strategy(rules, "v30_sizing_panel", size_at="decision", lot="lots",
                    costs=Costs(commission_per_unit=0.01, slippage=0.01),
                    margin=Margin(0.25, 0.2, 0.5), capital=10_000.0 * LANES, sleeves=LANES)


def _signals(rng, T, flip=0.3):
    return np.where(rng.random(T) < flip, rng.choice([1.0, -1.0], T), 0.0)


def _sizes(rng, T, base):
    x = base * rng.choice([0.01, 0.5, 1.0, 1.5], T, p=[0.1, 0.3, 0.3, 0.3])
    u = rng.random(T)
    for lo, v in ((0.0, np.nan), (0.03, 0.0), (0.06, -2.0), (0.09, np.inf)):
        x[(u >= lo) & (u < lo + 0.03)] = v
    return x


def frame() -> pd.DataFrame:
    rng = np.random.default_rng(3_640)
    o, h, lo, c = _prices(rng, ROWS, tick=0.25)
    sig = _signals(rng, ROWS, flip=0.4)
    nan = np.zeros(ROWS, bool)
    nan[[41, 42, 190, 333]] = True
    for x in (o, h, lo, c):
        x[nan] = np.nan
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "sig": sig, "x": _sizes(rng, ROWS, 90.0)},
                        index=pd.date_range("2024-03-01", periods=ROWS, freq="1h"))


def panel_frame() -> pd.DataFrame:
    rng = np.random.default_rng(3_641)
    times = pd.date_range("2024-03-01", periods=PANEL_ROWS, freq="1h")
    spans = [(0, PANEL_ROWS), (0, 150), (30, PANEL_ROWS), (60, 170), (0, 120)]
    lots = [5.0, 0.001, 10.0, 0.5, np.nan]  # the last trades fractions
    parts = []
    for j, (a, b) in enumerate(spans):
        o, h, lo, c = _prices(rng, b - a)
        df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "sig": _signals(rng, b - a, flip=0.35),
                           "x": _sizes(rng, b - a, 300.0), "lots": lots[j]})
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
    path = os.path.join(golden_dir, "v30_sizing")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0036's sizing (IR 30): stops good for three bars on a quarter grid, sized by risk() of a "
                "series at the decision, in lots of 5\n")
        f.write(s.saved_ir())
    out = np.asarray(prog.batch(cols))
    with open(path + ".golden", "w") as f:
        f.write("# Expected output of v30_sizing.weir-ir, written once by Weir's Python reference engine "
                "(the Rust engine agreed).\n" + HEADER +
                "# One row per tick: each input's f64 bits, `->`, each output's f64 bits (16 hex digits). "
                "Outputs match bit for bit, NaNs included.\n")
        for i in range(len(cols[0])):
            f.write(" ".join(_hex(c[i]) for c in cols) + " -> " + " ".join(_hex(v) for v in out[:, i]) + "\n")
    s, grids, presence = panel_columns()
    prog = engine_py.PyProgram(s.ir, s.program_text)
    T, N = presence.shape
    cube = prog.batch_panel(grids, presence)   # (outputs, T, N)
    path = os.path.join(golden_dir, "v30_sizing_panel")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0036's sizing (IR 30) with sleeves: stop-and-reverse sized by a percent of equity series at "
                "the decision, a lot per instrument, margin, on five instruments with late listings, delistings and "
                "gaps\n")
        f.write(s.saved_ir())
    with open(path + ".panel-golden", "w") as f:
        f.write("# Expected output of v30_sizing_panel.weir-ir on a panel, written once by Weir's Python "
                "reference engine (the Rust engine agreed).\n# Five instruments, one listing late, three delisting, "
                "gaps in each one's rows.\n" + HEADER +
                "# `lanes N rows T`, then one line per present cell, by row then lane:\n"
                "# `row lane: each input's f64 bits -> each output's f64 bits` (16 hex digits). Outputs match bit for "
                "bit, NaNs included.\n")
        f.write(f"lanes {N} rows {T}\n")
        for r in range(T):
            for lane in range(N):
                if presence[r, lane]:
                    ins = " ".join(_hex(c[r, lane]) for c in grids)
                    f.write(f"{r} {lane}: {ins} -> " + " ".join(_hex(v) for v in cube[:, r, lane]) + "\n")


if __name__ == "__main__":  # pragma: no cover
    write(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "golden"))
