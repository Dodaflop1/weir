"""The programs and data of ``tests/golden/v22_trade_management*`` (design
0036, phase 2). Imported by the tests (``tests/test_trade_management.py``,
``Goldens``), which check that the golden files still describe them and that
the data holds what §8 asks of them; the files themselves were written once by
the Python engine (``write``) and are never regenerated.

- ``v22_trade_management`` (``.golden``): one instrument on a quarter grid,
  buy and sell stop-limits good for two bars (some gapped past their cap and
  filled as limits on a later fall, where the best price counts only the path
  after the fill), brackets on the fill bar (stops filled on the path after an
  intrabar fill, and a fill-bar stop already passed at the fill), a stop and a
  target relative to the fill, re-read at each close, ``Breakeven(moves=
  "stop")`` with an offset (the floor holds against the looser stop the rules
  keep giving), and bars without prices.
- ``v22_trade_management_panel`` (``.panel-golden``): sleeves on five
  instruments off a grid, stop-and-reverse market entries with fill-bar
  brackets (a reversal at the open, then a stop of the new position: two exit
  slots), a trailing stop re-read at each close (half the bar's range behind
  the best price, two bars' ranges on a signal bar, so the ratchet holds it
  when the distance widens) with an activation level, margin with
  liquidations on fill bars, lanes listing late, delisting with a position
  open, and gaps in a lane's rows.
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

from weir import (Breakeven, Costs, Margin, Orders, Price, Ratio, as_float, from_entry,  # noqa: E402
                  lag, percent_of_equity, stop_limit, trail, units, where)
from weir.orders import Strategy, delist_flags  # noqa: E402
from weir import panel as _panel  # noqa: E402

from entry_orders_golden_program import _prices  # noqa: E402
from margin_golden_program import HEADER, _hex, _inputs  # noqa: E402

QUARTER = Price(tick=0.25)
ROWS = 400
LANES, PANEL_ROWS = 5, 200


def strategy() -> Strategy:
    def rules(open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER, sig: Ratio) -> Orders:
        level = where(sig > 0.0, as_float(high), as_float(low)) * (1.0 + 0.002 * sig)
        return Orders(entry=sig, entry_type=stop_limit(level, level * (1.0 + 0.001 * sig)), expire=2,
                      stop=from_entry(-0.012),
                      target=from_entry(0.03), breakeven=Breakeven(from_entry(0.008), offset=from_entry(0.001)),
                      exits_on_fill_bar=True)
    return Strategy(rules, "v22_trade_management", size=units(20),
                    costs=Costs(commission_pct=0.03, slippage_ticks=1), capital=10_000.0)


def panel_strategy() -> Strategy:
    def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio) -> Orders:
        return Orders(entry=sig, when_in_position="reverse",
                      stop=trail((high - low) * (0.5 + 1.5 * sig * sig), activate=from_entry(0.002)),
                      target=from_entry(0.03),
                      exits_on_fill_bar=True, exit_on_close=lag(sig, 3) > 0.5)
    return Strategy(rules, "v22_trade_management_panel", size=percent_of_equity(2000),
                    costs=Costs(commission_per_unit=0.01, slippage=0.01),
                    margin=Margin(0.04, 0.035, 0.5), capital=10_000.0 * LANES, sleeves=LANES)


def _signals(rng, T, flip=0.3):
    return np.where(rng.random(T) < flip, rng.choice([1.0, -1.0], T), 0.0)


def frame() -> pd.DataFrame:
    rng = np.random.default_rng(3_636)
    o, h, lo, c = _prices(rng, ROWS, tick=0.25)
    sig = _signals(rng, ROWS, flip=0.4)
    nan = np.zeros(ROWS, bool)
    nan[[41, 42, 190, 333]] = True
    for x in (o, h, lo, c):
        x[nan] = np.nan
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "sig": sig},
                        index=pd.date_range("2024-03-01", periods=ROWS, freq="1h"))


def panel_frame() -> pd.DataFrame:
    rng = np.random.default_rng(3_637)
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
    path = os.path.join(golden_dir, "v22_trade_management")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0036's trade management (IR 22): stop-limits good for two bars on a quarter grid, brackets "
                "on the fill bar, a stop, a target and a breakeven that moves the stop\n")
        f.write(s.saved_ir())
    out = np.asarray(prog.batch(cols))
    with open(path + ".golden", "w") as f:
        f.write("# Expected output of v22_trade_management.weir-ir, written once by Weir's Python reference engine "
                "(the Rust engine agreed).\n" + HEADER +
                "# One row per tick: each input's f64 bits, `->`, each output's f64 bits (16 hex digits). "
                "Outputs match bit for bit, NaNs included.\n")
        for i in range(len(cols[0])):
            f.write(" ".join(_hex(c[i]) for c in cols) + " -> " + " ".join(_hex(v) for v in out[:, i]) + "\n")
    s, grids, presence = panel_columns()
    prog = engine_py.PyProgram(s.ir, s.program_text)
    T, N = presence.shape
    cube = prog.batch_panel(grids, presence)   # (outputs, T, N)
    path = os.path.join(golden_dir, "v22_trade_management_panel")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0036's trade management (IR 22) with sleeves: stop-and-reverse with fill-bar brackets, a "
                "trailing stop with an activation level, margin, on five instruments with late listings, "
                "delistings and gaps\n")
        f.write(s.saved_ir())
    with open(path + ".panel-golden", "w") as f:
        f.write("# Expected output of v22_trade_management_panel.weir-ir on a panel, written once by Weir's Python "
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
