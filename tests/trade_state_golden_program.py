"""The programs and data of ``tests/golden/v31_trade_state*`` (design 0036,
phase 4). Imported by the tests (``tests/test_trade_state.py``, ``Goldens``),
which check that the golden files still describe them and that the data holds
what §8 asks of them; the files themselves were written once by the Python
engine (``write``) and are never regenerated.

- ``v31_trade_state`` (``.golden``): one instrument on a quarter grid, buy and
  sell stops with brackets acting on the fill bar, whose rules read the trade
  through kernels with state (a rolling mean of its open profit in money, a
  lag, a scan), in its exit, its stop (behind the best price once in a trade)
  and its size (halved after a stop-out); bars without prices inside trades,
  and splits.
- ``v31_trade_state_panel`` (``.panel-golden``): sleeves on five instruments
  off a grid, stop-and-reverse market entries whose exits read R and the bars
  in the trade, with margin, lanes listing late, delisting with a position
  open, and gaps in a lane's rows.
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

from weir import (Costs, Margin, Orders, Price, Ratio, Trade, as_float, from_entry, lag, notional, risk,  # noqa: E402
                  rolling_mean, scan, stop, where)
from weir.orders import Strategy, delist_flags  # noqa: E402
from weir import panel as _panel  # noqa: E402

from entry_orders_golden_program import _prices  # noqa: E402
from margin_golden_program import HEADER, _hex, _inputs  # noqa: E402

QUARTER = Price(tick=0.25)
ROWS = 400
LANES, PANEL_ROWS = 5, 200


def strategy() -> Strategy:
    def rules(open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER, sig: Ratio, trade: Trade) -> Orders:
        level = where(sig > 0.0, as_float(high), as_float(low)) * (1.0 + 0.001 * sig)
        fading = rolling_mean(trade.open_pnl, 3) < lag(trade.open_pnl, 3)
        losses = scan(0.0, lambda n: where(trade.exit_reason == 1, n + 1.0, where(trade.exited, 0.0, n)))
        trailed = as_float(trade.best) * (1.0 - 0.04 * trade.side)
        first = as_float(close) * (1.0 - 0.04 * where(sig < 0.0, -1.0, 1.0))
        return Orders(entry=sig, entry_type=stop(level), expire=3, exits_on_fill_bar=True,
                      stop=where(trade.in_position, trailed, first), target=from_entry(0.06),
                      exit=fading & (trade.bars >= 3.0), size=notional(where(losses >= 2.0, 1_000.0, 2_000.0)))
    return Strategy(rules, "v31_trade_state", splits=True, capital=8_000.0,
                    costs=Costs(commission_pct=0.03, slippage_ticks=1))


def panel_strategy() -> Strategy:
    def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio, trade: Trade) -> Orders:
        return Orders(entry=where(trade.filled, 0.0, sig), when_in_position="reverse", stop=from_entry(-0.03),
                      exit=(trade.open_r > 1.0) | (trade.bars >= 12.0) & (trade.open_profit < 0.0), size=risk(700.0))
    return Strategy(rules, "v31_trade_state_panel", costs=Costs(commission_per_unit=0.01, slippage=0.01),
                    margin=Margin(0.25, 0.2, 0.5), capital=10_000.0 * LANES, sleeves=LANES)


def frame() -> pd.DataFrame:
    rng = np.random.default_rng(3_650)
    o, h, lo, c = _prices(rng, ROWS, tick=0.25)
    nan = np.zeros(ROWS, bool)
    nan[[41, 42, 97, 190, 191, 333]] = True
    for x in (o, h, lo, c):
        x[nan] = np.nan
    split = np.ones(ROWS)
    split[[41, 184, 243]] = 2.0, 0.5, 1.5  # the first on a bar without prices, each inside a trade
    o, h, lo, c = (np.round(x / np.cumprod(split) * 4.0) / 4.0 for x in (o, h, lo, c))  # still on the grid, in order
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c,
                         "sig": np.where(rng.random(ROWS) < 0.4, rng.choice([1.0, -1.0], ROWS), 0.0),
                         "_split": split}, index=pd.date_range("2024-03-01", periods=ROWS, freq="1h"))


def panel_frame() -> pd.DataFrame:
    rng = np.random.default_rng(3_651)
    times = pd.date_range("2024-03-01", periods=PANEL_ROWS, freq="1h")
    parts = []
    for j, (a, b) in enumerate([(0, PANEL_ROWS), (0, 150), (30, PANEL_ROWS), (60, 170), (0, 120)]):
        o, h, lo, c = _prices(rng, b - a)
        df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c,
                           "sig": np.where(rng.random(b - a) < 0.2, rng.choice([1.0, -1.0], b - a), 0.0)})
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
    arrays = [_panel.lay_out(g, flags.astype(float) if name == s.DELIST_INPUT else a) for name, a in _inputs(s, df)]
    return s, arrays, g.presence


def write(golden_dir):  # pragma: no cover - run once, by hand
    """Write the four files with the Python engine."""
    from weir import engine_py
    s, cols = columns()
    prog = engine_py.PyProgram(s.ir, s.program_text)
    path = os.path.join(golden_dir, "v31_trade_state")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0036's trade state (IR 31): buy and sell stops on a quarter grid, across splits, whose exit, "
                "stop and size read the trade\n")
        f.write(s.saved_ir())
    out = np.asarray(prog.batch(cols))
    with open(path + ".golden", "w") as f:
        f.write("# Expected output of v31_trade_state.weir-ir, written once by Weir's Python reference engine "
                "(the Rust engine agreed).\n" + HEADER +
                "# One row per tick: each input's f64 bits, `->`, each output's f64 bits (16 hex digits). "
                "Outputs match bit for bit, NaNs included.\n")
        for i in range(len(cols[0])):
            f.write(" ".join(_hex(c[i]) for c in cols) + " -> " + " ".join(_hex(v) for v in out[:, i]) + "\n")
    s, grids, presence = panel_columns()
    prog = engine_py.PyProgram(s.ir, s.program_text)
    T, N = presence.shape
    cube = prog.batch_panel(grids, presence)   # (outputs, T, N)
    path = os.path.join(golden_dir, "v31_trade_state_panel")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0036's trade state (IR 31) with sleeves: stop-and-reverse whose exits read R and the bars in "
                "the trade, margin, on five instruments with late listings, delistings and gaps\n")
        f.write(s.saved_ir())
    with open(path + ".panel-golden", "w") as f:
        f.write("# Expected output of v31_trade_state_panel.weir-ir on a panel, written once by Weir's Python "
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
