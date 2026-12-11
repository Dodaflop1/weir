"""The programs and data of ``tests/golden/v16_margin`` (design 0022, phase 2).
Imported by the tests (``tests/test_margin_rust.py``, ``Goldens``), which
check that the golden files still describe them and that the data holds what
§8.3 asks of them; the files themselves were written once by the Python engine
(``write``) and are never regenerated.

- ``v16_margin`` (``.golden``): one instrument on a quarter grid, a
  stop-and-reverse strategy levered to 300% of equity with a market-on-close
  argument and a stop, ``Margin(0.25, 0.15, 1%)`` with its own short rates,
  per-bar initial and maintenance series (NaN and out-of-range values among
  them), a borrow series with NaN (refused shorts), a funding series and
  constant funding every 8 hours, carry on borrowed cash, and spiky bars:
  liquidations intrabar, at a gapped open past the bankruptcy price, on fill
  bars and after reversals (two exits), entries cut by initial margin, bars
  without prices.
- ``v16_margin_panel`` (``.panel-golden``): sleeves on five instruments, with
  capacity (a 20% cap and impact), ``deficit="forgive"``, a fixed notional
  per entry (a sleeve that lost money levers up), lanes listing late,
  delisting with a position open, and gaps in a lane's rows.
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

from weir import (Bool, Capacity, Costs, Margin, Orders, Price, Ratio, Volume, from_entry, lag, notional,  # noqa: E402
                  percent_of_equity)
from weir.orders import Strategy, delist_flags  # noqa: E402
from weir import panel as _panel  # noqa: E402

QUARTER = Price(tick=0.25)
ROWS = 400
FLIP = 0.25
LANES, PANEL_ROWS = 5, 200


def _rules(P, policy):
    def rules(open: P, high: P, low: P, close: P, sig: Ratio, moc: Bool, im: Ratio, mm: Ratio, brw: Ratio,
              fund: Price) -> Orders:
        return Orders(entry=sig, stop=from_entry(-0.12), exit_on_close=lag(moc, 1), when_in_position=policy,
                      initial_margin=im, maintenance_margin=mm, borrow=brw, funding=fund)
    return rules


def strategy() -> Strategy:
    return Strategy(_rules(QUARTER, "reverse"), "v16_margin", size=percent_of_equity(300),
                    costs=Costs(commission_pct=0.04, commission_per_order=0.5, slippage_ticks=1),
                    capital=10_000.0,
                    margin=Margin(0.25, 0.15, 1.0, initial_short=0.34, maintenance_short=0.2),
                    borrow_pct=10.0, cash_pct=8.0, funding_pct=0.01, funding_every="8h", bar="1h")


def panel_strategy() -> Strategy:
    def rules(open: Price, high: Price, low: Price, close: Price, volume: Volume, sig: Ratio, moc: Bool,
              im: Ratio, mm: Ratio, brw: Ratio, fund: Price) -> Orders:
        return _rules(Price, "reverse")(open, high, low, close, sig, moc, im, mm, brw, fund)
    return Strategy(rules, "v16_margin_panel", size=notional(30_000.0),
                    costs=Costs(commission_pct=0.05, slippage=0.05), capital=10_000.0 * LANES, sleeves=LANES,
                    margin=Margin(0.2, 0.1, 0.5, deficit="forgive"), borrow_pct=20.0, bar="1h",
                    capacity=Capacity(0.2, impact=0.02))


def _prices(rng, T, tick=None):
    """Spiky OHLC: integer walks over 1024 with gaps of up to 40% and intrabar spikes of up to 45%."""
    close = np.maximum(np.cumsum(rng.integers(-1500, 1501, T)) + 102_400, 30_000).astype(float)
    gap = np.where(rng.random(T) < 0.08, rng.integers(-40_000, 40_001, T), 0)
    open_ = np.maximum(np.r_[close[:1], close[:-1]] + gap, 10_000)
    spike = np.where(rng.random(T) < 0.1, rng.integers(0, 45_000, T), 0)
    side = rng.random(T) < 0.5
    high = np.maximum(open_, close) + rng.integers(0, 1200, T) + np.where(side, spike, 0)
    low = np.maximum(np.minimum(open_, close) - rng.integers(0, 1200, T) - np.where(side, 0, spike), 2_000)
    o, h, lo, c = (x / 1024.0 for x in (open_, high, low, close))
    if tick:
        o, h, lo, c = (np.round(x / tick) * tick for x in (o, h, lo, c))
        h, lo = np.maximum.reduce([h, o, c]), np.minimum.reduce([lo, o, c])
    return o, h, lo, c


def _series(rng, T, close, flip=0.25, edge=True):
    sig = np.zeros(T)
    last = 1.0
    ahead = np.r_[close[6:], np.repeat(close[-1:], 6)] - close  # a column of data, so it may look ahead: an edge
    for i in np.flatnonzero(rng.random(T) < flip):
        last = (1.0 if ahead[i] > 0 else -1.0) if edge and rng.random() < 0.7 else -last
        sig[i] = last
    im = rng.choice([0.25, 0.5, 1.0], T)
    im[rng.random(T) < 0.1] = np.nan
    im[rng.random(T) < 0.03] = -0.5                    # out of range: the constant applies (W0916)
    mm = im * 0.5
    mm[rng.random(T) < 0.1] = np.nan
    mm[rng.random(T) < 0.02] = 1.5                     # above initial and above 1 (W0916)
    brw = rng.choice([3.0, 25.0, 120.0], T)
    brw[rng.random(T) < 0.12] = np.nan                 # not borrowable: a short entry is refused
    fund = np.where(np.arange(T) % 8 == 7, rng.integers(-40, 60, T) / 1024.0 * np.round(close) / 1024.0, 0.0)
    fund[rng.random(T) < 0.05] = np.nan
    return {"sig": sig, "moc": (rng.random(T) < 0.1).astype(float), "im": im, "mm": mm, "brw": brw, "fund": fund}


def frame() -> pd.DataFrame:
    rng = np.random.default_rng(2_216)
    o, h, lo, c = _prices(rng, ROWS, tick=0.25)
    nan = np.zeros(ROWS, bool)
    nan[[57, 58, 211, 333]] = True
    for x in (o, h, lo, c):
        x[nan] = np.nan
    df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c},
                      index=pd.date_range("2024-03-01", periods=ROWS, freq="1h"))
    return df.assign(**_series(rng, ROWS, np.nan_to_num(c, nan=100.0), FLIP))


def panel_frame() -> pd.DataFrame:
    rng = np.random.default_rng(2_221)
    times = pd.date_range("2024-03-01", periods=PANEL_ROWS, freq="1h")
    spans = [(0, PANEL_ROWS), (0, 150), (30, PANEL_ROWS), (60, 170), (0, 120)]
    parts = []
    for j, (a, b) in enumerate(spans):
        o, h, lo, c = _prices(rng, b - a)
        df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c}).assign(
            volume=rng.integers(50, 2_000, b - a).astype(float), **_series(rng, b - a, c, edge=False))
        keep = rng.random(b - a) >= 0.06
        keep[0] = keep[-1] = True
        df = df[keep]
        df.index = pd.MultiIndex.from_arrays([times[a:b][keep], [f"X{j}"] * int(keep.sum())], names=["t", "inst"])
        parts.append(df)
    return pd.concat(parts).sort_index(level=0, kind="stable")


def _inputs(s, df):
    """Each input's column, as the engine receives it: tick counts for a ticked price, µs for the clock."""
    from weir import ticks
    idx = df.index.get_level_values(0) if isinstance(df.index, pd.MultiIndex) else df.index
    us = idx.asi8 // 1000 if idx.asi8 is not None else None
    arrays = []
    for name, ty in s.inputs:
        if name == "_t":
            a = us.astype(float)
        elif name == s.DELIST_INPUT:
            a = None
        else:
            a = df[name].to_numpy(dtype=float)
            if ty.tick is not None:
                a = ticks.tick_counts(a, ty.tick, name)
        arrays.append((name, a))
    return arrays


def columns():
    s, df = strategy(), frame()
    return s, [a for _, a in _inputs(s, df)]


def panel_columns():
    s, df = panel_strategy(), panel_frame()
    g = _panel.grid(_panel.from_long(df, {}))
    flags = delist_flags(g)
    arrays = []
    for name, a in _inputs(s, df):
        if name == s.DELIST_INPUT:
            arrays.append(flags.astype(float))
            continue
        arrays.append(_panel.lay_out(g, a))
    return s, arrays, g.presence


def _hex(v) -> str:
    return f"{np.float64(v).view(np.uint64):016x}"


HEADER = "# Never regenerate it: a change to these bits is a change to what saved programs compute.\n"


def write(golden_dir):  # pragma: no cover - run once, by hand
    """Write the four files with the Python engine."""
    from weir import engine_py
    s, cols = columns()
    prog = engine_py.PyProgram(s.ir, s.program_text)
    path = os.path.join(golden_dir, "v16_margin")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0022's margin and financing broker (IR 16): stop-and-reverse at 300% of equity on a "
                "quarter grid, margin, borrow and funding series, constant funding, carry\n")
        f.write(s.saved_ir())
    out = np.asarray(prog.batch(cols))
    with open(path + ".golden", "w") as f:
        f.write("# Expected output of v16_margin.weir-ir, written once by Weir's Python reference engine "
                "(the Rust engine agreed).\n" + HEADER +
                "# One row per tick: each input's f64 bits, `->`, each output's f64 bits (16 hex digits). "
                "Any NaN matches any NaN.\n")
        for i in range(len(cols[0])):
            f.write(" ".join(_hex(c[i]) for c in cols) + " -> " + " ".join(_hex(v) for v in out[:, i]) + "\n")
    s, grids, presence = panel_columns()
    prog = engine_py.PyProgram(s.ir, s.program_text)
    T, N = presence.shape
    cube = prog.batch_panel(grids, presence)   # (outputs, T, N)
    path = os.path.join(golden_dir, "v16_margin_panel")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0022's margin broker (IR 16) with sleeves and capacity: five instruments, late "
                "listings, delistings, gaps, deficit=\"forgive\"\n")
        f.write(s.saved_ir())
    with open(path + ".panel-golden", "w") as f:
        f.write("# Expected output of v16_margin_panel.weir-ir on a panel, written once by Weir's Python "
                "reference engine (the Rust engine agreed).\n# Five instruments, one listing late, three delisting "
                "with positions open or not, gaps in each one's rows.\n" + HEADER +
                "# `lanes N rows T`, then one line per present cell, by row then lane:\n"
                "# `row lane: each input's f64 bits -> each output's f64 bits` (16 hex digits). Any NaN matches "
                "any NaN.\n")
        f.write(f"lanes {N} rows {T}\n")
        for r in range(T):
            for lane in range(N):
                if presence[r, lane]:
                    ins = " ".join(_hex(c[r, lane]) for c in grids)
                    f.write(f"{r} {lane}: {ins} -> " + " ".join(_hex(v) for v in cube[:, r, lane]) + "\n")


SPLIT = 230  # where the phase-1 snapshot was taken


def write_phase1_snapshot(snap_dir):  # pragma: no cover - run once, by hand, on main before LUC-110
    """The Python engine of design 0022's phase 1 (main at f21fb90, when only Python ran margin programs) runs
    ``frame()`` bar by bar through ``strategy().live()``, snapshots after ``SPLIT`` bars and records every later
    bar's outputs: phase 2 must restore that snapshot in both engines and continue with the same bits."""
    import weir
    s, df = strategy(), frame()
    live = s.live(engine="python")
    names = [n for n, _ in s.inputs]
    df = df.assign(_t=df.index)
    rows, state = [], None
    for i, row in enumerate(df[names].to_dict("records")):
        if i == SPLIT:
            state = live.state_bytes()
        step = live.update(**row)
        rows.append([step.values[c] for c in s.bar_columns])
    with open(os.path.join(snap_dir, "margin_phase1.weir-state"), "wb") as f:
        f.write(state)
    with open(os.path.join(snap_dir, "margin_phase1.bars"), "w") as f:
        f.write(f"# margin_golden_program.strategy() run bar by bar on `frame()` by the Python engine of design "
                f"0022's phase 1 ({weir.__version__}, main before LUC-110): margin_phase1.weir-state was taken "
                f"after its first {SPLIT} bars; these are the bars after it,\n# each bar's outputs "
                "(`bar_columns`), f64 bits.\n" + HEADER)
        for i in range(SPLIT, len(rows)):
            f.write(" ".join(_hex(v) for v in rows[i]) + "\n")


if __name__ == "__main__":  # pragma: no cover
    write(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "golden"))
