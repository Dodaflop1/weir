"""The programs and data of ``tests/golden/v19_entry_orders*`` (design 0036,
phase 1). Imported by the tests (``tests/test_entry_orders.py``, ``Goldens``),
which check that the golden files still describe them and that the data holds
what §8 asks of them; the files themselves were written once by the Python
engine (``write``) and are never regenerated.

- ``v19_entry_orders`` (``.golden``): one instrument on a quarter grid, a
  stop-limit entry of either side with off-grid levels (so they round, and
  some limits only cross their stop by rounding), limits on the wrong side
  (W0955), caps far away (a plain stop's fills), ``expire=3``, a ``cancel``
  series, brackets close to the fill, spiky bars with gaps through both levels,
  and bars without prices while an entry rests.
- ``v19_entry_orders_panel`` (``.panel-golden``): sleeves on five instruments,
  a plain ``stop()`` entry good for the next bar only (``expire=1``), sized by
  risk to the flag's low, lanes listing late, delisting with a position open,
  and gaps in a lane's rows.
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

from weir import Bool, Costs, Orders, Price, Ratio, from_entry, lag, percent_of_equity, risk, stop, stop_limit  # noqa: E402
from weir.orders import Strategy, delist_flags  # noqa: E402
from weir import panel as _panel  # noqa: E402

from margin_golden_program import HEADER, _hex, _inputs  # noqa: E402

QUARTER = Price(tick=0.25)
ROWS = 400
LANES, PANEL_ROWS = 5, 200
EXPIRE = 3


def strategy() -> Strategy:
    def rules(open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER, sig: Ratio, stp: Price, cap: Price,
              cxl: Bool) -> Orders:
        return Orders(entry=sig, entry_type=stop_limit(stp, cap), expire=EXPIRE, cancel=cxl,
                      stop=from_entry(-0.02), target=from_entry(0.03), exit_on_close=lag(cxl, 3))
    return Strategy(rules, "v19_entry_orders", size=percent_of_equity(50),
                    costs=Costs(commission_pct=0.04, commission_per_order=0.5, slippage_ticks=1), capital=10_000.0)


def panel_strategy() -> Strategy:
    def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio, stp: Price, cap: Price,
              cxl: Bool) -> Orders:
        return Orders(entry=sig, entry_type=stop(stp), expire=1, cancel=cxl, stop=lag(low, 1) * 0.995,
                      target=from_entry(0.06), frozen=True)
    return Strategy(rules, "v19_entry_orders_panel", size=risk(200.0), costs=Costs(commission_per_unit=0.01),
                    capital=10_000.0 * LANES, sleeves=LANES)


def _prices(rng, T, tick=None):
    """OHLC with frequent gaps that persist (a quarter of the opens, up to 5%, so orders gap through their levels
    and stop-limits past their caps, and sometimes stay there) and intrabar spikes of up to 4%: integer walks over
    1024."""
    gap = np.where(rng.random(T) < 0.25, rng.integers(-5_000, 5_001, T), 0)
    step = rng.integers(-1500, 1501, T)
    close = np.maximum(np.cumsum(gap + step) + 102_400, 30_000).astype(float)  # a gap persists past its bar
    open_ = np.maximum(close - step, 10_000)
    spike = np.where(rng.random(T) < 0.1, rng.integers(0, 4_000, T), 0)
    side = rng.random(T) < 0.5
    high = np.maximum(open_, close) + rng.integers(0, 1200, T) + np.where(side, spike, 0)
    low = np.maximum(np.minimum(open_, close) - rng.integers(0, 1200, T) - np.where(side, 0, spike), 2_000)
    o, h, lo, c = (x / 1024.0 for x in (open_, high, low, close))
    if tick:
        o, h, lo, c = (np.round(x / tick) * tick for x in (o, h, lo, c))
        h, lo = np.maximum.reduce([h, o, c]), np.minimum.reduce([lo, o, c])
    return o, h, lo, c


def _levels(rng, T, sig, high, low):
    """A stop beyond this bar's extreme on the entry's side (off the grid), and a limit beyond the stop by a
    random distance: on the wrong side (W0955), equal before rounding, near, or far (a plain stop)."""
    buy = sig >= 0.0
    u = rng.choice([0.0, 0.001, 0.004, 0.012], T) + rng.integers(0, 97, T) / 100_000.0
    stp = np.where(buy, high * (1.0 + u), low * (1.0 - u))
    v = rng.choice([-0.003, 0.0, 0.002, 0.01, 1.0], T, p=[0.08, 0.12, 0.35, 0.3, 0.15])
    cap = np.where(buy, stp * (1.0 + v), stp * (1.0 - np.minimum(v, 0.9)))
    stp[rng.random(T) < 0.03] = np.nan  # a NaN level places nothing (the resting entry stays)
    return stp, cap


def _signals(rng, T, flip=0.3):
    sig = np.where(rng.random(T) < flip, rng.choice([1.0, -1.0], T), 0.0)
    cxl = (rng.random(T) < 0.08).astype(float)
    return sig, cxl


def frame() -> pd.DataFrame:
    rng = np.random.default_rng(3_673)
    o, h, lo, c = _prices(rng, ROWS, tick=0.25)
    sig, cxl = _signals(rng, ROWS)
    stp, cap = _levels(rng, ROWS, sig, h, lo)
    nan = np.zeros(ROWS, bool)
    nan[[44, 45, 46, 180, 181, 290]] = True
    for x in (o, h, lo, c):
        x[nan] = np.nan
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "sig": sig, "stp": stp, "cap": cap,
                         "cxl": cxl}, index=pd.date_range("2024-03-01", periods=ROWS, freq="1h"))


def panel_frame() -> pd.DataFrame:
    rng = np.random.default_rng(3_620)
    times = pd.date_range("2024-03-01", periods=PANEL_ROWS, freq="1h")
    spans = [(0, PANEL_ROWS), (0, 150), (30, PANEL_ROWS), (60, 170), (0, 120)]
    parts = []
    for j, (a, b) in enumerate(spans):
        o, h, lo, c = _prices(rng, b - a)
        sig, cxl = _signals(rng, b - a, flip=0.35)
        sig = np.abs(sig)  # long only: a buy stop at the bar's high, the flag study's order
        stp, cap = _levels(rng, b - a, sig, h, lo)
        df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "sig": sig, "stp": stp, "cap": cap,
                           "cxl": cxl})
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
    path = os.path.join(golden_dir, "v19_entry_orders")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0036's entry orders (IR 19): a stop-limit entry of either side on a quarter grid, "
                "expire=3, a cancel series, brackets from the fill\n")
        f.write(s.saved_ir())
    out = np.asarray(prog.batch(cols))
    with open(path + ".golden", "w") as f:
        f.write("# Expected output of v19_entry_orders.weir-ir, written once by Weir's Python reference engine "
                "(the Rust engine agreed).\n" + HEADER +
                "# One row per tick: each input's f64 bits, `->`, each output's f64 bits (16 hex digits). "
                "Outputs match bit for bit, NaNs included.\n")
        for i in range(len(cols[0])):
            f.write(" ".join(_hex(c[i]) for c in cols) + " -> " + " ".join(_hex(v) for v in out[:, i]) + "\n")
    s, grids, presence = panel_columns()
    prog = engine_py.PyProgram(s.ir, s.program_text)
    T, N = presence.shape
    cube = prog.batch_panel(grids, presence)   # (outputs, T, N)
    path = os.path.join(golden_dir, "v19_entry_orders_panel")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0036's entry orders (IR 19) with sleeves: a buy stop good for the next bar, sized by risk, "
                "on five instruments with late listings, delistings and gaps\n")
        f.write(s.saved_ir())
    with open(path + ".panel-golden", "w") as f:
        f.write("# Expected output of v19_entry_orders_panel.weir-ir on a panel, written once by Weir's Python "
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
