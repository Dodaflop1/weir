"""The programs and data of ``tests/golden/v15_capacity`` (design 0021, phase 2).
Imported by the tests (``tests/test_capacity_rust.py``, ``Goldens``), which
check that the golden files still describe them and that the data holds what
§6 asks of them; the files themselves were written once by the Python engine
(``write``) and are never regenerated.

- ``v15_capacity`` (``.golden``): one instrument on a cent grid, a
  stop-and-reverse strategy with a market-on-close argument, a 10% cap and
  ``k = 0.02``, one tick of slippage and a commission per order: capped
  entries, rests over three bars and more, partial reversals (the new entry
  cancelled), rests finished by a market-on-close, bars with volume 0, NaN,
  negative and ``+inf``, and bars without prices.
- ``v15_capacity_panel`` (``.panel-golden``): the same rules with sleeves on
  five instruments, the open reference a rolling mean of the volume: lanes
  listing late, delisting with a position open (forced closes over the cap,
  and one on a bar with volume 0), rests across gaps in a lane's rows.
"""

import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

from weir import Bool, Capacity, Costs, Orders, Price, Ratio, Volume, from_entry, lag, rolling_mean, units  # noqa: E402
from weir.orders import Strategy, delist_flags  # noqa: E402
from weir import panel as _panel  # noqa: E402

CENT = Price(tick=0.01)
ROWS = 400
LANES, PANEL_ROWS = 5, 160


def _rules(rolling_ref):
    def rules(open: CENT, high: CENT, low: CENT, close: CENT, volume: Volume, sig: Ratio, moc: Bool) -> Orders:
        kw = {"open_volume": rolling_mean(volume, 3)} if rolling_ref else {}
        return Orders(entry=sig, stop=from_entry(-0.012), target=from_entry(0.02), exit_on_close=lag(moc, 1),
                      when_in_position="reverse", **kw)
    return rules


def strategy() -> Strategy:
    return Strategy(_rules(False), "v15_capacity", size=units(600),
                    costs=Costs(commission_pct=0.02, commission_per_order=1.0, slippage_ticks=1),
                    capital=1_000_000.0, capacity=Capacity(0.1, impact=0.02))


def panel_strategy() -> Strategy:
    return Strategy(_rules(True), "v15_capacity_panel", size=units(600),
                    costs=Costs(commission_pct=0.02, commission_per_order=1.0, slippage_ticks=1),
                    capital=200_000.0 * LANES, sleeves=LANES, capacity=Capacity(0.1, impact=0.02))


def _lane(rng, T):
    close = np.round(np.maximum(20.0 + np.cumsum(rng.normal(0, 0.15, T)), 5.0), 2)
    open_ = np.round(np.r_[close[:1], close[:-1]] + np.where(rng.random(T) < 0.08, rng.normal(0, 0.3, T), 0.0), 2)
    open_ = np.maximum(open_, 1.0)
    high = np.round(np.maximum(open_, close) + rng.integers(0, 30, T) / 100.0, 2)
    low = np.round(np.minimum(open_, close) - rng.integers(0, 30, T) / 100.0, 2)
    volume = np.round(rng.lognormal(math.log(2_500.0), 0.9, T))
    u = rng.random(T)
    volume[u < 0.04] = 0.0
    volume[(u >= 0.04) & (u < 0.06)] = np.nan
    volume[(u >= 0.06) & (u < 0.07)] = -5.0
    volume[(u >= 0.07) & (u < 0.08)] = np.inf
    sig = np.zeros(T)
    flips = np.flatnonzero(rng.random(T) < 0.18)
    sig[flips] = rng.choice([-1.0, 1.0], len(flips))
    moc = (rng.random(T) < 0.12).astype(float)
    return {"open": open_, "high": high, "low": low, "close": close, "volume": volume, "sig": sig, "moc": moc}


def frame() -> pd.DataFrame:
    rng = np.random.default_rng(1521)
    df = pd.DataFrame(_lane(rng, ROWS), index=pd.date_range("2024-03-01", periods=ROWS, freq="1min", tz="UTC"))
    df.loc[rng.random(ROWS) < 0.02, ["open", "high", "low", "close"]] = np.nan
    return df


def panel_frame() -> pd.DataFrame:
    """A long panel: five lanes, two listing late, three delisting before the end, gaps in each lane's rows."""
    rng = np.random.default_rng(2121)
    times = pd.date_range("2024-03-01", periods=PANEL_ROWS, freq="5min", tz="UTC")
    spans = [(0, PANEL_ROWS), (0, 110), (25, PANEL_ROWS), (40, 130), (0, 90)]
    parts = []
    for j, (a, b) in enumerate(spans):
        cols = _lane(rng, b - a)
        keep = rng.random(b - a) >= 0.12
        keep[0] = keep[-1] = True
        part = pd.DataFrame(cols, index=pd.MultiIndex.from_arrays([times[a:b], [f"L{j}"] * (b - a)],
                                                                    names=["time", "inst"]))[keep]
        parts.append(part)
    df = pd.concat(parts).sort_index()
    # a delisting on a bar with volume 0 (L4's last), and one with a tiny volume (L1's last): forced over the cap
    df.loc[(df.index.get_level_values(1) == "L4") & (df.index.get_level_values(0) == df.xs("L4", level=1).index[-1]),
           "volume"] = 0.0
    df.loc[(df.index.get_level_values(1) == "L1") & (df.index.get_level_values(0) == df.xs("L1", level=1).index[-1]),
           "volume"] = 7.0
    return df


def columns():
    """The single golden's engine inputs (prices as cent counts), one array per input."""
    s = strategy()
    arrays, _ = s._columns(frame(), {})
    return s, arrays


def panel_columns():
    """The panel golden's engine inputs: (strategy, (T, N) grids per input, presence (T, N))."""
    s = panel_strategy()
    df = panel_frame()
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


def _hex(v) -> str:
    return f"{np.float64(v).view(np.uint64):016x}"


HEADER = "# Never regenerate it: a change to these bits is a change to what saved programs compute.\n"


def write(golden_dir):  # pragma: no cover - run once, by hand
    """Write the four files with the Python engine."""
    from weir import engine_py
    s, cols = columns()
    prog = engine_py.PyProgram(s.ir, s.program_text)
    path = os.path.join(golden_dir, "v15_capacity")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0021's capacity broker (IR 15): a 10% cap, k = 0.02, on a cent grid, stop-and-reverse "
                "with a market-on-close argument\n")
        f.write(s.saved_ir())
    out = np.asarray(prog.batch(cols))
    with open(path + ".golden", "w") as f:
        f.write("# Expected output of v15_capacity.weir-ir, written once by Weir's Python reference engine "
                "(the Rust engine agreed).\n" + HEADER +
                "# One row per tick: each input's f64 bits, `->`, each output's f64 bits (16 hex digits). "
                "Outputs match bit for bit, NaNs included.\n")
        for i in range(len(cols[0])):
            f.write(" ".join(_hex(c[i]) for c in cols) + " -> " + " ".join(_hex(v) for v in out[:, i]) + "\n")
    s, grids, presence = panel_columns()
    prog = engine_py.PyProgram(s.ir, s.program_text)
    T, N = presence.shape
    cube = prog.batch_panel(grids, presence)   # (outputs, T, N)
    path = os.path.join(golden_dir, "v15_capacity_panel")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0021's capacity broker (IR 15) with sleeves: five instruments, late listings, "
                "delistings forced over the cap, rests across gaps\n")
        f.write(s.saved_ir())
    with open(path + ".panel-golden", "w") as f:
        f.write("# Expected output of v15_capacity_panel.weir-ir on a panel, written once by Weir's Python "
                "reference engine (the Rust engine agreed).\n# Five instruments, two listing late, three delisting "
                "with positions open, gaps in each one's rows.\n" + HEADER +
                "# `lanes N rows T`, then one line per present cell, by row then lane:\n"
                "# `row lane: each input's f64 bits -> each output's f64 bits` (16 hex digits). Outputs match bit for bit, "
                "NaNs included.\n")
        f.write(f"lanes {N} rows {T}\n")
        for r in range(T):
            for lane in range(N):
                if presence[r, lane]:
                    ins = " ".join(_hex(c[r, lane]) for c in grids)
                    f.write(f"{r} {lane}: {ins} -> " + " ".join(_hex(v) for v in cube[:, r, lane]) + "\n")


SPLIT = 230  # where the phase-1 snapshot was taken


def write_phase1_snapshot(snap_dir):  # pragma: no cover - run once, by hand, on main before LUC-108
    """The Python engine of design 0021's phase 1 (main at e413b7d, when only Python ran capacity programs) runs
    ``frame()`` bar by bar through ``strategy().live()``, snapshots after ``SPLIT`` bars and records every later
    bar's outputs: phase 2 must restore that snapshot in both engines and continue with the same bits."""
    import weir
    s, df = strategy(), frame()
    live = s.live(engine="python")
    names = [n for n, _ in s.inputs]
    rows, state = [], None
    for i, row in enumerate(df[names].to_dict("records")):
        if i == SPLIT:
            state = live.state_bytes()
        step = live.update(**row)
        rows.append([step.values[c] for c in s.bar_columns])
    with open(os.path.join(snap_dir, "capacity_phase1.weir-state"), "wb") as f:
        f.write(state)
    with open(os.path.join(snap_dir, "capacity_phase1.bars"), "w") as f:
        f.write(f"# capacity_golden_program.strategy() run bar by bar on `frame()` by the Python engine of design "
                f"0021's phase 1 ({weir.__version__}, main before LUC-108): capacity_phase1.weir-state was taken "
                f"after its first {SPLIT} bars; these are the bars after it,\n# each bar's outputs "
                "(`bar_columns`), f64 bits.\n" + HEADER)
        for i in range(SPLIT, len(rows)):
            f.write(" ".join(_hex(v) for v in rows[i]) + "\n")


if __name__ == "__main__":  # pragma: no cover
    write(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "golden"))
