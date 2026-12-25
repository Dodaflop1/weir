"""The program and data of ``tests/golden/v33_back_adjusted*`` (design 0020, phase 5). Imported by the tests
(``tests/test_back_adjusted.py``, ``Goldens``), which check that the golden files still describe them; the files
were written once by the Python engine (``write``) and are never regenerated.

``v33_back_adjusted`` (one contract chain spliced by hand, ``.golden``): daily rows with gaps; the kernel's offset
itself, differences, averages, a volume-weighted average, comparisons and spreads of back-adjusted closes, and levels
put back in the traded contract's prices. The actions table has difference rolls with positive and negative gaps:
two on one row, effective on a row's start, between rows and in a gap, one before the first row and announced after it
(absorbed), one after the last row, and announcements before, at and after the effective time.

``v33_back_adjusted_panel`` (``.panel-golden``): the same program on four instruments (``adjusted_golden_program``'s
panel: a late listing, an early delisting, gaps), each with its own rolls.

The ``.events`` files hold the actions in the event form, one line per action in the table's order: ``0 lane:
known_at effective split cash roll gap``, as f64 bits.
"""

import os
import warnings

import numpy as np
import pandas as pd

import adjusted_golden_program as ag
from adjusted_golden_program import D, H, HEADER, NAMES, T0, _bars, _hex

from weir import (Price, Time, Volume, WeirWarning, adjusted, as_traded, ema, lag, rolling_max, rolling_mean,
                  rolling_min, rolling_std, rolling_vwap, signal, zscore)
from weir import actions as wa

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ["effective", "split", "cash", "roll", "gap"]


@signal
def v33_back_adjusted(t: Time, close: Price, high: Price, low: Price, volume: Volume):
    p = adjusted(close, method="difference")
    top, bottom = adjusted(high, method="difference"), adjusted(low, method="difference")
    return {
        "move": p - lag(p, 1),
        "trend": ema(p, 5) - rolling_mean(p, 8),
        "above": p > rolling_mean(p, 4),
        "range": rolling_max(top, 4) - rolling_min(bottom, 4),
        "spread": rolling_std(p, 4),
        "z": zscore(p, 6),
        "vwap": as_traded(rolling_vwap(p, volume, 5)),
        "lvl": as_traded(rolling_min(bottom, 5)),
        "mid": as_traded(bottom + (top - bottom) / 2) - close,
    }


def _stamp(us):
    return pd.Timestamp(int(us), unit="us", tz="UTC")


def _events(rows, columns):
    acts = pd.DataFrame(rows, columns=columns).assign(kind="roll", method="difference")
    for c in ("effective", "announced"):
        acts[c] = [_stamp(u) for u in acts[c]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        ev = wa.events(acts)
    return ev.sort_values("known_at", kind="stable").reset_index(drop=True)


def single():
    """``(t, close, high, low, volume, actions)``: the rows and the actions table (event form)."""
    rng = np.random.default_rng(3320)
    t = T0 + np.flatnonzero(rng.random(160) > 0.15)[:120] * D
    close, high, low, volume = _bars(rng, t)
    ev = _events([  # (effective, gap, announced)
        (t[0] - 3 * D, 1.5, t[4]),             # before the data, announced after the first row: absorbed
        (t[5], 0.75, t[2]),                    # on a row's start
        (t[12] + 6 * H, -1.25, t[10]),         # between rows
        (t[20], 2.0, t[20]),                   # announced at its effective time
        (t[31] - D / 2, 0.328125, t[25]),      # in a gap or before a row
        (t[40], -0.5, t[40] + 2 * H),          # announced after its effective time (W0911): a row later
        (t[55], 3.25, t[50]),                  # two on one row
        (t[55] - D / 3, -7.0, t[50]),
        (t[90], 40.0, t[89]),                  # an offset above the price: the adjusted series is negative
        (t[-1] + 2 * D, 5.0, t[-2]),           # after the last row
    ], ["effective", "value", "announced"])
    return t, close, high, low, volume, ev


def panel():
    """``(df, actions)``: ``adjusted_golden_program``'s panel with each instrument's own difference rolls."""
    df, _ = ag.panel()
    rng = np.random.default_rng(3321)
    rows = []
    for _ in range(26):
        eff = T0 + float(rng.integers(-3, 73)) * D + [0.0, 6 * H, -D / 2][int(rng.integers(0, 3))]
        ann = eff - float(rng.integers(0, 6)) * D if rng.random() < 0.8 else eff + 5 * H
        rows.append((NAMES[int(rng.integers(0, 4))], eff, float(rng.integers(-320, 321)) / 64 or 0.5, ann))
    rows.append(("L3", T0 + 27 * D, 2.0, T0 + 3 * D))  # announced before L3's first row
    return df, _events(rows, ["instrument", "effective", "value", "announced"])


def event_lines(ev, lanes=None) -> list:
    """The `.events` lines: the actions table in its own order (``lanes`` maps an instrument to its lane)."""
    out = []
    for _, r in ev.iterrows():
        lane = "-" if lanes is None else str(lanes[r["instrument"]])
        out.append(f"0 {lane}: " + " ".join(_hex(float(r[f])) for f in ["known_at", *FIELDS]) + "\n")
    return out


def write(golden_dir):  # pragma: no cover - run once, by hand
    """Write the files with the Python engine."""
    warnings.simplefilter("ignore", WeirWarning)
    t, close, high, low, volume, ev = single()
    path = os.path.join(golden_dir, "v33_back_adjusted")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0020's back-adjusted prices (IR 33): the adjust kernel's fifth channel, the sum of the "
                "difference rolls' gaps\n")
        f.write(v33_back_adjusted.saved_ir())
    out = v33_back_adjusted.backtest(t=t, close=close, high=high, low=low, volume=volume, actions=ev,
                                     engine="python").to_numpy(dtype=np.float64).T
    with open(path + ".golden", "w") as f:
        f.write("# Expected output of v33_back_adjusted.weir-ir, written once by Weir's Python reference engine "
                "(the Rust engine agreed), with the actions in v33_back_adjusted.events.\n" + HEADER +
                "# One row per tick: each input's f64 bits, `->`, each output's f64 bits (16 hex digits). "
                "Outputs match bit for bit, NaNs included.\n")
        for i in range(len(t)):
            ins = [t[i], close[i], high[i], low[i], volume[i]]
            f.write(" ".join(_hex(v) for v in ins) + " -> " + " ".join(_hex(v) for v in out[:, i]) + "\n")
    with open(path + ".events", "w") as f:
        f.write("# The actions of v33_back_adjusted.golden, one line per action in the table's order: `0 -:`, then "
                "known_at, effective, split, cash, roll and gap, as f64 bits.\n" + HEADER)
        f.writelines(event_lines(ev))
    df, pev = panel()
    path = os.path.join(golden_dir, "v33_back_adjusted_panel")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0020's back-adjusted prices (IR 33) on a panel: each instrument's own rolls\n")
        f.write(v33_back_adjusted.saved_ir())
    res = v33_back_adjusted.backtest(df, actions=pev, engine="python")
    grid = sorted({int(ts.value // 1000) for ts in df.index.get_level_values(0)})
    row_of = {g: r for r, g in enumerate(grid)}
    lanes = {name: j for j, name in enumerate(NAMES)}
    with open(path + ".panel-golden", "w") as f:
        f.write("# Expected output of v33_back_adjusted_panel.weir-ir on a panel, written once by Weir's Python "
                "reference engine (the Rust engine agreed), with the actions in v33_back_adjusted_panel.events.\n"
                + HEADER +
                "# `lanes N rows T`, then one line per present cell, by row then lane:\n"
                "# `row lane: each input's f64 bits -> each output's f64 bits` (16 hex digits). Outputs match bit "
                "for bit, NaNs included.\n")
        f.write(f"lanes {len(NAMES)} rows {len(grid)}\n")
        cells = []
        for (ts, name), vals, outs in zip(df.index, df[["close", "high", "low", "volume"]].to_numpy(),
                                          res.to_numpy(dtype=np.float64)):
            us = int(ts.value // 1000)
            cells.append((row_of[us], lanes[name], [float(us), *vals], outs))
        for r, lane, ins, outs in sorted(cells, key=lambda c: (c[0], c[1])):
            f.write(f"{r} {lane}: " + " ".join(_hex(v) for v in ins) + " -> " + " ".join(_hex(v) for v in outs) + "\n")
    with open(path + ".events", "w") as f:
        f.write("# The actions of v33_back_adjusted_panel.panel-golden, one line per action in the table's order: "
                "`0 lane:`, then known_at, effective, split, cash, roll and gap, as f64 bits.\n" + HEADER)
        f.writelines(event_lines(pev, lanes))


if __name__ == "__main__":  # pragma: no cover
    write(os.path.join(HERE, "golden"))
