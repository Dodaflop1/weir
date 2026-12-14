"""The programs and data of ``tests/golden/v18_adjusted*`` (design 0020, phase 2).
Imported by the tests (``tests/test_adjusted_rust.py``, ``Goldens``), which check
that the golden files still describe them; the files themselves were written
once by the Python engine (``write``) and are never regenerated.

``v18_adjusted`` (one instrument, ``.golden``): daily rows with gaps; returns
on adjusted closes, an adjusted volume ratio, an adjusted range, and levels
put back in traded prices with ``as_traded`` (a rolling low, and a variance,
whose square is two multiplications). The actions table has splits from
1-for-200 to 10-for-1, rolls, dividends (in the cash channel; the program
reads every channel), two actions on one row, a split and a dividend on one
row, actions effective on a row's start, between rows and in a gap, one
effective before the first row and announced after it (absorbed), one after
the last row, and announcements before, at and after the effective time.

``v18_adjusted_panel`` (``.panel-golden``): the same program on four
instruments, one listing late with two actions announced before its first row
(pushed to a listing until its lane appears), one delisting early, gaps, and
each instrument's own actions, some due on rows where it is absent.

Each golden has a ``.events`` file with the actions table in the event form,
one line per action in the table's order: ``0 lane: known_at effective split
cash roll`` (``-`` for no lane), as f64 bits.
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

from weir import Price, Time, Volume, adjusted, as_traded, lag, rolling_max, rolling_min, rolling_var, signal  # noqa: E402
from weir import actions as wa  # noqa: E402


def uniform(rng, lo, hi) -> float:
    """``rng.uniform(lo, hi)``, bit for bit as numpy gives it on x86-64 (``lo + (hi - lo) * u``, two roundings), on
    every platform: numpy's arm64 build may fuse the multiply and add (one rounding), which changed the last bit of
    some actions on macOS and so the outputs the cross-platform fixtures record. Draws one double, as ``uniform``
    does."""
    return float(lo) + (float(hi) - float(lo)) * float(rng.random())


D = 86_400_000_000.0
H = 3_600_000_000.0
T0 = 1_704_067_200_000_000.0 + 14.5 * H  # 2024-01-01 14:30 UTC


@signal
def v18_adjusted(t: Time, close: Price, high: Price, low: Price, volume: Volume):
    a = adjusted(close)
    v = adjusted(volume)
    return {
        "ret": a / lag(a, 1) - 1.0,
        "ret3": a / lag(a, 3),
        "vol": v / lag(v, 2),
        "range": (rolling_max(adjusted(high), 4) - rolling_min(adjusted(low), 4)) / a,
        "floor": as_traded(rolling_min(adjusted(low), 5)) / close,
        "var": as_traded(rolling_var(a, 4)) / (close * close),
        "lvl": as_traded(lag(a, 2)),
        "high3": as_traded(rolling_max(adjusted(high), 3)) - close,
    }


def _bars(rng, t):
    n = len(t)
    close = 20.0 * np.exp(np.cumsum(rng.normal(0, 0.03, n)))
    close = np.round(close * 64) / 64
    high = np.round(close * (1 + rng.random(n) * 0.02) * 64) / 64
    low = np.round(close * (1 - rng.random(n) * 0.02) * 64) / 64
    volume = rng.integers(1_000, 100_000, n).astype(np.float64)
    return close, high, low, volume


def single():
    """``(t, close, high, low, volume, actions)``: the rows and the actions table (event form)."""
    rng = np.random.default_rng(1820)
    days = np.flatnonzero(rng.random(160) > 0.15)[:120]
    t = T0 + days * D
    close, high, low, volume = _bars(rng, t)
    rows = [  # (effective, kind, value, announced)
        (t[0] - 3 * D, "split", 2.0, t[4]),            # before the data, announced after the first row: absorbed
        (t[5], "split", 0.005, t[2]),                  # 1-for-200 on a row's start
        (t[12] + 6 * H, "dividend", 0.05, t[10]),      # between rows
        (t[20], "split", 10.0, t[20]),                 # announced at its effective time
        (t[20], "dividend", 0.02, t[19]),              # a split and a dividend on one row
        (t[31] - D / 2, "roll", 1.02, t[25]),          # in a gap or before a row
        (t[40], "split", 3.0, t[40] + 2 * H),          # announced after its effective time (W0911): a row later
        (t[40], "roll", 0.97, t[39]),                  # two actions on one row
        (t[55], "split", 0.1, t[50]),
        (t[55] + D / 3, "dividend", 0.1, t[50]),
        (t[70], "split", 0.5, t[60]),
        (t[90], "roll", 1.01, t[89]),
        (t[105], "split", 4.0, t[100]),
        (t[-1] + 2 * D, "split", 2.0, t[-2]),          # after the last row
    ]
    acts = pd.DataFrame([(pd.Timestamp(int(e), unit="us", tz="UTC"), k, v, pd.Timestamp(int(a), unit="us", tz="UTC"))
                         for e, k, v, a in rows], columns=["effective", "kind", "value", "announced"])
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ev = wa.events(acts)
    # in order of known_at (stable): the order a live process pushes them, which the stream's sequence follows
    ev = ev.sort_values("known_at", kind="stable").reset_index(drop=True)
    return t, close, high, low, volume, ev


NAMES = ["L0", "L1", "L2", "L3"]


def panel():
    """``(df, actions)``: a long panel of four instruments (L2 delists early, L3 lists late) and its actions."""
    rng = np.random.default_rng(1821)
    T = 70
    frames = []
    for j, name in enumerate(NAMES):
        a, b = {0: (0, T), 1: (0, T), 2: (0, T // 2), 3: (T // 3, T)}[j]
        idx = [i for i in range(a, b) if i == a or rng.random() >= 0.2]
        t = T0 + np.array(idx, dtype=np.float64) * D
        close, high, low, volume = _bars(rng, t)
        frames.append(pd.DataFrame({"close": close, "high": high, "low": low, "volume": volume},
                                   index=pd.MultiIndex.from_arrays(
                                       [pd.DatetimeIndex([pd.Timestamp(int(u), unit="us", tz="UTC") for u in t]),
                                        [name] * len(t)], names=["t", "instrument"])))
    df = pd.concat(frames).sort_index()
    kinds = ["split", "split", "dividend", "roll"]
    splits = [0.005, 0.1, 0.5, 2.0, 3.0, 10.0]
    rows = []
    for _ in range(26):
        name = str(rng.choice(NAMES))
        eff = T0 + float(np.floor(uniform(rng, -3, T + 3))) * D + float(rng.choice([0.0, 6 * H, -D / 2]))
        kind = str(rng.choice(kinds))
        value = (float(rng.choice(splits)) if kind == "split" else uniform(rng, 0.01, 0.3) if kind == "dividend"
                 else uniform(rng, 0.95, 1.05))
        ann = eff - float(np.floor(uniform(rng, 0, 6))) * D if rng.random() < 0.8 else eff + 5 * H
        rows.append((name, eff, kind, value, ann))
    # L3 lists at row T // 3 with two actions announced before its first row
    rows.append(("L3", T0 + (T // 3 + 4) * D, "split", 2.0, T0 + 3 * D))
    rows.append(("L3", T0 + (T // 3 + 9) * D, "dividend", 0.1, T0 + 5 * D))
    acts = pd.DataFrame([(n, pd.Timestamp(int(e), unit="us", tz="UTC"), k, v, pd.Timestamp(int(a), unit="us", tz="UTC"))
                         for n, e, k, v, a in rows], columns=["instrument", "effective", "kind", "value", "announced"])
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ev = wa.events(acts)
    ev = ev.sort_values("known_at", kind="stable").reset_index(drop=True)
    return df, ev


def _hex(v) -> str:
    return f"{np.float64(v).view(np.uint64):016x}"


HEADER = "# Never regenerate it: a change to these bits is a change to what saved programs compute.\n"
FIELDS = ["effective", "split", "cash", "roll"]


def event_lines(ev, lanes=None) -> list:
    """The `.events` lines: the actions table in its own order (``lanes`` maps an instrument to its lane)."""
    out = []
    for _, r in ev.iterrows():
        lane = "-" if lanes is None else str(lanes[r["instrument"]])
        vals = [r["known_at"]] + [r[f] for f in FIELDS]
        out.append(f"0 {lane}: " + " ".join(_hex(float(v)) for v in vals) + "\n")
    return out


def write(golden_dir):  # pragma: no cover - run once, by hand
    """Write the files with the Python engine."""
    import warnings
    from weir import WeirWarning
    warnings.simplefilter("ignore", WeirWarning)
    t, close, high, low, volume, ev = single()
    path = os.path.join(golden_dir, "v18_adjusted")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0020's adjusted prices (IR 18): the adjust kernel's channels through `adjust`, with "
                "splits, rolls and dividends\n")
        f.write(v18_adjusted.saved_ir())
    res = v18_adjusted.backtest(t=t, close=close, high=high, low=low, volume=volume, actions=ev, engine="python")
    out = res.to_numpy(dtype=np.float64).T
    with open(path + ".golden", "w") as f:
        f.write("# Expected output of v18_adjusted.weir-ir, written once by Weir's Python reference engine "
                "(the Rust engine agreed), with the actions in v18_adjusted.events.\n" + HEADER +
                "# One row per tick: each input's f64 bits, `->`, each output's f64 bits (16 hex digits). "
                "Outputs match bit for bit, NaNs included.\n")
        for i in range(len(t)):
            ins = [t[i], close[i], high[i], low[i], volume[i]]
            f.write(" ".join(_hex(v) for v in ins) + " -> " + " ".join(_hex(v) for v in out[:, i]) + "\n")
    with open(path + ".events", "w") as f:
        f.write("# The actions of v18_adjusted.golden, one line per action in the table's order: `0 -:`, then "
                "known_at, effective, split, cash and roll, as f64 bits.\n" + HEADER)
        f.writelines(event_lines(ev))
    df, pev = panel()
    path = os.path.join(golden_dir, "v18_adjusted_panel")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0020's adjusted prices (IR 18) on a panel: each instrument's own actions, a late "
                "listing and an early delisting\n")
        f.write(v18_adjusted.saved_ir())
    res = v18_adjusted.backtest(df, actions=pev, engine="python")
    grid = sorted({int(ts.value // 1000) for ts in df.index.get_level_values(0)})
    row_of = {g: r for r, g in enumerate(grid)}
    lanes = {name: j for j, name in enumerate(NAMES)}
    with open(path + ".panel-golden", "w") as f:
        f.write("# Expected output of v18_adjusted_panel.weir-ir on a panel, written once by Weir's Python reference "
                "engine (the Rust engine agreed), with the actions in v18_adjusted_panel.events.\n# Four "
                "instruments with gaps, the third delisting early, the fourth listing late with two actions "
                "announced before its first row.\n" + HEADER +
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
        f.write("# The actions of v18_adjusted_panel.panel-golden, one line per action in the table's order: "
                "`0 lane:`, then known_at, effective, split, cash and roll, as f64 bits.\n" + HEADER)
        f.writelines(event_lines(pev, lanes))


if __name__ == "__main__":  # pragma: no cover
    write(os.path.join(HERE, "golden"))
