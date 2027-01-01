"""Digests of strategies without a ``Trade`` parameter, for design 0036 phase
4's compatibility check (tests/test_trade_state.py, ``Compatibility``).

Phase 4 splits the broker's step in two (the fills, then the orders) and gives
programs with a ``trade`` node their own schedule. A strategy that doesn't
declare a ``Trade`` must keep its exact IR version, text, fingerprint,
outputs, trades and snapshots (0036 §7, 0022 D14).
``tests/fixtures/trade_state_compat.json`` holds the result on phase 3's
commit (``37ac06b``), generated once, never regenerated:

    git worktree add /tmp/before 37ac06b
    cp tests/trade_state_compat.py /tmp/before/tests/
    cd /tmp/before && python scripts/build_engine.py && python tests/trade_state_compat.py > trade_state_compat.json

The older fixtures (``sizing_compat.json``, ``trade_management_compat.json``,
...) still check the programs they hold, which have no sizing block. The cases
here have one, beside every other block (``test_sizing.wide``): capacity,
margin, financing, percent costs, cost series, fill-bar brackets, trails,
account rules and splits, on one instrument and on panels with sleeves.

Data are integer random walks over 1024 (``two_exits_compat.bars``), so the
digests are the same bits on every machine.

**Recorded again when main (``75d596f``) was merged,** before this phase's release: main's fixes change the snapshots of
strategies that apply splits, and `rule_level` on a trading day's last bar with a position held (design 0042, "the
account stop after a day's last bar"). No other column of any bar changed, and no other digest.

**And for §18's whole lots after a cut:** `wide3`, `wide13`, `wide21`, `wide22`, `wide30` and `wide_panel4`, which have a
lot and margin or a volume cap. No other program changed.
"""

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import WeirWarning  # noqa: E402

from sizing_compat import _digest  # noqa: E402
from test_sizing import wide  # noqa: E402
from two_exits_compat import bars, panel_bars  # noqa: E402


def _columns(df, seed, s):
    """The inputs of ``test_sizing.wide``'s strategies, from whole numbers over powers of two."""
    rng = np.random.default_rng(seed)
    n = len(df)
    sig = np.where(rng.random(n) < 0.35, rng.choice([1.0, -1.0], n), 0.0)
    step = rng.integers(0, 9, n) * 0.25
    df = df.assign(sig=sig, lvl=np.where(sig >= 0.0, df["high"] + step, df["low"] - step),
                   dist=(df["high"] - df["low"]) * rng.choice([0.5, 1.5], n),
                   x=np.where(rng.random(n) < 0.05, np.nan, rng.choice([0.0, 0.625, 1.0, 1.375], n)),
                   spread=rng.integers(1, 40, n) / 1024.0, lots=1.0)
    if s.capacity is not None:
        df["volume"] = rng.integers(20, 3_000, n) * 1.0
    if s.splits:
        df["_split"] = np.where(rng.random(n) < 0.03, rng.choice([2.0, 0.5, 4.0], n), 1.0)
    return df


def cases():
    out = []
    for seed in range(36):
        s, tick = wide(61_000 + seed)
        df = bars(250, 61_100 + seed, nan_rate=0.01 * (seed % 3 == 0), tick=tick)
        df = df.set_axis(pd.date_range("2024-03-01", periods=len(df), freq="1h", tz="UTC"))
        out.append((f"wide{seed}", s, _columns(df, 61_200 + seed, s)))
    for seed in range(9):
        df = panel_bars(61_300 + seed)
        s, tick = wide(61_400 + seed, sleeves=df.index.get_level_values("inst").nunique())
        if tick:  # both grids, 0.25 and 0.01, hold quarters
            df = (df * 4.0).round() / 4.0
        out.append((f"wide_panel{seed}", s, _columns(df, 61_500 + seed, s)))
    return out


def digests() -> dict:
    engines = ["python", "rust"] if weir.engine() == "rust" else ["python"]
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        for name, s, df in cases():
            out[name] = _digest(s, df, engines, not name.startswith("wide_panel"))
    return out


if __name__ == "__main__":
    json.dump(digests(), sys.stdout, indent=1, sort_keys=True)
    print()
