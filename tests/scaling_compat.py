"""Digests of strategies that don't scale in or out, for design 0036 phase 5's
compatibility check (tests/test_scaling.py, ``Compatibility``).

Phase 5 lets a position have several entries and be closed in parts. A
strategy without ``pyramiding=``, ``part()`` or ``leg()`` must keep its exact
IR version, text, fingerprint, outputs, trades and snapshots (0036 §7, 0022
D14). ``tests/fixtures/scaling_compat.json`` holds the result on phase 4's
commit, generated once, never regenerated:

    git worktree add /tmp/before c9975e0
    cp tests/scaling_compat.py /tmp/before/tests/
    cd /tmp/before && python scripts/build_engine.py && python tests/scaling_compat.py > scaling_compat.json

The older fixtures (``trade_state_compat.json``, ``sizing_compat.json``, ...)
still check the programs they hold, none of which reads its trade. The cases
here do (``test_trade_state.build``), beside every other block of the broker,
on one instrument and on panels with sleeves.

Data are integer random walks over 1024 (``two_exits_compat.bars``), so the
digests are the same bits on every machine.

**Recorded again when main (``75d596f``) was merged,** before this phase's release: main's fixes change the snapshots of
strategies that apply splits, and `rule_level` on a trading day's last bar with a position held (design 0042, "the
account stop after a day's last bar"). No other column of any bar changed, and no other digest.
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
from test_trade_state import READS, build, draw  # noqa: E402
from two_exits_compat import bars, panel_bars  # noqa: E402


def _columns(df, seed, sp, s):
    """The inputs of ``test_trade_state.build``'s strategies, from whole numbers over powers of two."""
    rng = np.random.default_rng(seed)
    n = len(df)
    sig = np.where(rng.random(n) < 0.35, rng.choice([1.0, -1.0], n), 0.0)
    step = rng.integers(0, 9, n) * 0.25
    up, down = np.maximum(df["open"], df["close"]) + step, np.minimum(df["open"], df["close"]) - step
    buy = (sig >= 0.0) != (sp["entry"] == "limit")
    df = df.assign(sig=sig, lvl=np.where(buy, up, down), stp=np.where(sig >= 0.0, df["close"] - 16.0, df["close"] + 16.0),
                   dist=(df["high"] - df["low"]) * rng.choice([0.5, 1.5], n), x=rng.choice([0.625, 1.0, 1.375], n),
                   spread=rng.integers(1, 40, n) / 1024.0,
                   fund=np.where(rng.random(n) < 0.2, rng.integers(-20, 21, n) / 1024.0, 0.0),
                   brw=np.where(rng.random(n) < 0.1, np.nan, 20.0), volume=rng.integers(5, 300, n) * 1.0)
    if s.splits:
        df["_split"] = np.where(rng.random(n) < 0.03, rng.choice([2.0, 0.5, 4.0], n), 1.0)
    return df.assign(t=df.index) if "t" in dict(s.inputs) else df


def cases():
    out = []
    for seed in range(44):
        sp = draw(62_000 + seed)
        s = build(sp, "read")
        df = bars(250, 62_100 + seed, nan_rate=0.01 * (seed % 3 == 0), tick=sp["tick"])
        df = df.set_axis(pd.date_range("2024-03-01", periods=len(df), freq="1h", tz="UTC"))
        out.append((f"trade{seed}", s, _columns(df, 62_200 + seed, sp, s)))
    for seed in range(9):
        df = panel_bars(62_300 + seed)
        sp = draw(62_400 + seed, sleeves=df.index.get_level_values("inst").nunique())
        sp["reads"] = [i for i in sp["reads"] if READS[i] != "timeframe"] or [0]
        if sp["tick"]:  # both grids, 0.25 and 0.01, hold quarters
            df = (df * 4.0).round() / 4.0
        s = build(sp, "read")
        out.append((f"trade_panel{seed}", s, _columns(df, 62_500 + seed, sp, s)))
    return out


def digests() -> dict:
    engines = ["python", "rust"] if weir.engine() == "rust" else ["python"]
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        for name, s, df in cases():
            out[name] = _digest(s, df, engines, not name.startswith("trade_panel"))
    return out


if __name__ == "__main__":
    json.dump(digests(), sys.stdout, indent=1, sort_keys=True)
    print()
