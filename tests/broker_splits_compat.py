"""Digests for design 0020 phase 3's compatibility check (tests/test_broker_splits.py, ``Compatibility``).

Phase 3 teaches the strategy broker (0014) and the portfolio broker (0015)
about splits, behind bit 1 of design 0022's broker flag word. A program whose
broker doesn't set the bit must not change: its IR version, saved text,
``to_text()``, fingerprint, both engines' outputs, trades and snapshots.

- ``p2_*``: phase 2's ``adjusted_rust_compat.digests()``, which hold phase 1's
  (programs that don't adjust, their compile errors and ``weir explain``
  texts) and phase 2's adjusting programs (signals, panels, strategies with
  their W0217 and W0218 warnings).
- ``acct_*``: design 0037's ``account_rules_compat.digests()``: the random
  strategies of every broker block (two exit slots, capacity, margin,
  financing, percent costs, cost series, entry orders, trade management,
  sleeves on panels, calendars) and the timeframe signals.
- ``pf_*``: random portfolios (``test_portfolio.random_portfolio``, and
  ``test_portfolio_lots.lot_portfolio`` with lots and tick grids) on panels
  drawn here from integers only, with their texts, fingerprints, both engines'
  outputs and a live snapshot.

``tests/fixtures/broker_splits_compat.json`` holds the result on main before
phase 3 (``112b31b``), generated there and never regenerated. ``fresh_compat``'s
calendar draws depend on whether ``exchange_calendars`` is installed, so the
fixture holds both sets: ``acct_signal_cal_xc*`` recorded with it, and
``acct_signal_cal_noxc*`` recorded on the same commit with it hidden (as the
installed-wheel job runs, without it; every other digest was the same); the
test compares its environment's set::

    git worktree add /tmp/before 112b31b
    cp tests/broker_splits_compat.py /tmp/before/tests/
    cd /tmp/before && python scripts/build_engine.py && python tests/broker_splits_compat.py > broker_splits_compat.json

The data go through no libm call (integer draws, ``*``, ``/`` and rounding), so
the digests are the same bits on every platform.

**Changed once, on 25 December 2026, with the owner's approval:** the output, trade and
snapshot digests of the programs that have a
window of equal values, whose mean and spread are now exact (design 0019, §13). Texts, fingerprints and every other
digest are as recorded.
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
from weir import WeirError, WeirWarning  # noqa: E402

from two_exits_compat import TRANSCENDENTAL, _sha  # noqa: E402

N_PORTFOLIOS = 10
N_LOT_PORTFOLIOS = 8


def uniform(rng, lo, hi):
    """``lo + (hi - lo) * rng.random()``: numpy's ``rng.uniform`` may fuse the multiply and add on arm64."""
    return lo + (hi - lo) * rng.random()


def panel(seed, ticked=False) -> pd.DataFrame:
    """A long panel indexed by (timestamp, instrument) with ``open``, ``close``, ``x``, ``flag`` and ``lot``:
    instruments listing and delisting at random rows, missing bars, prices on a 1/64 grid from integer steps."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 6))
    T = int(rng.choice([30, 80]))
    times = pd.date_range("2024-01-02", periods=T, freq="1D", tz="UTC")
    rows = []
    for j in range(n):
        name = f"P{j}"
        a, b = sorted(int(v) for v in rng.integers(0, T + 1, 2))
        a = 0 if rng.random() < 0.4 else a
        b = T if rng.random() < 0.4 else b
        b = max(b, a + 1) if a < T else b
        c = float(rng.integers(20, 200))
        lot = float(rng.choice([0.0, 1.0, 10.0]))
        for t in range(a, b):
            c = max(np.round(c * (1.0 + int(rng.integers(-60, 61)) / 1024.0) * 64.0) / 64.0, 1.0)
            if t != a and rng.random() < 0.1:
                continue
            o = max(np.round(c * (1.0 + int(rng.integers(-8, 9)) / 1024.0) * 64.0) / 64.0, 1.0)
            x = float(rng.integers(-100, 101)) / 32.0
            rows.append((times[t], name, o, c, x, float(rng.random() < 0.3), lot))
    df = pd.DataFrame(rows, columns=["t", "instrument", "open", "close", "x", "flag", "lot"])
    df = df.set_index(["t", "instrument"]).sort_index()
    if ticked:
        df = weir.round_to_tick(df, {"open": 0.01, "close": 0.01})
    return df


def _canonical(pf, raw, universe, instruments) -> bytes:
    """``capacity_compat.canonical_state`` for a live portfolio: read back by the Python engine and written again
    with every NaN as the positive quiet NaN."""
    import math
    from weir import load_state
    from weir import snapshot as snap

    orig = snap.Writer.f64

    def f64(self, v):
        return orig(self, math.nan if v != v else v)

    snap.Writer.f64 = f64
    try:
        return load_state(pf, raw, universe=universe, instruments=instruments, engine="python").state_bytes()
    finally:
        snap.Writer.f64 = orig


def _pf_digest(pf, df, engines) -> dict:
    try:
        saved = "".join(line for line in pf.saved_ir().splitlines(True) if not line.startswith("writer "))
    except WeirError:
        saved = None
    d = {"saved": _sha(saved) if saved is not None else None, "text": _sha(pf.ir.to_text()),
         "version": saved.split("\n", 1)[0] if saved is not None else None,
         "fingerprint": f"{pf._program(None).fingerprint:016x}"}
    if any(n.op in TRANSCENDENTAL for n in pf.ir.walk()):
        return d
    times = df.index.get_level_values(0).unique()
    half = df[df.index.get_level_values(0) < times[len(times) // 2]]
    universe = sorted(df.index.get_level_values(1).unique())
    for engine in engines:
        res = pf.backtest(df, engine=engine)
        d[f"bars_{engine}"] = _sha(res.bars.select_dtypes("number").to_numpy(dtype=np.float64))
        if pf.absent == "last_close" or pf.fills == "close":  # backtest-only rules: no live object
            continue
        live = pf.live(universe=universe, engine=engine)
        live.warmup(half)
        d[f"snapshot_{engine}"] = _sha(_canonical(pf, live.state_bytes(), universe, live.instruments).hex())
    return d


def _portfolio_digests() -> dict:
    from test_portfolio import random_portfolio
    from test_portfolio_lots import lot_portfolio

    engines = ["python", "rust"] if weir.engine() == "rust" else ["python"]
    out = {}
    for seed in range(N_PORTFOLIOS):
        df = panel(40_000 + seed).drop(columns=["lot"])
        out[f"pf_random_{seed}"] = _pf_digest(random_portfolio(seed), df, engines)
    for seed in range(N_LOT_PORTFOLIOS):
        pf = lot_portfolio(seed)
        df = panel(41_000 + seed, ticked=pf._ticked)
        df["lot"] = np.where(df["lot"] == 0.0, 1.0, df["lot"])
        out[f"pf_lots_{seed}"] = _pf_digest(pf, df, engines)
    return out


def digests() -> dict:
    import account_rules_compat
    import adjusted_rust_compat

    out = {"p2_" + k: v for k, v in adjusted_rust_compat.digests().items()}
    out.update({"acct_" + k: v for k, v in account_rules_compat.digests().items()})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        out.update(_portfolio_digests())
    return out


if __name__ == "__main__":
    pd.set_option("mode.chained_assignment", None)
    json.dump(digests(), sys.stdout, indent=1, sort_keys=True, default=lambda v: None if v != v else v)
    print()
