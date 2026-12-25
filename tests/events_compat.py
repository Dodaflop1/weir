"""Digests of programs without event inputs, for design 0023's compatibility
check (tests/test_events.py, ``Compatibility``).

A program without an event input must keep its exact outputs, IR text and
fingerprint (0023 §5.2, 0006 D2). ``digests()`` uses only what existed before
phase 1 of design 0023 (``saved_ir``, ``ir.to_text``, the program's
fingerprint, the engines' outputs, a strategy's trade list and live snapshot),
so the same code runs on the old and the new version.
``tests/fixtures/events_compat.json`` holds the result on main before LUC-112
(``6d83745``), generated once (and once more by LUC-137, below):

    git worktree add /tmp/before 6d83745   # main before LUC-112
    cp tests/events_compat.py /tmp/before/tests/
    cd /tmp/before && python scripts/build_engine.py && python tests/events_compat.py > events_compat.json

LUC-137 recorded it again on ``6d83745`` with ``timeframes_compat._sha`` writing every NaN as the positive
quiet NaN, as outputs now are (CHANGELOG, "Every NaN a signal outputs is the same NaN"): only
``signal_signal1``'s two output digests changed, its output being ``-x`` of a NaN.

The cases:

- ``timeframes_compat``'s signals: random programs (plain, with time windows
  on a timestamp input, ticked), under ``signal_*``;
- random timeframe programs (``test_timeframes.random_program``), whose clock
  inference phase 1 extends, on integer data (``tf*``);
- random cross-sectional programs on integer panels (``panel*``), on both
  engines;
- ``margin_compat``'s strategies (0016's random strategies, program
  strategies, sleeves, two exit slots, market-on-close rules, capacity, margin
  and financing), under ``strategy_*``.

Data are integer random walks over 1024, the same bits on every machine;
programs with ``log`` / ``exp`` / ``pow`` record only their texts.

**Changed once, on 25 December 2026, with the owner's approval:** the output, trade and
snapshot digests of the programs that have a
window of equal values, whose mean and spread are now exact (design 0019, §13). Texts, fingerprints and every other
digest are as recorded.
"""

import json
import os
import random
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import Ratio, WeirError, WeirWarning  # noqa: E402
from weir import snapshot as _snap  # noqa: E402
from weir.compiler import Signal  # noqa: E402

from timeframes_compat import TRANSCENDENTAL, _sha  # noqa: E402

N_TF = 30
N_PANEL = 24
MIN = 60_000_000.0
T0 = 1_704_067_200_000_000.0  # 2024-01-01 00:00 UTC


def _texts(sig) -> dict:
    try:
        saved = "".join(line for line in sig.saved_ir().splitlines(True) if not line.startswith("writer "))
    except WeirError as e:
        saved = "refused " + " ".join(e.codes)
    try:
        text = _sha(sig.ir.to_text())
    except ValueError:
        text = None
    return {"saved": _sha(saved), "text": text, "fingerprint": f"{_snap.fingerprint(sig.program_text()):016x}"}


def _tf_data(seed, bar):
    """Regular bars with gaps from 2024-01-01, two integer columns over 1024 with NaNs."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(200, 700))
    t = T0 + bar * np.arange(n)
    keep = rng.random(n) >= rng.choice([0.0, 0.05, 0.2])
    keep[0] = True
    t = t[keep]
    a = np.cumsum(rng.integers(-2000, 2001, len(t))).astype(np.float64) / 1024.0
    b = rng.integers(-3, 4, len(t)).astype(np.float64)
    a[rng.random(len(t)) < 0.05] = np.nan
    b[rng.random(len(t)) < 0.05] = np.nan
    return t, a, b


def tf_cases():
    from test_timeframes import random_program
    for seed in range(N_TF):
        sig = random_program(seed)
        bar = next(n.params[4] for n in sig.ir.nodes if n.op == "tf")
        yield f"tf{seed}", sig, _tf_data(20_000 + seed, bar)


def panel_signal(seed: int) -> Signal:
    from test_guarantees import gen_bool, gen_num

    def prog(a: Ratio, b: Ratio, c: Ratio):
        rng = random.Random(30_000 + seed)
        x = gen_num(rng, [a, b, c], rng.randint(2, 5))
        among = gen_bool(rng, [a, b], 2) if seed % 2 else None
        return {"rank": weir.cs_rank(x, among=among, pct=bool(seed % 3)), "z": weir.cs_zscore(x),
                "dm": weir.ema(weir.cs_demean(x), 3), "x": x}

    return Signal(prog, name=f"panel_{seed}")


def panel_data(seed):
    from two_exits_compat import panel_bars
    df = panel_bars(40_000 + seed)
    return pd.DataFrame({"a": df["close"], "b": df["open"] - df["low"], "c": df["high"]}, index=df.index)


def panel_cases():
    for seed in range(N_PANEL):
        yield f"panel{seed}", panel_signal(seed), panel_data(seed)


def digests() -> dict:
    import margin_compat
    import timeframes_compat

    engines = ["python", "rust"] if weir.engine() == "rust" else ["python"]
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        for name, d in timeframes_compat.digests(strategies=False).items():
            out["signal_" + name] = d
        for name, sig, (t, a, b) in tf_cases():
            d = _texts(sig)
            if not any(n.op in TRANSCENDENTAL for n in sig.ir.walk()):
                for engine in engines:
                    res = sig.backtest(t=t, a=a, b=b, engine=engine)
                    d[f"out_{engine}"] = _sha(res.to_numpy())
            out[name] = d
        for name, sig, df in panel_cases():
            d = _texts(sig)
            if not any(n.op in TRANSCENDENTAL for n in sig.ir.walk()):
                for engine in engines:
                    d[f"out_{engine}"] = _sha(sig.backtest(df, engine=engine).to_numpy())
            out[name] = d
    for name, d in margin_compat.digests().items():
        out["strategy_" + name] = d
    return out


if __name__ == "__main__":
    json.dump(digests(), sys.stdout, indent=1, sort_keys=True)
    print()
