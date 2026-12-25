"""Digests of random programs' saved text, IR text, fingerprints and outputs,
for design 0018 phase 3's compatibility check (tests/test_timeframes_rust.py,
``Compatibility``): a program without a timeframe must keep its exact IR text,
saved IR, fingerprint and outputs when IR 12 arrives.

``digests()`` uses only what existed before phase 3 (``saved_ir``,
``ir.to_text``, ``weir.snapshot.fingerprint``, the engines' outputs), so the
same code runs on the old and the new version. The data are integer random
walks over 1024, the same bits on every machine, and a program with ``log`` /
``exp`` / ``pow`` (each platform's libm) records only its texts.
``tests/fixtures/timeframes_compat.json`` holds the result on main before
LUC-72 (generated once, and once more by LUC-137, below):

    git checkout 237db86   # main before LUC-72
    python scripts/build_engine.py && python tests/timeframes_compat.py > tests/fixtures/timeframes_compat.json

LUC-137 recorded it again on ``237db86`` with ``timeframes_compat._sha`` writing every NaN as the positive
quiet NaN, as outputs now are (CHANGELOG, "Every NaN a signal outputs is the same NaN"): only
``signal1``'s two output digests changed, its output being ``-x`` of a NaN.

It covers the random signals of ``test_guarantees`` (plain, with time windows
on a timestamp input, ticked) and every strategy of ``two_exits_compat``.

**Changed once, on 25 December 2026, with the owner's approval:** the output, trade and
snapshot digests of the programs that have a
window of equal values, whose mean and spread are now exact (design 0019, §13). Texts, fingerprints and every other
digest are as recorded.
"""

import hashlib
import json
import os
import random
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import Ratio, Time, WeirError, WeirWarning  # noqa: E402
from weir import snapshot as _snap  # noqa: E402
from weir.compiler import Signal  # noqa: E402

TRANSCENDENTAL = {"log", "exp", "pow"}
N_SIGNALS = 120


def _sha(x) -> str:
    """A text's digest, or an array's with every NaN made the positive quiet NaN first, as ``operators_compat``'s
    (LUC-137): which NaN an operation returns is the platform's and the compiler's. Outputs now write every NaN as
    that one, so the step changes nothing here; on the commits the fixtures were recorded on, it does (``signal1``)."""
    if isinstance(x, str):
        return hashlib.sha256(x.encode()).hexdigest()
    a = np.asarray(x, dtype=np.float64)
    a = np.where(np.isnan(a), np.nan, a)
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _cols(seed, T=300):
    """Three integer random walks over 1024, with NaNs: the same bits everywhere."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(3):
        c = np.cumsum(rng.integers(-2000, 2001, T)).astype(np.float64) / 1024.0
        c[rng.random(T) < 0.03] = np.nan
        out.append(c)
    return out


def timed_signal(seed: int) -> Signal:
    from test_guarantees import gen_num

    def prog(t: Time, a: Ratio, b: Ratio, c: Ratio):
        rng = random.Random(10_000 + seed)
        return gen_num(rng, [a, b, c], rng.randint(3, 6), t)

    return Signal(prog, name=f"timed_{seed}")


def signals():
    from test_guarantees import random_signal, random_ticked_signal

    out = []
    for seed in range(N_SIGNALS):
        out.append((f"signal{seed}", random_signal(seed), None))
    for seed in range(N_SIGNALS // 3):
        out.append((f"timed{seed}", timed_signal(seed), "t"))
    for seed in range(N_SIGNALS // 4):
        out.append((f"ticked{seed}", random_ticked_signal(seed), None))
    return out


def _signal_digest(name, sig, time, engines):
    try:
        saved = "".join(line for line in sig.saved_ir().splitlines(True) if not line.startswith("writer "))
    except WeirError as e:
        saved = "refused " + " ".join(e.codes)
    text = sig.ir.to_text()
    d = {"saved": _sha(saved), "text": _sha(text), "fingerprint": f"{_snap.fingerprint(sig.program_text()):016x}"}
    if any(n.op in TRANSCENDENTAL for n in sig.ir.walk()):
        return d
    a, b, c = _cols(int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little"))
    tick = sig.inputs[-1][1].tick
    if tick is not None:
        a, b, c = (np.round(x / float(tick)) * float(tick) for x in (a, b, c))
    cols = dict(a=a, b=b, c=c)
    if time:
        cols["t"] = 1_700_000_000_000_000.0 + np.cumsum(np.full(len(a), 7_000_000.0))
    for engine in engines:
        out = sig.backtest(**cols, engine=engine)
        d[f"out_{engine}"] = _sha(out.to_numpy() if hasattr(out, "to_numpy") else out)
    return d


def digests(strategies=True) -> dict:
    engines = ["python", "rust"] if weir.engine() == "rust" else ["python"]
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        for name, sig, time in signals():
            out[name] = _signal_digest(name, sig, time, engines)
    if strategies:
        import two_exits_compat
        for name, d in two_exits_compat.digests().items():
            out["strategy_" + name] = d
    return out


if __name__ == "__main__":
    json.dump(digests(), sys.stdout, indent=1, sort_keys=True)
    print()
