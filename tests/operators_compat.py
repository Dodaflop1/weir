"""Digests of programs without an operator of design 0040: saved text, IR
text, fingerprint and outputs, for design 0040's compatibility check
(tests/test_operators.py, ``Compatibility``): adding IR 20 (the ``mod``,
``floor``, ``ceil``, ``round``, ``cumprod``, ``rmom``, ``rargext`` and
``valuewhen`` ops) must leave every older program exactly as it was: its
version, its texts, its fingerprint and its output bits, on both engines.

``digests()`` uses only what existed before (``saved_ir``, ``ir.to_text``,
``weir.snapshot.fingerprint``, the engines' backtests on one instrument and on
a panel), so the same code runs on the old and the new version. It covers the
cases of ``tests/rolling_compat.py`` (random programs plain and ticked, panels
and timeframes) and design 0019's random programs (IR 14,
``tests/test_rolling_stats.py``), each on its own data. Programs that use
``log``, ``exp`` or ``pow`` keep only their text digests (their bits come from
each platform's libm). ``tests/fixtures/operators_compat.json`` holds the
result on main before LUC-116:

    git checkout f54ee5f   # main before LUC-116 (stop entries merged)
    python scripts/build_engine.py && python tests/operators_compat.py > tests/fixtures/operators_compat.json

**Changed once, on 25 December 2026, with the owner's approval:** the output, trade and
snapshot digests of the programs that have a
window of equal values, whose mean and spread are now exact (design 0019, §13). Texts, fingerprints and every other
digest are as recorded.
"""

import hashlib
import json
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import WeirWarning  # noqa: E402
from weir import snapshot as _snap  # noqa: E402
from test_guarantees import TRANSCENDENTAL  # noqa: E402

N_PROGRAMS = 60


def _sha(x) -> str:
    """A text's digest, or an array's with every NaN made the positive quiet NaN first: an invalid
    operation (``inf - inf``) gives the default NaN, whose sign bit is set on x86 and clear on arm64, and
    Weir never reads a NaN's sign (see ``tests/capacity_compat.py``)."""
    if isinstance(x, str):
        return hashlib.sha256(x.encode()).hexdigest()
    a = np.asarray(x, dtype=np.float64)
    a = np.where(np.isnan(a), np.nan, a)
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _mat(res) -> np.ndarray:
    return np.asarray(res.to_numpy() if hasattr(res, "to_numpy") else res, dtype=np.float64)


def cases():
    """``(name, signal, kind, data)``: ``kind`` "abc" (columns a, b, c), "abt" (a, b, t), "panel" (a frame) or
    "tf" ((t, a, b))."""
    import test_cross_section as tcs
    import test_guarantees as tg
    import test_rolling_stats as trs
    import test_timeframes as tt
    for seed in range(N_PROGRAMS):
        yield f"plain{seed}", tg.random_signal(seed), "abc", tg.random_data(seed)
    for seed in range(N_PROGRAMS // 3):
        sig = tg.random_ticked_signal(seed)
        yield f"ticked{seed}", sig, "abc", tg.random_tick_data(seed, sig.inputs[0][1].tick)
    for seed in range(N_PROGRAMS // 2):
        yield f"panel{seed}", tcs.random_panel_signal(seed), "panel", tcs.program_panel(seed)
    for seed in range(N_PROGRAMS // 2):
        sig = tt.random_program(seed)
        tf = next(n for n in sig.ir.nodes if n.op == "tf")
        spec = next(k for k, v in tt.SPEC_US.items() if v == (tf.params[2], tf.params[3]))
        yield f"tf{seed}", sig, "tf", tt.random_data(seed, spec, tf.params[4])
    for seed in range(N_PROGRAMS // 2):
        cols = trs.random_columns(seed)
        yield f"rolling{seed}", trs.random_program(seed), "abt", (cols["a"], cols["b"], cols["t"])


def digests() -> dict:
    engines = ["python", "rust"] if weir.engine() == "rust" else ["python"]
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        for name, sig, kind, data in cases():
            saved = "".join(line for line in sig.saved_ir().splitlines(True) if not line.startswith("writer "))
            d = {"saved": _sha(saved), "text": _sha(sig.ir.to_text()),
                 "version": sig.saved_ir().split("\n", 1)[0],
                 "fingerprint": f"{_snap.fingerprint(sig.program_text()):016x}"}
            if any(n.op in TRANSCENDENTAL for n in sig.ir.walk()):
                out[name] = d  # log / exp / pow come from each platform's libm: their bits differ
                continue
            for engine in engines:
                if kind == "abc":
                    a, b, c = data
                    res = sig.backtest(a=a, b=b, c=c, engine=engine)
                elif kind == "abt":
                    a, b, t = data
                    res = sig.backtest(a=a, b=b, t=t, engine=engine)
                elif kind == "panel":
                    res = sig.backtest(data, engine=engine)
                else:
                    t, a, b = data
                    res = sig.backtest(t=t, a=a, b=b, engine=engine)
                d[f"out_{engine}"] = _sha(_mat(res))
            out[name] = d
    return out


if __name__ == "__main__":
    json.dump(digests(), sys.stdout, indent=1, sort_keys=True)
    print()
