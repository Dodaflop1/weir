"""Digests of programs with a timeframe but without ``fresh``: saved text, IR
text, fingerprint and outputs, for design 0018 phase 4's compatibility check
(tests/test_timeframes_panels.py, ``Compatibility``): accepting ``fresh``
(``tf`` kind 7, IR 13) must leave every IR 12 program exactly as it was.

``digests()`` uses only what existed before phase 4 (``saved_ir``,
``ir.to_text``, ``weir.snapshot.fingerprint``, the engines' backtests on one
instrument and on a panel), so the same code runs on the old and the new
version. It covers phase 1's random programs ("24/7" UTC) and phase 2's
(random calendars; with ``exchange_calendars`` installed, as in CI, some draw
XNYS, CMES or XLON, so those draws are recorded under ``xc``; their texts and
fingerprints carry the exchange's whole table, which follows the installed
``exchange_calendars``' data, so only their outputs are recorded).
``tests/fixtures/fresh_compat.json`` holds the result on main before LUC-74
(generated once, never regenerated):

    git checkout b39ff2b   # main before LUC-74
    python scripts/build_engine.py && python tests/fresh_compat.py > tests/fixtures/fresh_compat.json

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
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import WeirWarning  # noqa: E402
from weir import snapshot as _snap  # noqa: E402

N_PROGRAMS = 60  # phase 1's and phase 2's default `WEIR_TF_N` / `WEIR_CAL_N`


def _sha(x) -> str:
    if isinstance(x, str):
        return hashlib.sha256(x.encode()).hexdigest()
    return hashlib.sha256(np.ascontiguousarray(np.asarray(x, dtype=np.float64)).tobytes()).hexdigest()


def cases():
    """``(name, signal, (t, a, b), exchange)``: phase 1's and phase 2's random programs and data, at their
    default count; ``exchange`` when the calendar is an exchange code."""
    import test_calendars
    import test_timeframes as tt
    for seed in range(N_PROGRAMS):
        sig = tt.random_program(seed)
        tf = next(n for n in sig.ir.nodes if n.op == "tf")
        spec = next(k for k, v in tt.SPEC_US.items() if v == (tf.params[2], tf.params[3]))
        yield f"utc{seed}", sig, tt.random_data(seed, spec, tf.params[4]), False
    tag = "xc" if test_calendars.xc is not None else "noxc"
    for seed in range(N_PROGRAMS):
        sig, c = test_calendars.calendar_program(seed)
        code = c["kw"].get("calendar")
        yield f"cal_{tag}{seed}", sig, test_calendars.calendar_data(seed, c), isinstance(code, str) and code != "FX"


def _panel(t, a, b, seed):
    """Two lanes: the data, and a copy missing 40% of its rows."""
    keep = np.random.default_rng(seed).random(len(t)) < 0.6
    ts = pd.to_datetime(np.r_[t, t[keep]].astype(np.int64), unit="us")
    inst = ["A"] * len(t) + ["B"] * int(keep.sum())
    return pd.DataFrame({"a": np.r_[a, a[keep]], "b": np.r_[b, b[keep]]},
                        index=pd.MultiIndex.from_arrays([ts, inst])).sort_index(level=0, sort_remaining=True)


def digests() -> dict:
    engines = ["python", "rust"] if weir.engine() == "rust" else ["python"]
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        for k, (name, sig, (t, a, b), exchange) in enumerate(cases()):
            d = {}
            if not exchange:
                saved = "".join(line for line in sig.saved_ir().splitlines(True) if not line.startswith("writer "))
                d = {"saved": _sha(saved), "text": _sha(sig.ir.to_text()),
                     "fingerprint": f"{_snap.fingerprint(sig.program_text()):016x}"}
            df = _panel(t, a, b, k)
            for engine in engines:
                d[f"out_{engine}"] = _sha(sig.backtest(t=t, a=a, b=b, engine=engine).to_numpy())
                d[f"panel_{engine}"] = _sha(sig.backtest(df, engine=engine).to_numpy())
            out[name] = d
    return out


if __name__ == "__main__":
    json.dump(digests(), sys.stdout, indent=1, sort_keys=True)
    print()
