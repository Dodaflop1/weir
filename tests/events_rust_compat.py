"""Digests for design 0023's phase 3 compatibility check (tests/test_events_rust.py,
``Compatibility``).

Phase 3 lets the Rust engine read IR 17 (event inputs) and gives programs with an
event input that text. Every other program must keep its exact IR version, text,
fingerprint, outputs, trades and snapshots (0023 §5.2, 0006 D2), and every
program with an event input must keep its outputs (NaN sign aside in Rust's
backtest, for the two programs named in the test); its fingerprint and live
snapshot change once, by design (below).

``digests()`` uses only what existed before phase 3 (``saved_ir``,
``ir.to_text``, ``program_text``, the engines' backtests, a strategy's trades
and live snapshot, the Python engine's event streams), so the same code runs on
the old and the new version. ``tests/fixtures/events_rust_compat.json`` holds
the result on main before LUC-135 (``6f0dc81``), generated once, never
regenerated:

    git worktree add /tmp/before 6f0dc81   # main before LUC-135
    cp tests/events_rust_compat.py /tmp/before/tests/
    cd /tmp/before && python scripts/build_engine.py && python tests/events_rust_compat.py > events_rust_compat.json

The cases:

- ``events_compat``'s (``timeframes_compat``'s random signals, random
  timeframe programs, random cross-sectional panels, ``margin_compat``'s
  strategies), under ``compat_*``;
- ``operators_compat``'s (random programs plain and ticked, panels,
  timeframes, design 0019's and 0040's operators), under ``operators_*``;
- ``entry_orders_compat``'s (resting limit and stop entries), under
  ``entry_*``;
- ``test_events.random_program``'s event programs on one instrument and on
  panels (per-instrument and global inputs), under ``events_*``: the
  fingerprint of ``program_text()``, the outputs of the default engine (the
  Python engine before phase 3, Rust after) and of the Python engine, and the
  Python engine's live snapshot after half the rows with the rest of the events
  pushed.

Phase 3 changed one thing in those digests by design: a program with an event
input now names its saved text in snapshots (``program_text()`` is
``saved_ir()``, as for every other program), where phase 2, never released,
named phase 2's ``events_text()`` (removed in phase 3). So the 76 ``events_*``
programs' ``fingerprint`` and ``snapshot_python`` digests change; apart from
the NaN signs of two programs' Rust outputs (``Compatibility.NAN_SIGN``),
nothing else does.
``tests/fixtures/events_rust_compat_phase3.json`` holds their new values,
recorded with this branch (``python tests/events_rust_compat.py`` and those two
fields of the 76 entries kept); ``test_events_rust.Compatibility`` checks every
other digest against the file recorded on main, and these against it.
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
from weir import events as wev  # noqa: E402
from weir import snapshot as _snap  # noqa: E402

N_EVENTS = 60
N_EVENT_PANELS = 16


def _sha(a) -> str:
    if isinstance(a, (bytes, str)):
        return hashlib.sha256(a if isinstance(a, bytes) else a.encode()).hexdigest()[:16]
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


def _canonical(data: bytes) -> str:
    """A snapshot's digest with its checksum left out (NaN signs are the platform's, as ``capacity_compat``)."""
    return _sha(bytes(data[:-8]))


def _event_cases():
    from test_events import random_case
    for seed in range(N_EVENTS):
        sig, t, x, ev = random_case(seed)
        yield f"events_{seed}", sig, t, x, ev


def _event_panel_cases():
    from test_events import panel_program, random_events, random_panel
    for seed in range(N_EVENT_PANELS):
        scope = "global" if seed % 2 else "instrument"
        sig = panel_program(seed, scope)
        bar = sig.ir.events[0].decl.bar
        df, names = random_panel(seed + 300, bar)
        rng = np.random.default_rng(seed + 700)
        t = np.unique(df.index.get_level_values(0).to_numpy().astype("datetime64[us]").astype(np.int64)
                      ).astype(np.float64)
        ev = random_events(rng, t, bar, period=sig.ir.events[0].decl.period)
        if scope == "instrument":
            ev["instrument"] = [names[int(i)] for i in rng.integers(0, len(names), len(ev))]
        yield f"events_panel_{seed}", sig, df, ev


def _event_snapshot(sig, t, x, ev) -> str:
    """The Python engine's live state after the first half of the rows, every event pushed."""
    prog = sig._program(None)
    table = wev.prepare(sig.event_inputs[0][1], ev, single=True)
    s = prog.stream()
    half = len(t) // 2
    s.feed([np.asarray(t[:half], dtype=np.float64), np.asarray(x[:half], dtype=np.float64)], [("global", table)])
    return _canonical(s.snapshot())


def digests() -> dict:
    import entry_orders_compat
    import events_compat
    import operators_compat

    out = {}
    for name, d in events_compat.digests().items():
        out["compat_" + name] = d
    for name, d in operators_compat.digests().items():
        out["operators_" + name] = d
    for name, d in entry_orders_compat.digests().items():
        out["entry_" + name] = d
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        for name, sig, t, x, ev in _event_cases():
            d = {"fingerprint": f"{_snap.fingerprint(sig.program_text()):016x}",
                 "out": _sha(np.asarray(sig.backtest(t=t, x=x, ev=ev), dtype=np.float64)),
                 "out_python": _sha(np.asarray(sig.backtest(t=t, x=x, ev=ev, engine="python"), dtype=np.float64)),
                 "snapshot_python": _event_snapshot(sig, t, x, ev)}
            out[name] = d
        for name, sig, df, ev in _event_panel_cases():
            out[name] = {"fingerprint": f"{_snap.fingerprint(sig.program_text()):016x}",
                         "out": _sha(np.asarray(sig.backtest(df, ev=ev), dtype=np.float64)),
                         "out_python": _sha(np.asarray(sig.backtest(df, ev=ev, engine="python"), dtype=np.float64))}
    return out


if __name__ == "__main__":
    json.dump(digests(), sys.stdout, indent=1, sort_keys=True)
    print()
