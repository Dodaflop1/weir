"""Digests of programs without ``capacity=``, for design 0021's compatibility
check (tests/test_capacity.py, ``Compatibility``).

A program without ``capacity=`` must keep its exact IR text, fingerprint,
outputs and snapshots (0021 D13). ``digests()`` uses only what existed before
the capacity broker (``saved_ir``, ``ir.to_text``, the program's fingerprint,
the engine's own output columns, the trade list's columns, a live snapshot),
so the same code runs on the old and the new version.
``tests/fixtures/capacity_compat.json`` holds the result on main before LUC-104
(the snapshot digests were recorded again on the same commit once their NaN
signs were made canonical, see ``_snapshot``; nothing else changed):

    git worktree add /tmp/before fbc3fd9   # main before LUC-104
    cp tests/capacity_compat.py /tmp/before/tests/
    cd /tmp/before && python scripts/build_engine.py && python tests/capacity_compat.py > capacity_compat.json

The cases are design 0016's (``two_exits_compat.cases``: random strategies of
both policies, program strategies, sleeves on panels), plus reversing
strategies with a market-on-close argument (two exit slots, IR 10), with and
without sleeves, and strategies that read a ``volume: Volume`` input without
``capacity=`` (the input alone must change nothing). Data are integer random
walks over 1024, so the digests are the same bits on every machine; programs
with ``log`` / ``exp`` / ``pow`` record only their texts (as 0016's).
"""

import json
import math
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import WeirError, WeirWarning  # noqa: E402
from weir.orders import Strategy  # noqa: E402

from two_exits_compat import TRANSCENDENTAL, _sha, _trades, bars, panel_bars  # noqa: E402
from two_exits_compat import cases as two_exits_cases  # noqa: E402


def _volume(df, seed):
    """An integer volume column (exact on every machine), with zeros and a NaN or two."""
    rng = np.random.default_rng(seed)
    v = rng.integers(0, 50_000, len(df)).astype(float)
    v[rng.random(len(df)) < 0.02] = np.nan
    return df.assign(volume=v)


def _reversing(seed, sleeves=None):
    """Stop-and-reverse with a market-on-close argument (two exit slots, design 0016)."""
    from weir import Costs, Orders, Price, ema, from_entry, lag, units, where

    def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
        f, s = ema(close, 3 + seed % 4), ema(close, 12 + seed % 5)
        return Orders(entry=where(f > s, 1.0, -1.0), stop=from_entry(-0.01 - 0.002 * (seed % 3)),
                      when_in_position="reverse", exit_on_close=open < lag(close, 1) * (0.996 + 0.001 * (seed % 3)))

    return Strategy(rules, f"reversing{seed}", size=units(2), costs=Costs(commission_per_order=0.5, slippage=0.1),
                    capital=20_000.0 * (sleeves or 1), sleeves=sleeves)


def _with_volume(seed):
    """A strategy that reads `volume` but has no `capacity=`."""
    from weir import Costs, Orders, Price, Volume, lag, notional, rolling_mean, where

    def rules(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
        busy = volume > rolling_mean(volume, 5 + seed % 3)
        return Orders(entry=where(busy & (close > lag(close, 1)), 1.0, where(busy, -1.0, 0.0)),
                      exit=~busy, when_in_position=["ignore", "reverse"][seed % 2])

    return Strategy(rules, f"volume{seed}", size=notional(5_000), costs=Costs(commission_pct=0.05),
                    capital=40_000.0)


def cases():
    out = list(two_exits_cases())
    for seed in range(8):
        out.append((f"reversing{seed}", _reversing(seed), bars(400, 9000 + seed, nan_rate=0.01 * (seed % 2),
                                                                tick=[None, 0.5][seed % 2])))
    for seed in range(6):
        df = panel_bars(9100 + seed)
        out.append((f"reversing_panel{seed}", _reversing(seed, df.index.get_level_values(1).nunique()), df))
    for seed in range(6):
        out.append((f"volume{seed}", _with_volume(seed), _volume(bars(300, 9200 + seed), 9300 + seed)))
    return out


def canonical_state(s, raw: bytes) -> bytes:
    """``raw`` (a snapshot of ``s``, from either engine) read back by the Python
    engine and written again with every NaN as the positive quiet NaN, so its
    checksum covers the canonical content."""
    from weir import load_state
    from weir import snapshot as snap

    orig = snap.Writer.f64

    def f64(self, v):
        return orig(self, math.nan if v != v else v)

    snap.Writer.f64 = f64
    try:
        return load_state(s, raw, engine="python").state_bytes()
    finally:
        snap.Writer.f64 = orig


def _snapshot(s, df, engine) -> str:
    """The live state after the first half of the bars (single instrument only),
    with every NaN made the positive quiet NaN (``canonical_state``).

    An invalid operation (``inf - inf``) gives the default NaN, which has the
    sign bit set on x86 (``0xfff8...``) and clear on arm64 (``0x7ff8...``); both
    engines use the hardware's double arithmetic, so they agree on a platform
    but not across them. ``program9`` hits it: a ``cumsum``'s Neumaier
    compensation adds ``-inf`` to 0, ``(-inf - (-inf)) + 0``. CI's arm64 jobs
    printed their snapshot of it (``snapshot_dump``): that field's sign bit and
    the snapshot's checksum, which covers it, are the only bytes that differ
    from x86; every other field is the same bits. A NaN that is only propagated
    keeps its sign everywhere (``program50``'s passed on arm64). Weir never
    reads a NaN's sign, so the digest makes it canonical at the field level,
    before the checksum, and keeps the byte-for-byte check of every other bit
    of the state; per-platform digests would need each platform at fixture
    time, and a restore-and-continue check alone (``test_snapshots`` has it)
    can't see a state that differs only where later rows don't read it."""
    live = s.live(engine=engine)
    live.warmup(df.iloc[: len(df) // 2])
    return _sha(canonical_state(s, live.state_bytes()).hex())


def snapshot_dump(name, engine) -> str:
    """A failed snapshot digest's evidence: every f64 the state writes (its byte offset and bits) and the
    snapshot's hex, from the Python engine's writer (a Rust snapshot is read back and written again by it)."""
    import struct

    from weir import load_state
    from weir import snapshot as snap

    s, df = next((s, df) for n, s, df in cases() if n == name)
    live = s.live(engine=engine)
    live.warmup(df.iloc[: len(df) // 2])
    raw = live.state_bytes()
    fields, orig = [], snap.Writer.f64

    def f64(self, v):
        fields.append(f"{len(self.out)}:{struct.pack('>d', v).hex()}")
        return orig(self, v)

    snap.Writer.f64 = f64
    try:
        load_state(s, raw, engine="python").state_bytes()
    finally:
        snap.Writer.f64 = orig
    return f"{name} {engine} snapshot {raw.hex()}\nf64 fields {' '.join(fields)}"


def digests() -> dict:
    engines = ["python", "rust"] if weir.engine() == "rust" else ["python"]
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        for name, s, df in cases():
            try:
                saved = "".join(line for line in s.saved_ir().splitlines(True) if not line.startswith("writer "))
            except WeirError:
                saved = None
            d = {"saved": _sha(saved) if saved is not None else None, "text": _sha(s.ir.to_text()),
                 "fingerprint": f"{s._program(None).fingerprint:016x}"}
            if any(n.op in TRANSCENDENTAL for n in s.ir.walk()):
                out[name] = d  # log / exp / pow come from each platform's libm: their bits differ
                continue
            single = "inst" not in (df.index.names or [])
            for engine in engines:
                res = s.backtest(df, engine=engine)
                d[f"bars_{engine}"] = _sha(res.bars[list(s.output_names)].to_numpy())
                d[f"trades_{engine}"] = _trades(res.trades)
                if single:
                    d[f"snapshot_{engine}"] = _snapshot(s, df, engine)
            out[name] = d
    return out


if __name__ == "__main__":
    json.dump(digests(), sys.stdout, indent=1, sort_keys=True)
    print()
