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

Phase 2 (LUC-108, design 0021's Rust broker and IR 15) extended the fixture
with two kinds of cases, recorded on main before LUC-108 (``e413b7d``) the same
way (the earlier entries came out unchanged):

- strategies whose rules use design 0019's rolling operators (IR 14), on one
  instrument and with sleeves: IR 15 must leave IR 14 programs as they were;
- ``capacity_*``: strategies with ``capacity=`` as phase 1 ran them on the
  Python engine (``phase1`` in their entry). Phase 1 refused their texts, so
  their ``saved`` and ``text`` are null; their fingerprint (of the saved lines
  under phase 1's placeholder header, which the fingerprint skips), outputs,
  trades and live snapshot are phase 1's. Phase 2 must reproduce them on both
  engines, and a phase-1 snapshot must restore (``test_capacity.Compatibility``).

**Changed once, on 25 December 2026, with the owner's approval:** the output, trade and
snapshot digests of the programs that have a
window of equal values, whose mean and spread are now exact (design 0019, §13). Texts, fingerprints and every other
digest are as recorded.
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


def _rolling(seed, sleeves=None):
    """A strategy whose rules use design 0019's operators (IR 14)."""
    from weir import Costs, Orders, Price, from_entry, lag, rolling_corr, rolling_median, rolling_quantile, where

    def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
        med = rolling_median(close, 5 + seed % 4)
        hi = rolling_quantile(high, 9, 0.8)
        corr = rolling_corr(close, open, 7)
        return Orders(entry=where((close > med) & (corr > 0.0), 1.0, where(close < hi * 0.97, -1.0, 0.0)),
                      stop=from_entry(-0.012), when_in_position=["ignore", "reverse"][seed % 2],
                      exit_on_close=open > lag(hi, 1) if seed % 3 == 0 else None)

    return Strategy(rules, f"rolling{seed}", size=weir.percent_of_equity(40),
                    costs=Costs(commission_pct=0.03, slippage=0.05), capital=30_000.0 * (sleeves or 1),
                    sleeves=sleeves)


def _capacity(seed, sleeves=None, tick=None):
    """A capacity strategy (design 0021) as phase 1 ran it on the Python engine."""
    from weir import (Capacity, Costs, Orders, Price, Volume, ema, from_entry, lag, notional, rolling_mean,
                      units, where)
    P = Price if tick is None else Price(tick=tick)

    def rules(open: P, high: P, low: P, close: P, volume: Volume) -> Orders:
        f, s = ema(close, 3 + seed % 3), ema(close, 9 + seed % 4)
        kw = {"open_volume": rolling_mean(volume, 4)} if seed % 3 == 1 else {}
        return Orders(entry=where(f > s, 1.0, -1.0), stop=from_entry(-0.008), target=from_entry(0.015),
                      exit_on_close=open < lag(close, 1) if seed % 2 else None,
                      when_in_position=["reverse", "ignore"][seed % 2], **kw)

    costs = (Costs(commission_pct=0.05, slippage_ticks=1) if tick else
             Costs(commission_pct=0.05, commission_per_order=1.0, slippage=0.02))
    size = [units(400), notional(30_000.0)][seed % 2]
    return Strategy(rules, f"capacity{seed}", size=size, costs=costs, capital=200_000.0 * (sleeves or 1),
                    sleeves=sleeves, capacity=Capacity([0.05, 0.2, None][seed % 3], impact=[0.0, 0.02][seed % 2]))


CAPACITY_CASES = "capacity"  # the prefix of the phase-1 capacity cases' names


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
    # LUC-108: design 0019's operators (IR 14), and phase 1's capacity strategies
    for seed in range(6):
        out.append((f"rolling{seed}", _rolling(seed), bars(300, 9400 + seed, nan_rate=0.01 * (seed % 2))))
    for seed in range(3):
        df = panel_bars(9500 + seed)
        out.append((f"rolling_panel{seed}", _rolling(seed, df.index.get_level_values(1).nunique()), df))
    for seed in range(8):
        tick = [None, None, 0.25][seed % 3]
        df = _volume(bars(400, 9600 + seed, nan_rate=0.01 * (seed % 2), tick=tick), 9700 + seed)
        df["volume"] = df["volume"] // 8  # small enough that the caps bind often
        out.append((f"{CAPACITY_CASES}{seed}", _capacity(seed, tick=tick), df))
    for seed in range(4):
        df = panel_bars(9800 + seed)
        df = _volume(df, 9900 + seed)
        df["volume"] = df["volume"] // 8
        out.append((f"{CAPACITY_CASES}_panel{seed}", _capacity(seed, df.index.get_level_values(1).nunique()), df))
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
            try:
                text = _sha(s.ir.to_text())
            except ValueError:  # a capacity program in design 0021's phase 1: no IR text yet
                text = None
            d = {"saved": _sha(saved) if saved is not None else None, "text": text,
                 "fingerprint": f"{s._program(None).fingerprint:016x}"}
            if any(n.op in TRANSCENDENTAL for n in s.ir.walk()):
                out[name] = d  # log / exp / pow come from each platform's libm: their bits differ
                continue
            single = "inst" not in (df.index.names or [])
            phase1 = name.startswith(CAPACITY_CASES) and d["text"] is None
            if phase1:
                d["phase1"] = True  # recorded on the Python engine of design 0021's phase 1
            for engine in (["python"] if phase1 else engines):  # (since phase 2 both engines, `Compatibility`)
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
