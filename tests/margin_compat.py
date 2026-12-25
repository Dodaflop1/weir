"""Digests of programs without margin or financing, for design 0022's
compatibility check (tests/test_margin.py, ``Compatibility``).

A program without ``margin=`` or a financing argument must keep its exact IR
text, fingerprint, outputs and snapshots (0022 D14, §8.3). ``digests()`` uses
only what existed before the margin broker (``saved_ir``, ``ir.to_text``, the
program's fingerprint, the engine's own output columns, the trade list's
columns, a live snapshot), so the same code runs on the old and the new
version. ``tests/fixtures/margin_compat.json`` holds the result on main before
LUC-106 (``c700c0a``):

    git worktree add /tmp/before c700c0a   # main before LUC-106
    cp tests/margin_compat.py /tmp/before/tests/
    cd /tmp/before && python scripts/build_engine.py && python tests/margin_compat.py > margin_compat.json

The cases are design 0021's (``capacity_compat.cases``: 0016's random
strategies, program strategies and sleeves on panels, reversing strategies with
two exit slots, strategies reading ``volume``), plus:

- strategies with ``capacity=`` (design 0021, Python only: they have no IR text
  yet, so ``saved`` and ``text`` are None and only the Python engine's outputs,
  fingerprint and snapshot are recorded), single and with sleeves;
- strategies that read a ``t: Time`` input (financing adds a hidden time
  argument to the broker; a visible one must change nothing);
- levered strategies (``percent_of_equity`` above 100, ``notional`` above the
  capital) that short and lose more than their capital, the programs margin
  would change most if it leaked into a program without it.

Data are integer random walks over 1024 (``two_exits_compat.bars``), so the
digests are the same bits on every machine; snapshot digests make NaNs
canonical before the checksum (``capacity_compat._snapshot``), and programs
with ``log`` / ``exp`` / ``pow`` record only their texts.

Phase 2 (LUC-110, design 0022's Rust broker and IR 16) extended the fixture
with ``margin_*``: strategies with margin and / or financing as phase 1 ran
them on the Python engine (``phase1`` in their entry), single (a quarter on a
tick grid) and with sleeves, some with capacity too. Only those 18 entries
were recorded, on main before LUC-110 (``f21fb90``) the same way, and added to
the file; the earlier entries were left as they were. (Regenerating the whole
fixture on main would not reproduce those earlier entries literally: since
design 0021's phase 2 (#138), the 10 capacity entries recorded before it
have a saved text and ``to_text()`` where they had null, and there are 11 new
keys, Rust's digests of those programs. ``test_margin.Compatibility`` skips a
null value and a key the fixture doesn't have, so the earlier entries' outputs,
fingerprints, trades and snapshots are still checked.) Phase 1 refused the
margin entries' texts, so their ``saved`` and ``text`` are null; their
fingerprint (of the saved lines under phase 1's placeholder header, which the
fingerprint skips), outputs, trades and live snapshot are phase 1's. Phase 2
must reproduce them on both engines (``test_margin.Compatibility``), and a
phase-1 snapshot must restore (``test_margin_rust.Snapshots``).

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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import WeirError, WeirWarning  # noqa: E402
from weir.orders import Strategy  # noqa: E402

from capacity_compat import _snapshot, _volume  # noqa: E402
from capacity_compat import cases as capacity_cases  # noqa: E402
from two_exits_compat import TRANSCENDENTAL, _sha, _trades, bars, panel_bars  # noqa: E402


def _capacity(seed, sleeves=None):
    """A capacity strategy (design 0021): reversing, with a market-on-close argument and a stop."""
    from weir import Capacity, Costs, Orders, Price, Volume, ema, from_entry, lag, percent_of_equity, units, where

    def rules(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
        f, s = ema(close, 3 + seed % 3), ema(close, 9 + seed % 4)
        return Orders(entry=where(f > s, 1.0, -1.0), stop=from_entry(-0.012),
                      when_in_position=["ignore", "reverse"][seed % 2],
                      exit_on_close=open < lag(close, 1) * 0.995)

    size = [units(40), percent_of_equity(80)][seed % 2]
    return Strategy(rules, f"capacity{seed}", size=size, costs=Costs(commission_pct=0.05, commission_per_order=0.5),
                    capital=30_000.0 * (sleeves or 1), sleeves=sleeves,
                    capacity=Capacity([0.05, 0.25, None][seed % 3], impact=[0.0, 0.02][seed % 2]))


def _timed(seed):
    """A strategy with a visible `t: Time` input (the hour decides the market-on-close)."""
    from weir import Costs, Orders, Price, Time, ema, hour, notional, where

    def rules(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
        f, s = ema(close, 4 + seed % 3), ema(close, 10 + seed % 5)
        return Orders(entry=where(f > s, 1.0, -1.0), when_in_position="reverse",
                      exit_on_close=hour(t, "UTC") == 15 + seed % 3)

    return Strategy(rules, f"timed{seed}", size=notional(15_000), costs=Costs(commission_pct=0.04),
                    capital=10_000.0)


def _levered(seed, sleeves=None):
    """Levered and short: 300% of equity, or a notional of twice the capital, with no stop."""
    from weir import Orders, Price, lag, notional, percent_of_equity, where

    def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
        up = close > lag(close, 2 + seed % 3)
        return Orders(entry=where(up, -1.0, 1.0), when_in_position=["reverse", "ignore"][seed % 2], exit=~up)

    size = [percent_of_equity(300), notional(20_000)][seed % 2]
    return Strategy(rules, f"levered{seed}", size=size, capital=10_000.0 * (sleeves or 1), sleeves=sleeves)


def _margin(seed, sleeves=None, tick=None):
    """A strategy with margin and / or financing (design 0022) as phase 1 ran it on the Python engine: levered,
    both policies, margin and borrow series with NaN and out-of-range values, a funding series, constant funding
    on a grid, carry, both deficit rules, and capacity on some."""
    from weir import (Capacity, Costs, Margin, Orders, Price, Ratio, Volume, ema, from_entry, lag,
                      percent_of_equity, notional, units, where)
    P = Price if tick is None else Price(tick=tick)
    k = seed % 6
    margin = None if k == 5 else Margin([0.2, 0.25, 0.5, 0.1, 0.34][k], [0.15, 0.1, 0.4, 0.08, 0.2][k],
                                        [1.0, 0.5, 0.0, 1.0, 0.25][k], deficit=["owe", "forgive"][seed % 2],
                                        initial_short=0.5 if k == 1 else None,
                                        maintenance_short=0.3 if k == 1 else None)
    capacity = Capacity(None, impact=0.01) if k == 3 else None

    def rules(open: P, high: P, low: P, close: P, im: Ratio, brw: Ratio, fund: Price) -> Orders:
        f, s = ema(close, 3 + seed % 3), ema(close, 9 + seed % 4)
        kw = {}
        if margin is not None and k in (0, 4):
            kw["initial_margin"] = im
            kw["maintenance_margin"] = im * 0.6
        if k in (0, 2, 5):
            kw["borrow"] = brw
        if k in (0, 1, 5):
            kw["funding"] = fund
        return Orders(entry=where(f > s, 1.0, -1.0), stop=from_entry(-0.03) if k == 2 else None,
                      exit_on_close=open < lag(close, 1) * 0.996 if seed % 3 == 0 else None,
                      when_in_position=["reverse", "ignore"][(seed // 2) % 2], **kw)

    if capacity is not None:
        def rules_v(open: P, high: P, low: P, close: P, volume: Volume, im: Ratio, brw: Ratio, fund: Price) -> Orders:
            return rules(open, high, low, close, im, brw, fund)
        fn = rules_v
    else:
        fn = rules
    size = [percent_of_equity(400), notional(60_000.0), units(500),
            percent_of_equity(250)][seed % 4]
    costs = (Costs(commission_pct=0.05, slippage_ticks=1) if tick else
             Costs(commission_pct=0.04, commission_per_order=0.5, slippage=0.02))
    fin = {"borrow_pct": [12.0, None, 30.0, 8.0, None, 20.0][k], "cash_pct": [None, 6.0, None, 10.0, None, None][k],
           "bar": "15min" if sleeves is None else "1h"}
    if k in (1, 4):
        fin.update(funding_pct=[0.01, -0.02][k == 4], funding_every="8h")
    return Strategy(fn, f"margin{seed}", size=size, costs=costs, capital=10_000.0 * (sleeves or 1),
                    sleeves=sleeves, margin=margin, capacity=capacity, **fin)


def _margin_columns(df, seed):
    """The margin, borrow and funding series (whole multiples of 1/1024, exact everywhere), and a volume."""
    rng = np.random.default_rng(seed)
    T = len(df)
    im = rng.choice([0.25, 0.5], T)
    im[rng.random(T) < 0.1] = np.nan
    im[rng.random(T) < 0.03] = -0.5                     # out of range: falls back to the constant (W0916)
    brw = rng.choice([4.0, 25.0, 100.0], T)
    brw[rng.random(T) < 0.1] = np.nan                  # not borrowable
    close = np.nan_to_num(df["close"].to_numpy(), nan=100.0)
    fund = np.where(np.arange(T) % 8 == 7, np.round(rng.integers(-40, 60, T) / 1024.0 * close) / 1024.0, 0.0)
    fund[rng.random(T) < 0.05] = np.nan
    return df.assign(im=im, brw=brw, fund=fund, volume=rng.integers(1, 50_000, T).astype(float))


MARGIN_CASES = "margin"  # the prefix of the phase-1 margin cases' names (LUC-110)


def cases():
    out = list(capacity_cases())
    for seed in range(6):
        out.append((f"capacity{seed}", _capacity(seed), _volume(bars(300, 9400 + seed), 9500 + seed)))
    for seed in range(4):
        df = panel_bars(9600 + seed)
        n = df.index.get_level_values(1).nunique()
        rng = np.random.default_rng(9700 + seed)
        df = df.assign(volume=rng.integers(1, 50_000, len(df)).astype(float))
        out.append((f"capacity_panel{seed}", _capacity(seed, n), df))
    for seed in range(4):
        out.append((f"timed{seed}", _timed(seed), bars(300, 9800 + seed, nan_rate=0.01 * (seed % 2))))
    for seed in range(6):
        out.append((f"levered{seed}", _levered(seed), bars(300, 9900 + seed, tick=[None, 0.25][seed % 2])))
    for seed in range(4):
        df = panel_bars(9950 + seed)
        out.append((f"levered_panel{seed}", _levered(seed, df.index.get_level_values(1).nunique()), df))
    # LUC-110: phase 1's margin and financing strategies, recorded on the Python engine (``phase1``)
    for seed in range(12):
        tick = [None, None, None, 0.25][seed % 4]
        df = _margin_columns(bars(400, 10_000 + seed, nan_rate=0.01 * (seed % 2), tick=tick), 10_100 + seed)
        out.append((f"{MARGIN_CASES}{seed}", _margin(seed, tick=tick), df))
    for seed in range(6):
        df = panel_bars(10_200 + seed)
        df = _margin_columns(df, 10_300 + seed)
        out.append((f"{MARGIN_CASES}_panel{seed}", _margin(seed, df.index.get_level_values(1).nunique()), df))
    return out


def digests() -> dict:
    engines = ["python", "rust"] if weir.engine() == "rust" else ["python"]
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        for name, s, df in cases():
            # design 0021, phase 1: no IR text yet (the cases recorded then; a margin case with capacity, LUC-110,
            # runs on both engines once it has a text)
            python_only = getattr(s, "capacity", None) is not None and not name.startswith(MARGIN_CASES)
            try:
                saved = "".join(line for line in s.saved_ir().splitlines(True) if not line.startswith("writer "))
            except WeirError:
                saved = None
            try:
                text = _sha(s.ir.to_text())
            except ValueError:
                text = None
            d = {"saved": _sha(saved) if saved is not None else None, "text": text,
                 "fingerprint": f"{s._program(None).fingerprint:016x}"}
            if any(n.op in TRANSCENDENTAL for n in s.ir.walk()):
                out[name] = d  # log / exp / pow come from each platform's libm: their bits differ
                continue
            single = "inst" not in (df.index.names or [])
            if name.startswith(MARGIN_CASES) and text is None:
                d["phase1"] = True  # recorded on the Python engine of design 0022's phase 1 (LUC-110)
                python_only = True
            for engine in (["python"] if python_only else engines):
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
