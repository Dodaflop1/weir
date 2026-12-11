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
canonical before the checksum (``capacity_compat._snapshot``).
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
    return out


def digests() -> dict:
    engines = ["python", "rust"] if weir.engine() == "rust" else ["python"]
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        for name, s, df in cases():
            python_only = getattr(s, "capacity", None) is not None  # design 0021, phase 1: no IR text yet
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
