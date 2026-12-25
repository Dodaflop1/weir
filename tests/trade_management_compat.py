"""Digests of programs without fill-bar brackets, trailing stops or a breakeven
that moves the stop, for design 0036 phase 2's compatibility check
(tests/test_trade_management.py, ``Compatibility``).

A program that doesn't use phase 2 of design 0036 (``exits_on_fill_bar=``,
``trail()``, ``Breakeven(moves="stop")``) must keep its exact IR version,
text, fingerprint, outputs, trades and snapshots (0036 §7, 0022 D14).
``digests()`` uses only what existed before phase 2 (``saved_ir``,
``ir.to_text``, the program's fingerprint, the engines' output columns, the
trade list, a live snapshot), so the same code runs on the old and the new
version. ``tests/fixtures/trade_management_compat.json`` holds the result on
main before LUC-138 (``35cc093``), generated once, never regenerated:

    git worktree add /tmp/before 35cc093   # main before LUC-138
    cp tests/trade_management_compat.py /tmp/before/tests/
    cd /tmp/before && python scripts/build_engine.py && python tests/trade_management_compat.py > trade_management_compat.json

The cases are ``percent_costs_compat``'s (0016's random strategies, resting
limits, sleeves on panels, two exit slots, market-on-close rules, capacity,
margin, financing, today's cost forms), plus the brackets phase 2 extends,
under ``bracket*``: market, limit, stop and stop-limit entries (IR 19), with
stops and targets absolute, relative to the fill or in ticks, frozen or
re-read, ``breakeven=level`` (the target pin, which keeps its meaning),
``risk()`` sizing, "reverse" with a market-on-close rule (two exit slots),
capacity, margin, and percent costs (IR 21); on single instruments, off and on
a tick grid, and on panels with sleeves.

Data are integer random walks over 1024 (``two_exits_compat.bars``), so the
digests are the same bits on every machine; snapshot digests make NaNs
canonical before the checksum (``capacity_compat._snapshot``), and programs
with ``log`` / ``exp`` / ``pow`` record only their texts.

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

from capacity_compat import _snapshot  # noqa: E402
from margin_compat import _margin_columns  # noqa: E402
from two_exits_compat import TRANSCENDENTAL, _sha, _trades, bars, panel_bars  # noqa: E402


def _bracket(seed, sleeves=None, tick=None):
    """A strategy with brackets: the entry type, the levels' forms, frozen, the break-even pin, the sizing, the
    policy and the extra blocks vary with the seed."""
    from weir import (Capacity, Costs, Margin, Orders, Price, Ratio, Volume, as_float, ema, from_entry, lag, limit,
                      percent_of_equity, risk, stop, stop_limit, units, where)
    P = Price if tick is None else Price(tick=tick)
    k = seed % 8
    entry = ["market", "market", "limit", "stop", "stop_limit", "stop", "market", "stop"][k]
    reverse = entry == "market" and seed % 3 == 0
    capacity = Capacity([0.3, None][seed % 2], impact=0.02) if k == 5 else None
    margin = Margin(0.3, 0.2, 0.5) if k == 6 else None
    pct = k == 7

    def rules(open: P, high: P, low: P, close: P) -> Orders:
        f, s = ema(close, 3 + seed % 4), ema(close, 9 + seed % 5)
        side = where(f > s, 1.0, -1.0) if seed % 2 else where(f > s, 1.0, 0.0)
        hi, lo, cl = (high, low, close) if tick is None else (as_float(high), as_float(low), as_float(close))
        kw = {}
        if entry == "limit":
            kw["entry_type"] = limit(cl * (1.0 - side * 0.003))
        elif entry == "stop":
            kw["entry_type"] = stop(where(side > 0.0, hi, lo) * (1.0 + side * 0.001))
        elif entry == "stop_limit":
            lvl = where(side > 0.0, hi, lo)
            kw["entry_type"] = stop_limit(lvl, lvl * (1.0 + side * 0.004))
        if entry != "market" and seed % 4 == 1:
            kw["expire"] = 2
        stop_ = [from_entry(-0.01), close if tick is not None else close * 0.98, from_entry(-0.02),
                 cl * (1.0 - side * 0.015), from_entry(-0.008), from_entry(-0.03), from_entry(-0.012),
                 lag(low, 1) if tick is not None else lo * 0.99][k]
        target = [from_entry(0.02), None, cl * (1.0 + side * 0.03), from_entry(0.015), None, from_entry(0.04),
                  None, from_entry(0.025)][k]
        if k == 1 and tick is not None:
            stop_ = lag(low, 2)  # a ticked level, used as it is
        breakeven = [None, from_entry(-0.004), None, cl * (1.0 - side * 0.006), from_entry(-0.002), None,
                     from_entry(-0.005), None][k]
        return Orders(entry=side, stop=stop_, target=target, frozen=bool(seed % 2), breakeven=breakeven,
                      when_in_position="reverse" if reverse else "ignore",
                      exit=close < lag(close, 4) if k == 2 else None,
                      exit_on_close=open < lag(close, 1) * 0.998 if (reverse or seed % 5 == 0) else None, **kw)

    fn = rules
    if capacity is not None:
        def rules_v(open: P, high: P, low: P, close: P, volume: Volume) -> Orders:
            return rules(open, high, low, close)
        fn = rules_v
    size = [units(30), percent_of_equity(70), risk(120.0), units(15), risk(80.0), units(20), percent_of_equity(120),
            risk(100.0)][k]
    if pct:
        costs = Costs(commission_pct=0.03, slippage_pct=0.02, half_spread_pct=0.01)
    elif tick:
        costs = Costs(commission_pct=0.05, slippage_ticks=1)
    else:
        costs = Costs(commission_pct=0.04, slippage=0.01, commission_per_unit=0.002)
    del Ratio
    return Strategy(fn, f"bracket{seed}", size=size, costs=costs, capital=25_000.0 * (sleeves or 1), sleeves=sleeves,
                    capacity=capacity, margin=margin)


def cases():
    import percent_costs_compat

    out = list(percent_costs_compat.cases())
    for seed in range(32):
        tick = [None, 0.25, None, 1.0][seed % 4]
        df = bars(400, 21_000 + seed, nan_rate=0.01 * (seed % 3 == 0), tick=tick)
        df = _margin_columns(df, 21_200 + seed)
        out.append((f"bracket{seed}", _bracket(seed, tick=tick), df))
    for seed in range(8):
        df = panel_bars(21_300 + seed)
        df = _margin_columns(df, 21_400 + seed)
        out.append((f"bracket_panel{seed}", _bracket(seed, df.index.get_level_values(1).nunique()), df))
    return out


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
            except ValueError:
                text = None
            d = {"saved": _sha(saved) if saved is not None else None, "text": text,
                 "version": saved.split("\n", 1)[0] if saved is not None else None,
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
