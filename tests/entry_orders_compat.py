"""Digests of programs without stop entries, expiry or cancel, for design
0036's compatibility check (tests/test_entry_orders.py, ``Compatibility``).

A program that doesn't use phase 1 of design 0036 (``stop()``,
``stop_limit()``, ``expire=``, ``cancel=``) must keep its exact IR version,
text, fingerprint, outputs, trades and snapshots (0036 §7, 0022 D14).
``digests()`` uses only what existed before phase 1 (``saved_ir``,
``ir.to_text``, the program's fingerprint, the engines' output columns, the
trade list, a live snapshot), so the same code runs on the old and the new
version. ``tests/fixtures/entry_orders_compat.json`` holds the result on main
before LUC-131 (``e0ffa83``), generated once, never regenerated:

    git worktree add /tmp/before e0ffa83   # main before LUC-131
    cp tests/entry_orders_compat.py /tmp/before/tests/
    cd /tmp/before && python scripts/build_engine.py && python tests/entry_orders_compat.py > entry_orders_compat.json

The cases are ``margin_compat``'s (0016's random strategies, which draw
resting limit entries, program strategies, sleeves on panels, two exit slots,
market-on-close rules, capacity, margin and financing), plus resting limit
entries, the order type phase 1 extends most, under ``limit*``: both sides,
levels on and off a tick grid, placed while in a position, with frozen and
relative brackets, ``risk()`` sizing, a break-even trigger, a market-on-close
rule, sleeves, capacity, margin and financing (a short limit cancelled when
the borrow rate is NaN).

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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import WeirError, WeirWarning  # noqa: E402
from weir.orders import Strategy  # noqa: E402

from capacity_compat import _snapshot  # noqa: E402
from margin_compat import _margin_columns  # noqa: E402
from two_exits_compat import TRANSCENDENTAL, _sha, _trades, bars, panel_bars  # noqa: E402


def _limit(seed, sleeves=None, tick=None):
    """A resting limit entry at a distance from the close (below it for a buy, above it for a sell), placed on
    every signal bar, in a position or not; brackets, sizing and the extra blocks vary with the seed."""
    from weir import (Capacity, Costs, Margin, as_float, Orders, Price, Ratio, Volume, ema, from_entry, lag, limit,
                      percent_of_equity, risk, units, where)
    P = Price if tick is None else Price(tick=tick)
    k = seed % 6
    capacity = Capacity([0.2, None][seed % 2], impact=0.01) if k == 3 else None
    margin = Margin(0.25, 0.1, 0.5) if k == 4 else None
    depth = [0.002, 0.004, 0.0, 0.01, 0.003, 0.006][k]

    def rules(open: P, high: P, low: P, close: P, brw: Ratio) -> Orders:
        f, s = ema(close, 3 + seed % 3), ema(close, 8 + seed % 4)
        side = where(f > s, 1.0, -1.0) if seed % 3 else where(f > s, 1.0, 0.0)
        level = (close if tick is None else as_float(close)) * (1.0 - side * depth)  # off the grid: rounded
        kw = {}
        if k == 5:
            kw["borrow"] = brw
        return Orders(entry=side, entry_type=limit(level),
                      stop=[from_entry(-0.01), close * 0.98, from_entry(-0.012), from_entry(-0.02), from_entry(-0.03),
                            from_entry(-0.015)][k],
                      target=[None, from_entry(0.02), close * 1.03, None, from_entry(0.04), None][k],
                      frozen=bool(seed % 2), exit=close < lag(close, 3) if k == 2 else None,
                      breakeven=from_entry(-0.005) if k == 1 else None,
                      exit_on_close=open < lag(close, 1) * 0.997 if seed % 4 == 0 else None, **kw)

    if capacity is not None:
        def rules_v(open: P, high: P, low: P, close: P, volume: Volume, brw: Ratio) -> Orders:
            return rules(open, high, low, close, brw)
        fn = rules_v
    else:
        fn = rules
    size = [units(40), percent_of_equity(60), risk(150.0), units(25), percent_of_equity(150), units(10)][k]
    costs = Costs(commission_pct=0.05, slippage_ticks=1) if tick else Costs(commission_pct=0.04, slippage=0.01)
    return Strategy(fn, f"limit{seed}", size=size, costs=costs, capital=20_000.0 * (sleeves or 1), sleeves=sleeves,
                    capacity=capacity, margin=margin, borrow_pct=6.0 if k == 5 else None)


def cases():
    import margin_compat

    out = list(margin_compat.cases())
    for seed in range(18):
        tick = [None, 0.25, None][seed % 3]
        df = bars(400, 11_000 + seed, nan_rate=0.01 * (seed % 2), tick=tick)
        df = _margin_columns(df, 11_200 + seed)
        out.append((f"limit{seed}", _limit(seed, tick=tick), df))
    for seed in range(6):
        df = panel_bars(11_300 + seed)
        df = _margin_columns(df, 11_400 + seed)
        out.append((f"limit_panel{seed}", _limit(seed, df.index.get_level_values(1).nunique()), df))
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
