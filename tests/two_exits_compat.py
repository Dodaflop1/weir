"""Digests of the random strategies' saved programs and outputs, for design
0016's compatibility check (tests/test_two_exits.py, ``Compatibility``).

``digests()`` uses only what existed before the second exit slot (``saved_ir``,
``ir.to_text``, the engine's own output columns, the trade list), so the same
code runs on the old and the new version. ``tests/fixtures/two_exits_compat.json``
holds its result on main before LUC-54 (generated once, never regenerated):

    git worktree add /tmp/before d67e734   # main before LUC-54
    cp tests/two_exits_compat.py /tmp/before/tests/
    cd /tmp/before && python scripts/build_engine.py && python tests/two_exits_compat.py > two_exits_compat.json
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
from weir.orders import Strategy  # noqa: E402


def _sha(x) -> str:
    if isinstance(x, str):
        return hashlib.sha256(x.encode()).hexdigest()
    return hashlib.sha256(np.ascontiguousarray(np.asarray(x, dtype=np.float64)).tobytes()).hexdigest()


def _trades(t) -> str:
    cols = ["entry_bar", "exit_bar", "side", "qty", "entry_price", "exit_price", "pnl"]
    return _sha(json.dumps([t[c].to_numpy(dtype=float).tolist() for c in cols] + [list(map(str, t["reason"]))]))


def cases():
    """(name, strategy, data): every random strategy the order-layer tests draw (both policies), the
    panel ones that don't reverse, and hand-made ones with market-on-close and sleeves."""
    from test_orders import ohlc, program_strategy, random_strategy
    from test_panel_strategies import ohlc_panel, panel_case

    out = []
    for seed in range(24):
        s = random_strategy(seed)
        out.append((s.name, s, ohlc(T=400, seed=5000 + seed, nan_rate=0.01 * (seed % 3),
                                    tick=[None, 0.5, 2.0][seed % 3])))
    for seed in range(60):
        s = program_strategy(seed)
        out.append((s.name, s, ohlc(T=300, seed=6000 + seed)))
    for seed in range(40):
        case = panel_case(seed)
        if case is not None:
            out.append((f"panel{seed}", case[0], case[2]))
    for seed in range(8):
        df = ohlc_panel(7000 + seed)
        if len(df):
            out.append((f"momentum_panel{seed}", _momentum(seed), df))
    return out


def _momentum(seed):
    from weir import Costs, Orders, Price, lag, units, where

    def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
        up = close > lag(close, 1 + seed % 3)
        return Orders(entry=where(up, 1.0, -1.0), exit=~up, exit_on_close=open < lag(close, 1) * 0.995)

    return Strategy(rules, f"momentum{seed}", size=units(1), costs=Costs(commission_per_order=0.5), sleeves=9)


def digests() -> dict:
    engines = ["python", "rust"] if weir.engine() == "rust" else ["python"]
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        for name, s, df in cases():
            d = {"saved": _sha(s.saved_ir()), "text": _sha(s.ir.to_text())}
            for engine in engines:
                res = s.backtest(df, engine=engine)
                d[f"bars_{engine}"] = _sha(res.bars[list(s.output_names)].to_numpy())
                d[f"trades_{engine}"] = _trades(res.trades)
            out[name] = d
    return out


if __name__ == "__main__":
    json.dump(digests(), sys.stdout, indent=1, sort_keys=True)
    print()
