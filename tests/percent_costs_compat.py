"""Digests of programs without percent costs, for design 0039's compatibility
check (tests/test_percent_costs.py, ``Compatibility``).

A program that doesn't use phase 1 of design 0039 (``Costs(slippage_pct=,
half_spread_pct=)``) must keep its exact IR version, text, fingerprint,
outputs, trades and snapshots (0039 §7, 0022 D14), and walk-forward must charge
its switches exactly as before. ``digests()`` uses only what existed before
phase 1 (``saved_ir``, ``ir.to_text``, the program's fingerprint, the engines'
output columns, the trade list, a live snapshot, ``Sweep.walk_forward``), so
the same code runs on the old and the new version.
``tests/fixtures/percent_costs_compat.json`` holds the result on main before
LUC-133 (``f54ee5f``), generated once, never regenerated:

    git worktree add /tmp/before f54ee5f   # main before LUC-133
    cp tests/percent_costs_compat.py /tmp/before/tests/
    cd /tmp/before && python scripts/build_engine.py && python tests/percent_costs_compat.py > percent_costs_compat.json

The cases are ``entry_orders_compat``'s (0016's random strategies, resting
limit and program strategies, sleeves on panels, two exit slots,
market-on-close rules, capacity, margin and financing, limit entries), plus
every fifth of them again under each of today's cost forms, the ones phase 1
touches (``costs*``): a half spread, slippage with a half spread and a per-unit
commission, a negative slippage (accepted today, and kept), and on a tick grid
whole ticks, on-grid amounts, both, and a negative tick. A program those
costs don't compile for (an off-grid amount on a tick grid) is skipped, as
before. ``walk*`` are walk-forward runs with the holdings switch cost
(0017 §4.5): hand-built hold strategies, off and on a tick grid, and a panel
of random order strategies.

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
from two_exits_compat import TRANSCENDENTAL, _sha, _trades  # noqa: E402

# today's cost forms (0014): off a grid, then on one (whole ticks or on-grid amounts of a 0.25 or 0.5 tick)
COSTS_OFF = ({"half_spread": 0.02}, {"slippage": 0.01, "half_spread": 0.005, "commission_per_unit": 0.01},
             {"slippage": -0.003, "commission_pct": 0.1})
COSTS_ON = ({"slippage_ticks": 2, "commission_pct": 0.05}, {"half_spread": 0.5, "commission_per_order": 1.0},
            {"slippage_ticks": 1, "half_spread": 0.5}, {"slippage_ticks": -1})


def _recosted(s, costs, name):
    """``s`` with other costs, everything else as it was (None if they don't compile for it)."""
    from weir import Costs
    try:
        return Strategy(s.fn, name, fills=s.fills, size=s.size, costs=Costs(**costs), capital=s.capital,
                        sleeves=s.sleeves, capacity=s.capacity, margin=s.margin, borrow_pct=s.borrow_pct,
                        cash_pct=s.cash_pct, funding_pct=s.funding_pct, funding_every=s.funding_every, bar=s.bar)
    except WeirError:
        return None


def cases():
    import entry_orders_compat

    base = entry_orders_compat.cases()
    out = list(base)
    for i, (name, s, df) in enumerate(base[::5]):
        for j, costs in enumerate(COSTS_OFF + COSTS_ON):
            r = _recosted(s, costs, f"costs{i}_{j}")
            if r is not None:
                out.append((f"costs{i}_{j}_{name}", r, df))
    return out


class _Picks:
    """A ``select=`` that picks by window from a plan (``test_sweep_composition.ForcedPicks``)."""

    def __init__(self, plan, train, test):
        self.plan, self.train, self.test = plan, train, test

    def __call__(self, frame):
        return self.plan[min((len(frame) - self.train) // self.test, len(self.plan) - 1)]


def walks():
    """(name, factory, data, settings, train, test, periods, freq, plan): walk-forward runs with holdings switch
    costs, picks forced by ``plan`` (None: the best in sample)."""
    import sweep_factories as F

    hold = [{"side": 1.0, "n": 2.0}, {"side": -1.0, "n": 1.0}, {"side": 1.0, "n": 3.0}, {"side": 0.0, "n": 1.0}]
    ticked = [{**s, "ticked": True} for s in hold]
    orders = F.random_grid(11, 6, seed=list(range(6)), fast=[2, 4, 8], sleeves=[5], comm=[0.05, 0.3])
    plan = [0, 1, 1, None, 0, 2, 3, 0, 1]
    return [("walk_hold", F.hold_factory, F.hand_data(), hold, 5, 5, 365, "D", plan),
            ("walk_hold_ticked", F.hold_factory, F.hand_data(), ticked, 5, 5, 365, "D", plan),
            ("walk_orders_panel", F.orders_factory, F.a_panel(3, n=5, T=200), orders, 20, 8, 24 * 365, "h", None)]


def walk_digests(engine) -> dict:
    out = {}
    for name, make, data, settings, train, test, periods, freq, plan in walks():
        sw = weir.sweep(make, data, settings=settings, workers=1, periods=periods, freq=freq, engine=engine)
        wf = sw.walk_forward(train=train, test=test, **({} if plan is None else {"select": _Picks(plan, train, test)}))
        out[name] = {"model": wf["switch_cost_model"], "returns": _sha(wf["returns"].to_numpy()),
                     "switch_cost": _sha(wf["windows"]["switch_cost"].to_numpy())}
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
        for engine in engines:
            for name, d in walk_digests(engine).items():
                out.setdefault(name, {}).update({f"{k}_{engine}": v for k, v in d.items()})
    return out


if __name__ == "__main__":
    json.dump(digests(), sys.stdout, indent=1, sort_keys=True)
    print()
