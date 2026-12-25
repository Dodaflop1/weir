"""Digests of programs without cost series or timetables, for design 0039's
phase 2 compatibility check (tests/test_cost_series.py, ``Compatibility``).

A program that doesn't use phase 2 of design 0039 (a ``Costs`` field given as
a series or a ``by_time`` timetable, or ``Costs(max_age=)``) must keep its
exact IR version, text, fingerprint, outputs, trades and snapshots (0039 §7,
0022 D14), and walk-forward must charge its switches exactly as before. That
includes programs with phase 1's percent costs (bit 8, IR 21): phase 2 adds
its terms so that a program without them keeps its bits (§13).
``digests()`` uses only what existed before phase 2 (``saved_ir``,
``ir.to_text``, the program's fingerprint, the engines' output columns, the
trade list, a live snapshot, ``Sweep.walk_forward``), so the same code runs on
the old and the new version. ``tests/fixtures/cost_series_compat.json`` holds
the result on main before LUC-139 (``35cc093``), generated once, never
regenerated:

    git worktree add /tmp/before 35cc093   # main before LUC-139
    cp tests/cost_series_compat.py /tmp/before/tests/
    cd /tmp/before && python scripts/build_engine.py && python tests/cost_series_compat.py > cost_series_compat.json

The cases are ``percent_costs_compat``'s (0016's random strategies, resting
limit and program strategies, sleeves on panels, two exit slots,
market-on-close rules, capacity, margin and financing, limit entries, and
today's cost forms), plus every fifth of ``entry_orders_compat``'s again under
each of phase 1's percent forms (``pct*``: a slippage percent, a half spread
percent with constant slippage, and on a tick grid a percent with whole ticks
and with an off-grid half spread), and ``test_percent_costs``' random corpus
(``pcorpus*``: percents on and off grids with capacity, margin, every entry
type, two exit slots and market-on-close). ``walk*`` are walk-forward runs
with the holdings switch cost (0017 §4.5): ``percent_costs_compat``'s, and
hold strategies with a slippage percent, off and on a tick grid.

Data are integer random walks over 1024, so the digests are the same bits on
every machine; snapshot digests make NaNs canonical before the checksum, and
programs with ``log`` / ``exp`` / ``pow`` record only their texts.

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

from capacity_compat import _snapshot  # noqa: E402
from percent_costs_compat import _recosted  # noqa: E402
from two_exits_compat import TRANSCENDENTAL, _sha, _trades  # noqa: E402

# phase 1's forms: off a grid, then on one (0.25 or 0.5 ticks: a whole tick, and an off-grid half spread)
PCT_OFF = ({"slippage_pct": 0.1}, {"slippage": 0.01, "half_spread_pct": 0.05, "commission_per_unit": 0.01})
PCT_ON = ({"slippage_ticks": 1, "slippage_pct": 0.2}, {"half_spread": 0.1, "half_spread_pct": 0.02})
N_PCORPUS = 24


def cases():
    import entry_orders_compat
    import percent_costs_compat
    import test_percent_costs as P

    out = list(percent_costs_compat.cases())
    for i, (name, s, df) in enumerate(entry_orders_compat.cases()[::5]):
        for j, costs in enumerate(PCT_OFF + PCT_ON):
            r = _recosted(s, costs, f"pct{i}_{j}")
            if r is not None:
                out.append((f"pct{i}_{j}_{name}", r, df))
    for seed in range(N_PCORPUS):
        sp = P.draw(seed)
        out.append((f"pcorpus{seed}", P.build(sp, name=f"pc{seed}"), P.single_data(sp)))
    for seed in range(700, 703):
        sp0 = P.draw(seed)
        df = P.panel_data(sp0)
        n = df.index.get_level_values(1).nunique()
        sp = dict(sp0, sleeves=n, capital=10_000.0 * n)
        out.append((f"pcorpus{seed}", P.build(sp, name=f"pc{seed}"), df))
    return out


def walks():
    import percent_costs_compat
    import sweep_factories as F
    import test_percent_costs as P

    hold = [{"side": 1.0, "n": 2.0}, {"side": -1.0, "n": 1.0}, {"side": 1.0, "n": 3.0}, {"side": 0.0, "n": 1.0}]
    ticked = [{**s, "ticked": True} for s in hold]
    plan = [0, 1, 1, None, 0, 2, 3, 0, 1]
    return percent_costs_compat.walks() + [
        ("walk_pct_hold", P.pct_hold, F.hand_data(), hold, 5, 5, 365, "D", plan),
        ("walk_pct_hold_ticked", P.pct_hold, F.hand_data(), ticked, 5, 5, 365, "D", plan)]


class _Picks:
    def __init__(self, plan, train, test):
        self.plan, self.train, self.test = plan, train, test

    def __call__(self, frame):
        return self.plan[min((len(frame) - self.train) // self.test, len(self.plan) - 1)]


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
