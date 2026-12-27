"""Digests for design 0038 phase 3's compatibility check (tests/test_futures_rust.py, ``Compatibility``).

Phase 3 writes futures programs into the IR and runs them on the Rust engine
(the chain stage, the roll block, snapshots, ``Stream::update_chain``).
Nothing the Python engine computed before may change:

- every digest of phase 2's ``futures_roll_compat`` (programs without
  ``futures=`` on both engines: IR versions, saved texts, ``to_text()``,
  fingerprints, outputs, trades, snapshots, compile errors and ``weir
  explain`` texts; futures signals on random chains for each rule);
- futures **strategies** on the Python engine (``fs_*``): each rule and carry
  on hourly chains, the roll's legs and a spread with ``roll_costs``, margin
  per contract, whole contracts from ``percent_of_equity``, account rules (a
  daily loss and a flat-by), and daily bars. Their bars, trades and roll
  legs must stay the same bits, and the Rust engine must give the same.

``tests/fixtures/futures_rust_compat.json`` holds the result on main before
design 0038 phase 3 (``cbcdbf9``), generated once, never regenerated except
from main itself::

    git worktree add /tmp/before origin/main      # main before design 0038 phase 3
    cp tests/futures_rust_compat.py /tmp/before/tests/
    cd /tmp/before && python scripts/build_engine.py && python tests/futures_rust_compat.py > a.json
    python tests/futures_rust_compat.py --no-xc > b.json   # with exchange_calendars hidden

It was recorded twice on that main, with ``exchange_calendars`` installed and
with it hidden, and the two merged: ``ar_signal_cal_xc*`` come from the
first, ``ar_signal_cal_noxc*`` from the second, and every other digest was
equal in both. The test compares the set its own environment produces.

The chains are integer random walks on a 0.25 grid, so the digests are the
same bits on every machine.

**Changed once, on 25 December 2026, with the owner's approval:** the output, trade and
snapshot digests of the programs that have a
window of equal values, whose mean and spread are now exact (design 0019, §13). Texts, fingerprints and every other
digest are as recorded.

**And on the same day, with the owner's approval:** the digests of the 12 `fs_*_daily_loss_bars`, whose `rule_level` on a
trading day's last bar, with a position held overnight, is now the next day's (design 0042, "the account stop after a
day's last bar"). No other output, trade or verdict of theirs changed.
"""

import hashlib
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

if __name__ == "__main__" and "--no-xc" in sys.argv:
    sys.modules["exchange_calendars"] = None  # as the wheel jobs run: without the package

import weir  # noqa: E402
import weir.futures as wf  # noqa: E402
from weir import (Costs, Margin, Orders, Price, Time, WeirWarning, adjusted, as_traded, contracts, ema,  # noqa: E402
                  from_entry, percent_of_equity, rolling_min, strategy, where)
from weir.account_rules import AccountRules, DailyLoss  # noqa: E402

from two_exits_compat import _sha  # noqa: E402
from futures_roll_compat import CME, RULES, chain  # noqa: E402

P = Price(tick=0.25)


def _strategy(fut, seed, **kw):
    """A random rule set: a trend entry on the adjusted close, either long-only with ``from_entry`` brackets and an
    exit, or always in the market with reversals and a stop carried as an adjusted low."""
    rng = np.random.default_rng(20_000 + seed)
    k = int(rng.integers(3, 12))
    stop_k = 0.005 + (0.03 - 0.005) * rng.random()
    reverse = bool(rng.random() < 0.5)
    kw = {"size": contracts(int(rng.integers(1, 4))), "capital": 1_000_000,
          "costs": Costs(commission_per_unit=2.5, slippage_ticks=int(rng.integers(0, 3))), **kw}

    @strategy(futures=fut, **kw)
    def fs(t: Time, open: P, high: P, low: P, close: P) -> Orders:
        a = adjusted(close)
        up = a > ema(a, k)
        return Orders(entry=where(up, 1.0, -1.0) if reverse else where(up, 1.0, 0.0),
                      exit=a < ema(a, 2 * k) if not reverse else None,
                      stop=from_entry(-stop_k) if not reverse else as_traded(rolling_min(adjusted(low), k)),
                      target=from_entry(2 * stop_k) if not reverse else None,
                      when_in_position="reverse" if reverse else "ignore")
    return fs


def _result(res) -> dict:
    out = {"bars": _sha(np.asarray(res.bars.to_numpy(), dtype=np.float64)),
           "trades": hashlib.sha256(res.trades.to_csv(index=False, lineterminator="\n").encode()).hexdigest()}
    fills = res.futures.fills
    if fills is not None:
        out["fills"] = hashlib.sha256(pd.DataFrame(fills).to_csv(index=False, lineterminator="\n").encode()
                                      ).hexdigest()
    out["counts"] = [int(res.futures.zero_size), int(res.futures.expired), int(len(res.futures.rolls))]
    return out


VARIANTS = {
    "legs": {},
    "spread": {"roll_costs": Costs(commission_per_unit=1.0, slippage_ticks=1), "roll_fill": "spread"},
    "rollcosts": {"roll_costs": Costs(commission_per_order=3.0, slippage_ticks=2)},
    "margin": {"margin": Margin.per_contract(initial=20_000, maintenance=18_000), "capital": 150_000},
    "pct": {"size": percent_of_equity(90)},
    "daily_loss": {"account_rules": AccountRules(calendar=CME, daily_loss=DailyLoss(4_000)), "bar": "1h"},
    "flat_by": {"account_rules": AccountRules(calendar=CME, flat_by="15:00"), "bar": "1h"},
}


def _strategy_digests() -> dict:
    out = {}
    for name, rule in RULES.items():
        for k, carry in enumerate((1100, -600, 0)):
            ch = chain(53_000 + 10 * k + len(name), carry, oi=name == "oi")
            fut = wf.Futures(wf.NQ, roll=rule, bar="1h", calendar=CME)
            for vname, kw in VARIANTS.items():
                s = _strategy(fut, 7 * k + len(vname) + len(name), **kw)
                for part, v in _result(s.backtest(ch)).items():
                    out[f"fs_{name}_{k}_{vname}_{part}"] = v
    # the last contract of its table expires (W0967): NQU26 and NQZ26 only
    ch = chain(57_000, 700)
    df = pd.DataFrame({"t": pd.to_datetime(ch.t.astype(np.int64), unit="us", utc=True),
                       "contract": [ch.contracts[k] for k in ch.k], **{c: ch.values[c] for c in wf.RAW}})
    tb = wf.NQ.listing("2026-09", "2026-12", calendar=CME)
    short = wf.Chain(df[df["contract"].isin(list(tb["contract"]))].reset_index(drop=True), tb)
    fut = wf.Futures(wf.NQ, roll=wf.Roll.before_expiry(), bar="1h", calendar=CME)
    for part, v in _result(_strategy(fut, 1).backtest(short)).items():
        out[f"fs_expiry_{part}"] = v
    # daily bars: the backstop and the expiry on session closes
    ch = chain(61_000, 900, start="2026-08-20 00:00", end="2027-03-12 16:00", bar_us=23 * 3_600_000_000)
    fut = wf.Futures(wf.NQ, roll=wf.Roll.before_expiry(), bar="1D", calendar=CME)
    for part, v in _result(_strategy(fut, 99, bar="1D").backtest(ch)).items():
        out[f"fs_daily_{part}"] = v
    return out


def digests() -> dict:
    import futures_roll_compat
    out = dict(futures_roll_compat.digests())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        out.update(_strategy_digests())
    return out


if __name__ == "__main__":
    pd.set_option("mode.chained_assignment", None)
    json.dump(digests(), sys.stdout, indent=1, sort_keys=True, default=lambda v: None if v != v else v)
    print()
