"""Digests for design 0037 phase 2's compatibility check (tests/test_account_rules_rust.py, ``Compatibility``).

Phase 2 moves account rules into the Rust engine and the saved format (IR 25). Two things must not change:

- programs without account rules: their IR versions, saved texts, ``to_text()``, fingerprints, both engines'
  outputs, trades and snapshots (phase 1's ``account_rules_compat.digests()``, under ``p1_*``), and the text of
  every ``weir explain`` entry (``explain_*``);
- what a strategy with account rules computes: its bars (every output), trades, evaluation (the verdict and the
  day table), the run-time warnings, and the outputs and warnings of a live run fed the same rows (``acct_*``). On
  main these ran on the Python engine; after phase 2 ``engine="auto"`` runs them in Rust, so equal digests show
  that Rust gives Python's bits.

Snapshots of strategies with account rules are left out: phase 1's name the fingerprint of a placeholder text,
which IR 25 replaces (design 0037, §13).

The data and rule sets use only integer draws, ``rng.random()`` and exact arithmetic (``uniform`` below, prices
on a quarter grid), never libm (``np.exp``, normal or exponential draws), whose last bit differs between
platforms. ``tests/fixtures/account_rules_rust_compat.json`` holds the result on main before LUC-0037 phase 2
(``112b31b``), regenerated only from main itself::

    git worktree add /tmp/before 112b31b
    cp tests/account_rules_rust_compat.py /tmp/before/tests/
    cd /tmp/before && python scripts/build_engine.py && python tests/account_rules_rust_compat.py > account_rules_rust_compat.json

The first recording ran without ``exchange_calendars``, so it held only ``fresh_compat``'s draws without it
(``p1_signal_cal_noxc*``). The draws with it (``p1_signal_cal_xc*``) were then recorded on the same main
(``112b31b``) with the package installed, every other digest the same bits; the test compares the set its
environment produces, as phase 1's does.

**Changed once, on 25 December 2026, with the owner's approval:** the output, trade and
snapshot digests of the programs that have a
window of equal values, whose mean and spread are now exact (design 0019, §13). Texts, fingerprints and every other
digest are as recorded.

**And on the same day, with the owner's approval:** the `bars` and `live` digests of `acct_3`, `acct_5`,
`acct_31`, `acct_43` and `acct_47`, whose `rule_level` on a trading day's last bar, with
a position held overnight, is now the next day's (design 0042, "the account stop after a day's last bar"). No other
output, trade or verdict of theirs changed.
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

import weir  # noqa: E402
from weir import WeirWarning  # noqa: E402

N_RUNS = 48          # general draws
N_TIGHT = 16         # biased to wide bars under a tight intraday trail (ambiguous bars, path="worst")
TIGHT_SEEDS = 10_000


def _sha(a) -> str:
    if isinstance(a, (bytes, str)):
        return hashlib.sha256(a if isinstance(a, bytes) else a.encode()).hexdigest()[:16]
    a = np.asarray(a, dtype=np.float64)
    a = np.ascontiguousarray(np.where(np.isnan(a), np.nan, a))  # every NaN the positive quiet NaN
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


def _warned(w) -> str:
    return _sha("\n".join(str(x.message) for x in w if isinstance(x.message, WeirWarning)))


def uniform(rng, lo, hi):
    """``lo + (hi - lo) * rng.random()``: exact on every platform (no libm)."""
    return lo + (hi - lo) * rng.random()


def draw(seed):
    """``test_account_rules.draw``, with ``uniform`` above for numpy's ``rng.uniform``."""
    rng = np.random.default_rng(seed)
    pick = lambda xs, p=None: xs[int(rng.choice(len(xs), p=p))]  # noqa: E731
    sp = {"seed": seed}
    sp["calendar"] = pick(["24/7", "cme", "ny"], [0.4, 0.4, 0.2])
    sp["tick"] = pick([None, 0.25, 1.0], [0.4, 0.4, 0.2])
    sp["policy"] = pick(["ignore", "reverse"])
    sp["n"] = float(pick([1, 3, 10]))
    sp["pv"] = 2.0
    sp["stop"] = rng.random() < 0.5
    sp["slip"] = int(rng.integers(0, 2))
    sp["comm"] = float(pick([0.0, 0.62]))
    sp["margin"] = (0.05, 0.045, 0.5) if rng.random() < 0.25 else None
    sp["capital"] = 50_000.0 if sp["margin"] is None else float(pick([8_000.0, 20_000.0]))
    unit = sp["n"] * sp["pv"] * 15.0                 # money per typical bar
    sp["daily"] = round(unit * uniform(rng, 1.0, 4.0)) if rng.random() < 0.7 else None
    sp["basis"] = pick(["equity", "realized"], [0.8, 0.2])
    sp["fails"] = rng.random() < 0.2
    sp["dd"] = round(unit * uniform(rng, 2.0, 8.0)) if rng.random() < 0.8 else None
    if sp["daily"] is not None and sp["dd"] is not None and sp["daily"] >= sp["dd"]:
        sp["daily"] = sp["dd"] // 2
    sp["trail"] = pick(["none", "eod", "intraday"], [0.2, 0.3, 0.5])
    sp["lock"] = pick(["start", None, "plus"])
    sp["contracts"] = float(pick([None, 2.0, 5.0], [0.6, 0.2, 0.2]) or 0.0) or None
    sp["trades"] = pick([None, 2, 4], [0.6, 0.2, 0.2])
    sp["flat_by"] = pick([None, "before", "hhmm"], [0.4, 0.3, 0.3])
    sp["target"] = round(unit * uniform(rng, 2.0, 6.0)) if rng.random() < 0.6 else None
    sp["min_days"] = int(rng.integers(0, 3))
    sp["share"] = pick([None, 0.6], [0.7, 0.3])
    sp["on_pass"] = pick(["stop", "continue"], [0.6, 0.4])
    sp["path"] = pick(["tradingview", "worst"], [0.6, 0.4])
    sp["start"] = rng.random() < 0.3
    if all(sp[k] is None for k in ("daily", "dd", "contracts", "trades", "flat_by", "target")):
        sp["dd"] = round(unit * 4.0)
    if seed >= TIGHT_SEEDS:
        sp.update(trail="intraday", dd=round(unit * uniform(rng, 1.5, 3.0)), daily=None, margin=None,
                  capital=50_000.0, lock=None, target=None)
    return sp


def data(seed, T=220):
    """Hourly bars on the draw's calendar (``test_account_rules.session_times``), prices on a quarter grid from
    integer walks: gaps at the open, jumps, wide bars, rows without prices, random signals and stop levels."""
    from test_account_rules import session_times
    sp = draw(seed)
    rng = np.random.default_rng(70_000 + seed)
    times = session_times(sp, rng, T)
    T = len(times)
    step = rng.integers(-60, 61, T) * rng.choice([1, 2, 4], T)
    step = np.where(rng.random(T) < 0.05, step * 6, step)                     # jumps: gaps through levels
    c = (72_000 + np.cumsum(step) + rng.integers(0, 4, T)).astype(np.float64) / 4.0
    o = np.r_[c[0], c[:-1]] + np.where(rng.random(T) < 0.3, rng.integers(-16, 17, T), 0) / 4.0
    o = o + np.where(rng.random(T) < 0.04, rng.integers(-240, 241, T), 0) / 4.0  # gaps at the open
    wide = np.where(rng.random(T) < (0.6 if seed >= TIGHT_SEEDS else 0.25), 120, 24)
    h = np.maximum(o, c) + (rng.integers(0, 1 << 20, T) % (wide * 2 + 1)) / 4.0
    lo = np.minimum(o, c) - (rng.integers(0, 1 << 20, T) % (wide * 2 + 1)) / 4.0
    if sp["tick"]:
        o, h, lo, c = (np.round(x / sp["tick"]) * sp["tick"] for x in (o, h, lo, c))
        h, lo = np.maximum.reduce([h, o, c]), np.minimum.reduce([lo, o, c])
    nan_rows = rng.random(T) < 0.02
    for x in (o, h, lo, c):
        x[nan_rows] = np.nan
    side = np.where(rng.random(T) < 0.5, 1.0, -1.0)
    sig = np.where(rng.random(T) < 0.35, side, 0.0)
    ex = rng.random(T) < 0.08
    dist = rng.choice([10.0, 25.0, 60.0], T) + rng.integers(0, 4, T) / 4.0
    lvl = np.where(np.isnan(c), np.nan, c - side * dist)
    df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "sig": sig, "ex": ex, "lvl": lvl}, index=times)
    return sp, df


def strategy(sp, times):
    from test_account_rules import build
    return build(sp, times)


def _evaluation(res) -> str:
    ev = res.evaluation
    days = ev.days
    numeric = days.select_dtypes("number").to_numpy(dtype=np.float64) if len(days) else np.zeros(0)
    return _sha(str(ev) + "|" + ",".join(map(str, days.columns)) + "|" + _sha(numeric))


def _live(s, df):
    from test_account_rules import live_rows
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", WeirWarning)
        live = s.live()
        rows = [live.update(**r) for r in live_rows(s, df)]
    values = [[float(st.values[k]) for k in s.bar_columns] for st in rows]
    return _sha(values), _warned(w)


def account_digests(engine=None) -> dict:
    """The ``acct_*`` digests, on ``engine`` (``None``: ``engine="auto"``, as on main)."""
    out = {}
    seeds = list(range(N_RUNS)) + list(range(TIGHT_SEEDS, TIGHT_SEEDS + N_TIGHT))
    for seed in seeds:
        sp, df = data(seed)
        s = strategy(sp, df.index)
        kw = {} if engine is None else {"engine": engine}
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", WeirWarning)
            res = s.backtest(df, **kw)
        d = {"bars": _sha(res.bars[list(s.output_names)].to_numpy(dtype=np.float64)),
             "trades": _sha(res.trades.select_dtypes("number").to_numpy(dtype=np.float64)),
             "reasons": _sha(",".join(map(str, res.trades["reason"]))),
             "evaluation": _evaluation(res), "warned": _warned(w)}
        if engine is None:
            d["live"], d["live_warned"] = _live(s, df)
        out[f"acct_{seed}"] = d
    return out


def digests() -> dict:
    import account_rules_compat
    from weir.diagnostics import EXPLANATIONS

    out = {"p1_" + k: v for k, v in account_rules_compat.digests().items()}
    for code, text in EXPLANATIONS.items():
        out["explain_" + code] = _sha(text)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        out.update(account_digests())
    return out


if __name__ == "__main__":
    pd.set_option("mode.chained_assignment", None)
    json.dump(digests(), sys.stdout, indent=1, sort_keys=True, default=lambda v: None if v != v else v)
    print()
