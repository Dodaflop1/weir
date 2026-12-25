"""Digests for design 0038 phase 2's compatibility check (tests/test_futures_roll.py, ``Compatibility``).

Phase 2 makes the broker trade the roll (0038 D5, D7): a roll block on the
broker, whole contracts, ``Margin.per_contract``, the trade table's roll
columns and futures programs live. Nothing else may change (D11):

- every digest of phase 1's ``futures_compat`` (programs without ``futures=``
  on both engines: IR versions, saved texts, ``to_text()``, fingerprints,
  outputs, trades, snapshots, compile errors and ``weir explain`` texts, the
  account-rules and margin forms, the TradingView case study's Momentum
  Sequence strategy at NQ's and MNQ's point values, and ``contracts(n)``);
- futures **signals** (``fut_*``): a signal on a chain doesn't trade, so the
  chain stage's outputs and the signal's outputs stay the same bits, for each
  roll rule, on random chains with positive, negative and zero carry.

``tests/fixtures/futures_roll_compat.json`` holds the result on main before
design 0038 phase 2 (``4c7c87c``), generated once, never regenerated except
from main itself::

    git worktree add /tmp/before origin/main      # main before design 0038 phase 2
    cp tests/futures_roll_compat.py /tmp/before/tests/
    cd /tmp/before && python scripts/build_engine.py && python tests/futures_roll_compat.py > futures_roll_compat.json

It was recorded twice on that main, with ``exchange_calendars`` installed and
with it hidden (``python tests/futures_roll_compat.py --no-xc``), and the two
merged: ``ar_signal_cal_xc*`` come from the first, ``ar_signal_cal_noxc*``
from the second, and every other digest was equal in both. The test compares
the set its own environment produces.

Re-recorded once since, as the owner decided on LUC-145's review (option A):
the chain stage's ``_margin_close`` is now the held contract's own close on
every row, including a roll's decision row, so the twelve ``fut_*_stage``
digests (one per rule and carry; the chains use a hand-built calendar, so the
sets with and without ``exchange_calendars`` share them) were recorded again
from this branch. Every other digest equals the recording on main.

The chains are integer random walks on a 0.25 grid, so the digests are the
same bits on every machine. The roll schedule is hashed as CSV with ``\n``
line endings on every platform (pandas writes ``\r\n`` on Windows otherwise);
on Linux, where the fixture was recorded, that is the same text.

**Changed once, on 25 December 2026, with the owner's approval:** the output, trade and
snapshot digests of the programs that have a
window of equal values, whose mean and spread are now exact (design 0019, §13). Texts, fingerprints and every other
digest are as recorded.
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
from weir import (Bool, Calendar, Price, Ratio, Time, WeirWarning, adjusted, as_traded, ema, lag, rolling_max,  # noqa: E402
                  signal)

from two_exits_compat import _sha  # noqa: E402

CHI = "America/Chicago"
CME = Calendar.session(CHI, "17:00", "16:00", holidays=["2026-11-26", "2026-12-25", "2027-01-01", "2027-03-26"],
                       start="2024-01-01", end="2029-12-31", name="CME")


def _grid(start, end, bar_us):
    lo = int(pd.Timestamp(start).tz_localize(CHI).value // 1000)
    hi = int(pd.Timestamp(end).tz_localize(CHI).value // 1000)
    d0 = pd.Timestamp(start).date() - pd.Timedelta(days=2)
    d1 = pd.Timestamp(end).date() + pd.Timedelta(days=2)
    out = []
    for o, c, _, _, _ in CME.sessions(d0, d1):
        t = o
        while t + bar_us <= c:
            if lo <= t <= hi:
                out.append(t)
            t += bar_us
    return np.array(sorted(out), dtype=np.int64)


def chain(seed, carry, start="2026-08-20 00:00", end="2027-03-12 16:00", bar_us=3_600_000_000, oi=False, spec=wf.NQ):
    """A chain of NQU26..NQH27 on hourly bars: one integer walk in ticks, each later contract ``carry`` ticks
    above the one before, a few bars missing, volume that moves to the next contract over time."""
    rng = np.random.default_rng(seed)
    tb = spec.listing("2026-09", "2027-06", calendar=CME)
    names = list(tb["contract"])
    last = dict(zip(names, tb["last_trade"]))
    times = _grid(start, end, bar_us)
    n = len(times)
    base = 80_000 + np.cumsum(rng.integers(-20, 21, n))
    rows = []
    for j, name in enumerate(names):
        c = base + j * carry + rng.integers(-3, 4, n)
        o = np.r_[c[:1], c[:-1]] + rng.integers(-2, 3, n)
        h = np.maximum(o, c) + rng.integers(0, 6, n)
        lo_ = np.minimum(o, c) - rng.integers(0, 6, n)
        v = rng.integers(100, 5_000, n) * (1 + j * np.arange(n) // max(n // 3, 1))
        gone = rng.random(n) < 0.03
        for i in range(n):
            if times[i] >= last[name] or gone[i]:
                continue
            row = [pd.Timestamp(int(times[i]), unit="us", tz="UTC"), name, o[i] * 0.25, h[i] * 0.25,
                   lo_[i] * 0.25, c[i] * 0.25, float(v[i])]
            if oi:
                row.append(float(1_000 + j * i))
            rows.append(row)
    cols = ["t", "contract", "open", "high", "low", "close", "volume"] + (["open_interest"] if oi else [])
    return wf.Chain(pd.DataFrame(rows, columns=cols), tb)


RULES = {"default": wf.Roll.before_expiry(), "session_end": wf.Roll.before_expiry(at="session_end"),
         "volume": wf.Roll.volume(confirm=2), "oi": wf.Roll.open_interest()}


def _signals(fut):
    @signal(futures=fut)
    def ret(t: Time, close: Price) -> Ratio:
        return adjusted(close) / lag(adjusted(close), 1)

    @signal(futures=fut)
    def breakout(t: Time, high: Price, close: Price) -> Bool:
        return adjusted(close) > lag(rolling_max(adjusted(high), 20), 1)

    @signal(futures=fut)
    def level(t: Time, low: Price, close: Price) -> Price:
        return as_traded(lag(ema(adjusted(low), 10), 5))

    @signal(futures=fut)
    def raw(open: Price, close: Price) -> Ratio:
        return (close - open) / open

    return {"ret": ret, "breakout": breakout, "level": level, "raw": raw}


def _futures_digests() -> dict:
    out = {}
    for name, rule in RULES.items():
        for k, carry in enumerate((1100, -600, 0)):
            ch = chain(43_000 + 10 * k + len(name), carry, oi=name == "oi")
            fut = wf.Futures(wf.NQ, roll=rule, bar="1h", calendar=CME)
            r = wf.run(fut, ch)
            key = f"fut_{name}_{k}"
            out[f"{key}_stage"] = _sha(np.asarray(r.frame.to_numpy(), dtype=np.float64))
            out[f"{key}_rolls"] = hashlib.sha256(r.rolls.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
            for sname, s in _signals(fut).items():
                out[f"{key}_{sname}"] = _sha(np.asarray(s.backtest(ch), dtype=np.float64))
            out[f"{key}_mnq"] = _sha(np.asarray(
                _signals(wf.Futures(wf.MNQ, roll=rule, bar="1h", calendar=CME))["ret"].backtest(
                    chain(43_000 + 10 * k + len(name), carry, oi=name == "oi", spec=wf.MNQ)),
                dtype=np.float64))
    return out


def digests() -> dict:
    import futures_compat
    out = dict(futures_compat.digests())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        out.update(_futures_digests())
    return out


if __name__ == "__main__":
    pd.set_option("mode.chained_assignment", None)
    json.dump(digests(), sys.stdout, indent=1, sort_keys=True, default=lambda v: None if v != v else v)
    print()
