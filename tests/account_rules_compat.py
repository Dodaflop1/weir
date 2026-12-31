"""Digests of programs without account rules, for design 0037 phase 1's
compatibility check (tests/test_account_rules.py, ``Compatibility``).

A program without ``account_rules=`` must keep its exact IR version, text,
fingerprint, outputs, trades and snapshots on both engines (0037 §7, D13).
``digests()`` uses only what existed before phase 1 (``saved_ir``,
``ir.to_text``, the program's fingerprint, the engines' output columns, the
trade list, a live snapshot), so the same code runs on the old and the new
version. ``tests/fixtures/account_rules_compat.json`` holds the result on
main before LUC-140, generated once, never regenerated:

    git worktree add /tmp/before origin/main      # main before LUC-140
    cp tests/account_rules_compat.py /tmp/before/tests/
    cd /tmp/before && python scripts/build_engine.py && python tests/account_rules_compat.py > account_rules_compat.json

One refresh since, from main itself: #167 (LUC-119) saves programs with
calendar fields as IR 24, so the ``version`` and ``saved`` digests of
``calendar1``, ``calendar5`` and ``timed0`` to ``timed3`` were taken from
main at 8e61f83 (where this module's digests equal the branch's on every
program); every other digest is the original. And the fixture first held
only the draws without ``exchange_calendars`` (``signal_cal_noxc*``): the
draws with it (``signal_cal_xc*``) were added from the same main, and the
test compares the set its environment produces.

The strategies are ``trade_management_compat``'s and ``cost_series_compat``'s
(0016's random strategies, resting limits, sleeves on panels, two exit slots,
market-on-close rules, capacity, margin, financing, every cost form, stop and
stop-limit entries, brackets in every form, fill-bar brackets, trails and
breakevens), plus strategies that read a calendar timeframe or
``session_close(..., calendar=)`` with ``bar=`` (phase 1 writes the broker's
calendar table next to the timeframes' tables, so their texts are checked);
the signals are ``fresh_compat``'s (timeframes on ``"24/7"`` and on calendar
tables). Data are integer random walks (``two_exits_compat.bars``), so the
digests are the same bits on every machine.

**Changed once, on 25 December 2026, with the owner's approval:** the output, trade and
snapshot digests of the programs that have a
window of equal values, whose mean and spread are now exact (design 0019, §13). Texts, fingerprints and every other
digest are as recorded.
"""

import json
import os
import sys
import warnings

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import WeirError, WeirWarning  # noqa: E402
from weir.orders import Strategy  # noqa: E402

from capacity_compat import _snapshot  # noqa: E402
from two_exits_compat import TRANSCENDENTAL, _sha, _trades, bars  # noqa: E402

CME = weir.Calendar.session("America/Chicago", "17:00", "16:00", holidays=["2024-12-25"],
                            early_closes={"2024-07-03": "12:15"}, start="2024-01-01", end="2024-12-31", name="CME")


def _calendar_strategy(seed):
    """A strategy reading a daily timeframe on a calendar table, or the session's close, with ``bar="1h"``."""
    from weir import Costs, Orders, Price, Time, ema, session_close, timeframe, units, where

    def rules(open: Price, high: Price, low: Price, close: Price, t: Time) -> Orders:
        day = timeframe("1D", t=t, calendar=CME if seed % 2 else "24/7", bar="1h")
        prev = day.last(close)
        up = where(close > prev, 1.0, -1.0 if seed % 3 else 0.0)
        eoc = session_close(t, bar="1h", calendar=CME) if seed % 4 == 1 else None
        return Orders(entry=up, stop=close * 0.99, exit_on_close=eoc,
                      when_in_position="reverse" if seed % 3 == 0 else "ignore", exit=close < ema(close, 5))

    return Strategy(rules, f"cal{seed}", size=units(10), costs=Costs(commission_pct=0.02, slippage=0.01),
                    capital=20_000.0, bar="1h")


def _calendar_data(seed):
    df = bars(300, 23_000 + seed)
    t = pd.date_range("2024-07-01 22:00", periods=len(df), freq="1h", tz="UTC")
    df = df.set_axis(t)
    return df.assign(t=df.index)


def cases():
    import cost_series_compat
    import trade_management_compat

    out = list(trade_management_compat.cases())
    have = {name for name, _, _ in out}
    out += [c for c in cost_series_compat.cases() if c[0] not in have]
    for seed in range(8):
        out.append((f"calendar{seed}", _calendar_strategy(seed), _calendar_data(seed)))
    return out


def digests() -> dict:
    import fresh_compat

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
        for name, d in fresh_compat.digests().items():
            out[f"signal_{name}"] = d
    return out


if __name__ == "__main__":
    json.dump(digests(), sys.stdout, indent=1, sort_keys=True)
    print()
