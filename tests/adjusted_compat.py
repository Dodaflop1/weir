"""Digests of programs without adjusted prices, for design 0020 phase 1's
compatibility check (tests/test_adjusted.py, ``Compatibility``).

A program that never calls ``adjusted()``, annotates ``AdjustedPrice`` or
``AdjustedVolume``, or reads the ``actions`` input must keep its exact IR
version, text, fingerprint, outputs, trades and snapshots on both engines
(0020 D10, 0006 D2), and its compile errors their messages. ``digests()`` uses
only what existed before phase 1, so the same code runs on the old and the new
version. ``tests/fixtures/adjusted_compat.json`` holds the result on main
before LUC-141, regenerated only when main itself changes an entry
(last on ``471cfc4``, whose cost series reworded W0245 and W0247):

    git worktree add /tmp/before 471cfc4   # main before LUC-141
    cp tests/adjusted_compat.py tests/timeframes_compat.py /tmp/before/tests/
    cd /tmp/before && python scripts/build_engine.py && python tests/adjusted_compat.py > adjusted_compat.json

LUC-143 recorded it again on ``471cfc4`` this way (with ``timeframes_compat.py``
copied there too), when LUC-137 (``d4d67f8``), merged next to LUC-141, had made
every output NaN the positive quiet NaN: the array digests come from
``timeframes_compat``'s ``_sha``, which since LUC-137 writes every NaN that way
before hashing, a no-op on that version, so the same code runs on both.
Against the previous recording exactly one entry changed,
``events_compat_signal_signal1``'s ``out_python`` and ``out_rust``: its output
is ``-x`` of a NaN, which both engines gave as the negative NaN (LUC-137 found
the same in ``events_compat``); every other entry is the same bits.

The cases:

- ``events_rust_compat``'s (random signals plain, ticked and with time
  windows, random timeframe programs, cross-sectional panels, ``margin_compat``'s
  strategies, design 0019's and 0040's operators, resting entries, and random
  event programs on one instrument and on panels), under ``events_*``;
- ``trade_management_compat``'s (0016's random strategies, two exit slots,
  market-on-close rules, capacity, margin, financing, percent costs, and
  brackets with trailing stops and break-evens), under ``tm_*``;
- the code, message, label and help of each compile error in ``ERRORS``
  (unit mistakes next to the ones phase 1 adds: W0201, W0202, W0203, W0205,
  W0208, W0209, W0204 and the order checks), under ``error_*``;
- the text of every ``weir explain`` entry, under ``explain_*``.

**Changed once, on 25 December 2026, with the owner's approval:** the output, trade and
snapshot digests of the programs that have a
window of equal values, whose mean and spread are now exact (design 0019, §13). Texts, fingerprints and every other
digest are as recorded.
"""

import hashlib
import json
import math
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import WeirError, WeirWarning  # noqa: E402


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def _errors():
    """Programs that fail to compile with today's unit and order checks: each a thunk that builds the program."""
    from weir import (Costs, Orders, Price, Ratio, Volume, cs_rank, ema, lag, limit, retick, rolling_max, scan,
                      signal, stop, strategy, where, minimum, clip, units)

    def e1():
        @signal
        def f(close: Price, volume: Volume) -> Ratio:
            return (close + volume) / close

    def e2():
        @signal
        def f(close: Price, volume: Volume) -> Ratio:
            return where(close > volume, 1.0, 0.0)

    def e3():
        @signal
        def f(close: Price) -> Ratio:
            return weir.log(close)

    def e4():
        @signal
        def f(close: Price) -> Price:
            return close - 5

    def e5():
        @signal
        def f(close: Price, volume: Volume) -> Ratio:
            return where(close > 0, close, volume) / close

    def e6():
        @signal
        def f(close: Price) -> Ratio:
            return close

    def e7():
        @signal
        def f(close: Price(tick=0.01)) -> Price(tick=0.01):
            return retick(close, 0.003)

    def e8():
        @signal
        def f(close: Price) -> Price:
            return scan(0.0, lambda s: s + close, unit=Price) * close

    def e9():
        @strategy(size=units(1))
        def s(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
            return Orders(entry=where(close > ema(close, 5), 1.0, 0.0), stop=volume)

    def e10():
        @strategy(size=units(1))
        def s(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0, entry_type=limit(close / lag(close, 1)))

    def e11():
        @signal
        def f(close: Price, volume: Volume) -> Ratio:
            return cs_rank(close + volume)

    def e12():
        @signal
        def f(close: Price, volume: Volume) -> Price:
            return minimum(close, volume)

    def e13():
        @signal
        def f(close: Price) -> Price:
            return clip(close, 1, 2)

    def e14():
        @strategy(size=units(1))
        def s(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
            return Orders(entry=1.0, entry_type=stop(volume))

    def e15():
        @strategy(size=units(1), costs=Costs(slippage=0.01))
        def s(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0, target=rolling_max(close, 3) / close)

    return [e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15]


ERRORS = _errors


def _error_digests() -> dict:
    out = {}
    for i, thunk in enumerate(ERRORS(), 1):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                thunk()
        except WeirError as exc:
            out[f"error_{i}"] = [[d.code, d.message, d.label, list(d.help)] for d in exc.diagnostics]
        else:
            out[f"error_{i}"] = None
    return out


def digests() -> dict:
    import events_rust_compat
    import trade_management_compat
    from weir.diagnostics import EXPLANATIONS

    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        for name, d in events_rust_compat.digests().items():
            out["events_" + name] = d
        for name, d in trade_management_compat.digests().items():
            out["tm_" + name] = d
    out.update(_error_digests())
    for code, text in EXPLANATIONS.items():
        out["explain_" + code] = _sha(text)
    return out


if __name__ == "__main__":
    json.dump(digests(), sys.stdout, indent=1, sort_keys=True, default=lambda v: None if v != v else v)
    print()
