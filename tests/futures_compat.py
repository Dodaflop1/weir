"""Digests for design 0038 phase 1's compatibility check (tests/test_futures.py, ``Compatibility``).

Phase 1 adds futures chains (``weir.futures``), a ``futures=`` option on
signals and strategies, and W0240's contract-level mark. A program without
``futures=`` must keep everything it has today (0038 D11, §7):

- every digest of ``adjusted_rust_compat`` (programs that don't adjust, on both
  engines, their compile errors and ``weir explain`` texts, under ``p1_*``;
  adjusting programs' outputs, trades and W0217/W0218 warnings, under
  ``adj_*``), and of ``account_rules_compat`` (``ar_*``: 0016's random
  strategies, every cost form, margin, financing, calendar strategies and
  ``fresh_compat``'s signals), whose IR versions, saved texts, ``to_text()``,
  fingerprints, outputs, trades and snapshots both engines give;
- the TradingView case study's Momentum Sequence strategy (``mom_*``), in its
  float and fixed-point forms, at NQ's and MNQ's point values, on synthetic
  data: its IR version, texts, fingerprint, bars, trades and snapshot, and the
  setup signal's outputs. It carries ``lag(low, 5)`` and ``close + (close -
  stop) * 1.5``, which W0240 refuses only on futures programs;
- ``contracts(n)`` without a point value and with one (``size_*``), since
  phase 1 makes the point value's default mean "the spec's" on futures
  programs only.

``tests/fixtures/futures_compat.json`` holds the result on main before
design 0038 phase 1, generated once, never regenerated except from main itself::

    git worktree add /tmp/before origin/main      # main before design 0038 phase 1
    cp tests/futures_compat.py /tmp/before/tests/
    cd /tmp/before && python scripts/build_engine.py && python tests/futures_compat.py > futures_compat.json

The first recording had ``exchange_calendars`` installed, so it held
``fresh_compat``'s draws with the package (``ar_signal_cal_xc*``) and none of
those without it (``ar_signal_cal_noxc*``). The second set was then recorded on
the same main (``112b31b``) with the package hidden (``sys.modules
["exchange_calendars"] = None`` before running this file), and added; every
other digest of that run equalled the first. The test compares the set its
environment produces, as ``test_account_rules`` does.

Regenerated once since, from main itself: design 0020's phase 3 (#171, merged
as 1661219) rescales adjusting strategies across splits, adds W0219 and
rewords W0217's explanation, so adj_strategy_*, p1_explain_W0217 and
p1_explain_W0219 change on main. Both sets (with and without
exchange_calendars) were recorded again there, the same way; every other
digest equals the first recording's.

The data are integer random walks on a 0.25 grid (``bars``), so the digests
are the same bits on every machine.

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
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import WeirError, WeirWarning  # noqa: E402

from capacity_compat import _snapshot  # noqa: E402
from two_exits_compat import _sha, _trades  # noqa: E402

CASE = os.path.join(HERE, "..", "case-studies", "tradingview-strategies")


def bars(n, seed, start="2025-01-02 00:00"):
    """Hourly OHLCV on NQ's 0.25 grid: an integer random walk in ticks, so every value is exact."""
    rng = np.random.default_rng(seed)
    close = 80_000 + np.cumsum(rng.integers(-40, 41, n))          # ticks, about 20,000 points
    open_ = np.r_[close[:1], close[:-1]] + np.where(rng.random(n) < 0.05, rng.integers(-20, 21, n), 0)
    high = np.maximum(open_, close) + rng.integers(0, 25, n)
    low = np.minimum(open_, close) - rng.integers(0, 25, n)
    volume = rng.integers(100, 5_000, n).astype(np.float64)
    q = lambda x: x.astype(np.float64) * 0.25  # noqa: E731
    return pd.DataFrame({"open": q(open_), "high": q(high), "low": q(low), "close": q(close), "volume": volume},
                        index=pd.date_range(start, periods=n, freq="1h", tz="UTC"))


def _momentum():
    sys.path.insert(0, CASE)
    try:
        import strategies
    finally:
        sys.path.remove(CASE)
    return strategies


def _program(s, name, df, single=True) -> dict:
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
    engines = ["python", "rust"] if weir.engine() == "rust" else ["python"]
    for engine in engines:
        res = s.backtest(df, engine=engine)
        d[f"bars_{engine}"] = _sha(res.bars[list(s.output_names)].to_numpy())
        d[f"trades_{engine}"] = _trades(res.trades)
        if single:
            d[f"snapshot_{engine}"] = _snapshot(s, df, engine)
    return d


def _momentum_digests() -> dict:
    st = _momentum()
    out = {}
    for seed in range(6):
        df = bars(700, 41_000 + seed)
        for fixed in (False, True):
            for pv in (20.0, 2.0):
                trades, control = st.momentum_strategy(point_value=pv, fixed_point=fixed)
                key = f"mom_{seed}_{'fixed' if fixed else 'float'}_{int(pv)}"
                out[key] = _program(trades, key, df)
        setup = st.momentum_sequence.backtest(**{k: df[k] for k in ("open", "high", "low", "close")})
        out[f"mom_{seed}_setup"] = _sha(np.asarray(setup, dtype=np.float64))
    return out


def _size_digests() -> dict:
    from weir import Costs, Orders, Price, contracts, ema, lag, strategy, where
    out = {}
    for k, size in enumerate([contracts(1), contracts(3), contracts(2, point_value=20.0), contracts(1, 1.0),
                              contracts(5, point_value=0.5)]):
        @strategy(size=size, costs=Costs(commission_per_unit=2.5, slippage=0.25), capital=50_000.0)
        def sized(open: Price, high: Price, low: Price, close: Price) -> Orders:
            up = close > ema(close, 10)
            return Orders(entry=where(up, 1.0, -1.0), stop=lag(low, 3), when_in_position="reverse")
        out[f"size_{k}"] = _program(sized, f"size_{k}", bars(300, 42_000 + k))
    return out


def digests() -> dict:
    import account_rules_compat
    import adjusted_rust_compat
    out = dict(adjusted_rust_compat.digests())
    for k, v in account_rules_compat.digests().items():
        out["ar_" + k] = v
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        out.update(_momentum_digests())
        out.update(_size_digests())
    return out


if __name__ == "__main__":
    pd.set_option("mode.chained_assignment", None)
    json.dump(digests(), sys.stdout, indent=1, sort_keys=True, default=lambda v: None if v != v else v)
    print()
