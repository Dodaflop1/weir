"""Digests for design 0020 phase 2's compatibility check (tests/test_adjusted_rust.py, ``Compatibility``).

Phase 2 moves adjusted prices into the Rust engine and the saved format
(IR 18). Two things must not change:

- programs that don't adjust: their IR versions, saved texts, ``to_text()``,
  fingerprints, both engines' outputs, trades and snapshots, compile errors
  and ``weir explain`` texts (phase 1's ``adjusted_compat.digests()``, under
  ``p1_*``);
- what an adjusting program computes: its outputs in a backtest, live with
  actions pushed on time and late, on panels, and a strategy's bars and
  trades with the W0217 and W0218 warnings each run gives (``adj_*``). On
  main these ran on the Python engine; after phase 2 ``engine="auto"`` runs
  them in Rust, so equal digests show that Rust gives Python's bits.

Snapshots of adjusting programs are left out: phase 1's name the fingerprint
of a placeholder text, which IR 18 replaces (design 0020, §11).

``tests/fixtures/adjusted_rust_compat.json`` holds the result on main before
LUC-142 (``c6e67e5``), regenerated only from main itself::

    git worktree add /tmp/before c6e67e5
    cp tests/adjusted_rust_compat.py /tmp/before/tests/
    cd /tmp/before && python scripts/build_engine.py && python tests/adjusted_rust_compat.py > adjusted_rust_compat.json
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

N_SIGNALS = 24
N_PANELS = 8
N_STRATEGIES = 8


def _sha(a) -> str:
    if isinstance(a, (bytes, str)):
        return hashlib.sha256(a if isinstance(a, bytes) else a.encode()).hexdigest()[:16]
    a = np.asarray(a, dtype=np.float64)
    a = np.ascontiguousarray(np.where(np.isnan(a), np.nan, a))  # every NaN the positive quiet NaN
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


def _warned(w) -> str:
    """The W0217 and W0218 warnings of a run, in order."""
    return _sha("\n".join(str(x.message) for x in w if "W0217" in str(x.message) or "W0218" in str(x.message)))


def _signal_digests() -> dict:
    from test_adjusted import bars, drive, program, random_actions, rows, table
    out = {}
    for seed in range(N_SIGNALS):
        rng = np.random.default_rng(30_000 + seed)
        t = rows(int(rng.integers(15, 60)), rng)
        df = bars(t, rng)
        acts = random_actions(t, rng, n=int(rng.integers(1, 9)))
        sig = program(seed)
        ev = table(acts)
        back = sig.backtest(df, actions=acts).to_numpy(dtype=np.float64)
        on_time, _, _ = drive(sig, df, ev, np.random.default_rng(seed))
        late, _, _ = drive(sig, df, ev, np.random.default_rng(seed), late_p=0.4)
        out[f"adj_signal_{seed}"] = {"backtest": _sha(back), "live": _sha(on_time), "late": _sha(late)}
    return out


def _panel_digests() -> dict:
    from test_adjusted import panel, program
    out = {}
    for seed in range(N_PANELS):
        long, _, acts = panel(31_000 + seed)
        sig = program(seed)
        out[f"adj_panel_{seed}"] = _sha(sig.backtest(long, actions=acts).to_numpy(dtype=np.float64))
    return out


def _strategy_digests() -> dict:
    from weir import Orders, Price, Time, adjusted, as_traded, ema, rolling_min, strategy, where
    from test_adjusted import bars, random_actions, rows, table, ts, us_of

    @strategy(size=weir.percent_of_equity(50), capital=10_000.0)
    def s(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
        a = adjusted(close)
        d = adjusted(close, dividends=True)
        return Orders(entry=where(a > ema(a, 5), 1.0, 0.0), exit=d < ema(d, 10),
                      stop=as_traded(rolling_min(adjusted(low), 5)))
    out = {}
    for seed in range(N_STRATEGIES):
        rng = np.random.default_rng(32_000 + seed)
        t = rows(60, rng)
        df = bars(t, rng)
        df["open"] = df["close"].shift(1).fillna(df["close"])
        acts = random_actions(t, rng, n=6, scale=40.0 if seed % 2 else 1.0)  # big dividends: W0218
        ev = table(acts)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", WeirWarning)
            res = s.backtest(df, actions=acts)
        back = _warned(w)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", WeirWarning)
            live = s.live(clock=lambda: 1e10)
            known = np.asarray(ev["known_at"], dtype=np.float64)
            order = np.argsort(known, kind="stable")
            slot = np.searchsorted(us_of(df.index), known[order], side="left")
            i, rows_out = 0, []
            for r in range(len(df)):
                while i < len(order) and slot[i] <= r:
                    j = int(order[i])
                    live.event("actions", known_at=int(known[j]), effective=ts(ev["effective"].iloc[j]),
                               split=float(ev["split"].iloc[j]), cash=float(ev["cash"].iloc[j]),
                               roll=float(ev["roll"].iloc[j]))
                    i += 1
                row = df.iloc[r]
                o = live.update(t=df.index[r], open=row["open"], high=row["high"], low=row["low"],
                                close=row["close"])
                rows_out.append([float(o[n]) for n in s.output_names])
        trades = res.trades.select_dtypes("number").to_numpy(dtype=np.float64)
        out[f"adj_strategy_{seed}"] = {"bars": _sha(res.bars[list(s.output_names)].to_numpy(dtype=np.float64)),
                                       "trades": _sha(trades), "warned": back, "live": _sha(rows_out),
                                       "live_warned": _warned(w)}
    return out


def digests() -> dict:
    import adjusted_compat
    out = {"p1_" + k: v for k, v in adjusted_compat.digests().items()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        out.update(_signal_digests())
        out.update(_panel_digests())
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        out.update(_strategy_digests())
    return out


if __name__ == "__main__":
    pd.set_option("mode.chained_assignment", None)
    json.dump(digests(), sys.stdout, indent=1, sort_keys=True, default=lambda v: None if v != v else v)
    print()
