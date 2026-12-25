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
LUC-142 (``c6e67e5``), regenerated only from main itself. It was recorded
again there once, when the first recording's data (``test_adjusted.bars``,
drawn with ``np.exp``) and programs (``logret``, a ``log``) turned out to
depend on the platform's libm: Windows gave other bits than Linux for the
same seeds, so the adjusting programs' digests failed there. The data and
programs below use only integer draws, ``*``, ``/`` and rounding::

    git worktree add /tmp/before c6e67e5
    cp tests/adjusted_rust_compat.py /tmp/before/tests/
    cd /tmp/before && python scripts/build_engine.py && python tests/adjusted_rust_compat.py > adjusted_rust_compat.json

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


# --- data and programs whose bits don't depend on the platform ------------------------------------------------------
# The digests are compared across platforms, so nothing here may go through libm: `test_adjusted.bars` draws prices
# with `np.exp` (and normals, whose tails numpy draws with `log`), whose last bit differs between Windows and
# Linux, and its menu's `logret` takes a `log` in the engines. These prices take whole-numbered steps on a 1/64 grid
# (integer draws, `*` and rounding only), and the programs leave `logret` out.
def bars(t, rng, scale=1.0):
    n = len(t)
    steps = rng.integers(-60, 61, n).astype(np.float64) / 1024.0  # up to about 6% a row, exact
    close = np.empty(n)
    c = 20.0 * scale
    for i in range(n):
        c = max(np.round(c * (1.0 + steps[i]) * 64.0) / 64.0, 1.0 / 64.0)
        close[i] = c
    high = np.round(close * (1.0 + rng.integers(0, 21, n) / 1024.0) * 64.0) / 64.0
    low = np.round(close * (1.0 - rng.integers(0, 21, n) / 1024.0) * 64.0) / 64.0
    volume = rng.integers(1_000, 100_000, n).astype(np.float64)
    from test_adjusted import ts
    return pd.DataFrame({"close": close, "high": high, "low": low, "volume": volume},
                        index=pd.DatetimeIndex([ts(u) for u in t], name="t"))


def program(seed):
    """``test_adjusted.program`` without `logret` (a `log`)."""
    from weir import Price, Time, Volume, adjusted, signal
    from test_adjusted import MENU, menu
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 6))
    names = [k for k in MENU if k != "logret"]
    pick = sorted(rng.choice(names, size=int(rng.integers(2, 5)), replace=False).tolist())

    def body(t: Time, close: Price, high: Price, low: Price, volume: Volume) -> dict:
        m = menu(close, high, low, volume, adjusted(close), n)
        return {k: m[k][0] for k in pick}

    body.__name__ = f"adj{seed}"
    return signal(body)


def panel(seed, n_inst=3):
    """``test_adjusted.panel`` on these prices."""
    from test_adjusted import random_actions, rows, us_of
    rng = np.random.default_rng(seed)
    names = [f"S{i}" for i in range(n_inst)]
    frames = []
    for name in names:
        t = rows(int(rng.integers(15, 40)), rng, gap_p=0.3)
        df = bars(t, rng)
        df.index = pd.MultiIndex.from_arrays([df.index, [name] * len(df)], names=["t", "instrument"])
        frames.append(df)
    long = pd.concat(frames).sort_index()
    t_all = np.unique(us_of(long.index.get_level_values(0)))
    acts = random_actions(t_all, rng, n=int(rng.integers(2, 10)), instruments=names)
    return long, names, acts


def _signal_digests() -> dict:
    from test_adjusted import drive, random_actions, rows, table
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
    out = {}
    for seed in range(N_PANELS):
        long, _, acts = panel(31_000 + seed)
        sig = program(seed)
        out[f"adj_panel_{seed}"] = _sha(sig.backtest(long, actions=acts).to_numpy(dtype=np.float64))
    return out


def _strategy_digests() -> dict:
    from weir import Orders, Price, Time, adjusted, as_traded, ema, rolling_min, strategy, where
    from test_adjusted import random_actions, rows, table, ts, us_of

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
