"""Digests for design 0020 phase 4's compatibility check (tests/test_broker_dividends.py, ``Compatibility``).

Phase 4 pays cash dividends in the strategy broker and the portfolio broker, behind bit 4 of design 0022's flag word.
A program whose broker doesn't set the bit must not change. ``broker_splits_compat.py`` and the other fixtures hold
the programs without a flag bit of this design; these are the ones phase 4's code runs beside: strategies and
portfolios that rescale across splits (bit 1), on one instrument, with capacity, on a cent grid, with sleeves and
through ``actions=``, adjusting prices or not, each with its IR version, saved text, fingerprint, both engines'
outputs, trades, live outputs and live snapshot (with the splits memo).

``tests/fixtures/dividends_compat.json`` holds the result on main without phase 4 (``75d596f``, the main last merged
into it: the corrections before 0.9.0 moved some portfolios), generated there and never on this branch::

    git worktree add /tmp/before 75d596f
    cp tests/dividends_compat.py /tmp/before/tests/
    cd /tmp/before && python scripts/build_engine.py && python tests/dividends_compat.py > dividends_compat.json

The data are integer draws and go through no libm call, so the digests are the same bits on every platform.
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
from weir import Orders, Price, Ratio, WeirWarning  # noqa: E402

from two_exits_compat import _sha  # noqa: E402


def _engines():
    return ["python", "rust"] if weir.engine() == "rust" else ["python"]


def _program(prog) -> dict:
    saved = "".join(line for line in prog.saved_ir().splitlines(True) if not line.startswith("writer "))
    return {"version": saved.split("\n", 1)[0], "saved": _sha(saved), "text": _sha(prog.ir.to_text()),
            "fingerprint": f"{prog._program(None).fingerprint:016x}"}


def _numbers(df) -> str:
    return _sha(df.select_dtypes("number").to_numpy(dtype=np.float64) + 0.0)


def _single(s, df) -> dict:
    d = _program(s)
    names = [n for n, _ in s.inputs]
    for e in _engines():
        r = s.backtest(df, engine=e)
        live = s.live(engine=e)
        rows = [live.update(**{n: float(df[n].iloc[i]) for n in names}).values for i in range(len(df) // 2)]
        d[f"bars_{e}"], d[f"trades_{e}"] = _numbers(r.bars), _numbers(r.trades)
        d[f"live_{e}"] = _sha(np.array([[v[n] for n in s.output_names] for v in rows], dtype=np.float64))
        d[f"snapshot_{e}"] = _sha(_plain_nans(live.state_bytes()))
    return d


def _plain_nans(raw: bytes) -> str:
    """A snapshot's bytes, without the checksum and with every NaN's sign cleared: two platforms' NaNs differ there."""
    return raw[:-8].hex().replace("000000000000f8ff", "000000000000f87f")


def _pushed(s, df, acts, idx) -> dict:
    """A strategy given an actions table: its backtest, and live with each action pushed (the memo in the snapshot)."""
    d = _program(s)
    for e in _engines():
        r = s.backtest(df, actions=acts, engine=e)
        live = s.live(engine=e)
        for a in acts.itertuples():
            f = {"split": a.value} if a.kind == "split" else {"cash": a.value}
            live.event("actions", known_at=idx[0], effective=a.effective, **f)
        for i in range(len(df) // 2):
            live.update(t=idx[i], **{c: float(df[c].iloc[i]) for c in df.columns})
        d[f"bars_{e}"], d[f"trades_{e}"] = _numbers(r.bars), _numbers(r.trades)
        d[f"snapshot_{e}"] = _sha(_plain_nans(live.state_bytes()))
        d[f"log_{e}"] = _numbers(live.log)
    return d


def _table_case(seed):
    rng = np.random.default_rng(seed)
    n = 40
    idx = pd.date_range("2026-01-05", periods=n, freq="1D", tz="UTC")
    c = np.maximum(np.round((60.0 + np.cumsum(rng.integers(-64, 65, n) / 64.0)) * 64.0) / 64.0, 1.0)
    df = pd.DataFrame({"open": c, "high": c + 0.5, "low": c - 0.5, "close": c,
                       "go": np.where(rng.random(n) < 0.3, rng.choice([-1.0, 1.0], n), 0.0)}, index=idx)
    k = sorted(int(x) for x in rng.choice(np.arange(3, n), 4, replace=False))
    acts = pd.DataFrame({"effective": idx[k], "kind": ["split", "dividend", "split", "dividend"],
                         "value": [2.0, 0.5, 0.25, 0.25]})
    return df, acts, idx


def digests() -> dict:
    import splits_golden_program as g
    from test_broker_splits import pf_panel, pf_split, planted, random_case, random_pf

    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        for seed in range(12):
            s, df, rng = random_case(4_000 + seed)
            df = planted(df, int(rng.integers(2, len(df) - 2)), [2.0, 0.5, 4.0][seed % 3])
            out[f"single_{seed}"] = _single(s, df)
        out["golden"] = _single(g.strategy(), g.frame())
        for name, prog, df in (("golden_panel", g.panel_strategy(), g.panel_frame()),
                               ("golden_pf", g.pf, g.portfolio_frame())):
            out[name] = _program(prog)
            for e in _engines():
                r = prog.backtest(df, engine=e)
                out[name][f"bars_{e}"], out[name][f"trades_{e}"] = _numbers(r.bars), _numbers(r.trades)
        for seed in range(6):
            df, rng = pf_panel(4_100 + seed)
            df, pf = pf_split(df, rng), random_pf(seed, lots=seed % 2 == 0)
            out[f"pf_{seed}"] = _program(pf)
            for e in _engines():
                r = pf.backtest(df, engine=e)
                live = pf.live(universe=sorted(set(df.index.get_level_values(1))), engine=e)
                live.warmup(df)
                out[f"pf_{seed}"].update({f"bars_{e}": _numbers(r.bars), f"trades_{e}": _numbers(r.trades),
                                          f"snapshot_{e}": _sha(_plain_nans(live.state_bytes()))})
        for seed in range(6):
            df, acts, idx = _table_case(4_200 + seed)
            adjusts = seed % 2 == 1

            @weir.strategy(size=weir.units(100), splits=not adjusts, name=f"table_{seed}")
            def s(t: weir.Time, open: Price, high: Price, low: Price, close: Price, go: Ratio) -> Orders:
                if adjusts:
                    return Orders(entry=go, stop=weir.as_traded(weir.lag(weir.adjusted(close, dividends=True), 1)) * 0.9)
                return Orders(entry=go, stop=close * 0.9)
            out[f"table_{seed}"] = _pushed(s, df, acts, idx)
    return out


if __name__ == "__main__":
    json.dump(digests(), sys.stdout, indent=1, sort_keys=True)
    print()
