"""Digests of programs without an operator of design 0024: saved text, IR
text, fingerprint and outputs, for its compatibility check
(``tests/test_cs_research.py``, ``Compatibility``): adding IR 28
(``cs_quantile``, ``cs_std``, ``cs_winsorize``, ``cs_bucket`` and ``cs_reg``)
and ``min_count=`` must leave every older program exactly as it was: its
version, its texts, its fingerprint and its output bits, on both engines.

``digests()`` uses only what existed before, so the same code runs on the old
and the new version. It covers the cross-sectional programs, which share the
kernels' code: random panel programs, every ``cs_*`` op with ``by=`` and
``among=``, and case study 2's kind of portfolio and a panel strategy built on
them. ``tests/operators_compat.py`` and its fixture hold the other programs.
``tests/fixtures/cs_research_compat.json`` holds the result on main before
design 0024:

    git checkout 9557bd8   # main before design 0024 (0.9.0)
    python scripts/build_engine.py && python tests/cs_research_compat.py > tests/fixtures/cs_research_compat.json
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
from operators_compat import _mat, _sha  # noqa: E402
from test_guarantees import TRANSCENDENTAL  # noqa: E402
from weir import (Category, Orders, Price, WeirWarning, Weights, cs_demean, cs_rank, cs_sum, cs_top, cs_zscore,  # noqa: E402
                  lag, portfolio, snapshot, strategy, where)

N_PROGRAMS = 80


@portfolio(capital=1.0, long_only=False, max_gross=2.0)
def quintiles(open: Price, close: Price, sector: Category) -> Weights:
    r = cs_rank(cs_demean(close / lag(close, 3), by=sector), pct=True)
    top, bottom = where(r > 0.8, 1.0, 0.0), where(r <= 0.2, 1.0, 0.0)
    return Weights(top / cs_sum(top) - bottom / cs_sum(bottom))


@strategy(sleeves=10, capital=1000.0)
def leaders(open: Price, high: Price, low: Price, close: Price, sector: Category) -> Orders:
    z = cs_zscore(close / lag(close, 2), by=sector)
    return Orders(entry=where(cs_top(z, 2) & (z > 0.5), 1.0, 0.0), exit=z < 0.0)


def bars() -> pd.DataFrame:
    """Prices made of whole numbers and divisions by powers of two, so no libm is involved."""
    rng = np.random.default_rng(24)
    T, N = 80, 10
    index = pd.MultiIndex.from_product([pd.date_range("2024-01-01", periods=T, tz="UTC"), [f"I{j}" for j in range(N)]])
    c = 1000 + rng.integers(-16, 17, (T, N)).cumsum(axis=0)
    o = c + rng.integers(-4, 5, (T, N))
    df = pd.DataFrame({"open": o.ravel() / 8, "high": (np.maximum(o, c) + 3).ravel() / 8,
                       "low": (np.minimum(o, c) - 3).ravel() / 8, "close": c.ravel() / 8,
                       "sector": np.tile(np.arange(N) % 3, T).astype(float)}, index=index)
    return df[(rng.random(len(df)) < 0.93) & ~((index.get_level_values(1) == "I4") & (np.arange(len(df)) > 500))]


def cases():
    import test_cross_section as tcs
    for seed in range(N_PROGRAMS):
        yield f"panel{seed}", tcs.random_panel_signal(seed), tcs.program_panel(seed)
    for (by, among), sig in tcs.SIGNALS.items():
        yield f"ops_by{int(by)}_among{int(among)}", sig, tcs.cs_panel(7)
    df = bars()
    yield "portfolio", quintiles, df[["open", "close", "sector"]]
    yield "strategy", leaders, df


def digests() -> dict:
    engines = ["python", "rust"] if weir.engine() == "rust" else ["python"]
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        for name, sig, data in cases():
            saved = "".join(line for line in sig.saved_ir().splitlines(True) if not line.startswith("writer "))
            d = {"saved": _sha(saved), "text": _sha(sig.ir.to_text()), "version": sig.saved_ir().split("\n", 1)[0],
                 "fingerprint": f"{snapshot.fingerprint(sig.program_text()):016x}"}
            if not any(n.op in TRANSCENDENTAL for n in sig.ir.walk()):  # their bits come from each platform's libm
                for engine in engines:
                    res = sig.backtest(data, engine=engine)
                    d[f"out_{engine}"] = _sha(_mat(getattr(res, "bars", res)))
            out[name] = d
    return out


if __name__ == "__main__":
    json.dump(digests(), sys.stdout, indent=1, sort_keys=True)
    print()
