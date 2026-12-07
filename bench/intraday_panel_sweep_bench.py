"""Design 0017 §5.2's fifth row (phase 5): 100 settings x 208 coins x 15-minute bars, case study 3b's panel.

    python bench/intraday_panel_sweep_bench.py             # every configuration, one process each; prints the table
    python bench/intraday_panel_sweep_bench.py --one 4      # one configuration: 4 workers, with the output selection
    python bench/intraday_panel_sweep_bench.py --one 1 --no-selection --settings 10
    python bench/intraday_panel_sweep_bench.py --synthetic  # a random panel of the same shape, if the data isn't there
    python bench/intraday_panel_sweep_bench.py --stages     # one setting, stage by stage, with and without the selection

Unix only (Linux, macOS): it measures memory with `resource` and `--stages` reads /proc (Linux).

The panel is case study 3b's (case-studies/crypto-intraday: python fetch_data.py first): 7.5 million 15-minute
bars of the 208 coins that were ever among the 20 largest Binance coins, on a grid of about 240,000 timestamps,
15% present. `--synthetic` builds a random panel of the same shape instead (the same coins, timestamps and
presence, random-walk prices), for a machine without the data.

The sweep is the study's UT Bot (long-only, one sleeve per coin, `sweeps.UtBot`) over a random search of its key
value (0.5 to 4.0) and ATR period (5 to 30), 100 settings (seed 1), as phase 2's bench does for its rows. Each
configuration runs in a process of its own, so each peak is its own: the parent's resident set (ru_maxrss) and
the largest worker's (RUSAGE_CHILDREN). Forked workers share the parent's pages (the data and its layout)
copy-on-write, so their sum overstates the machine's peak. `--no-selection` runs the sweep without the output
selection (every output stored, as phase 2 did), for comparison.

`--stages` runs the published setting once with the output selection and once without, each in a fresh
process, and reports the resident set (VmRSS) after loading the panel and after laying it out, then the peak
(ru_maxrss) above the layout during the engine call and during the run and reduction, the stored outputs' size,
and the engine's working set: that peak minus the stored outputs.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
import warnings
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CASE = os.path.join(HERE, "..", "case-studies", "crypto-intraday")
sys.path.insert(0, CASE)

import sweeps  # noqa: E402  (case study 3b's factories; puts ../python on the path)
import weir  # noqa: E402
from weir.research import integers, random_settings, uniform  # noqa: E402

S = sys.modules["weir.sweep"]


def _maxrss_mb(who) -> float:
    r = resource.getrusage(who).ru_maxrss
    return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024


def synthetic_panel(seed=0, n=208, T=239_464, present=0.15) -> pd.DataFrame:
    """A panel shaped like case study 3b's: n coins on T 15-minute timestamps, about `present` of the cells
    filled, each coin over one to three episodes (warm-up, member months, a tail) with gaps between them."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2019-12-03", periods=T, freq="15min", tz="UTC")
    per_coin = np.maximum(3_000, rng.lognormal(np.log(present * T) - 0.5, 1.0, n)).astype(int)
    per_coin = np.minimum(T, (per_coin * present * T * n / per_coin.sum()).astype(int))
    parts = []
    for j in range(n):
        k = int(rng.integers(1, 4))
        lengths = np.maximum(500, rng.dirichlet(np.ones(k)) * per_coin[j]).astype(int)
        start = int(rng.integers(0, max(1, T - lengths.sum())))
        rows = []
        for m in lengths:
            m = min(m, T - start)
            rows.append(np.arange(start, start + m))
            start += m + int(rng.integers(500, 5_000))
            if start >= T:
                break
        r = np.concatenate(rows)
        c = 10.0 * np.exp(np.cumsum(rng.normal(0, 0.006, len(r))))
        o = c * np.exp(rng.normal(0, 0.002, len(r)))
        wick = np.exp(np.abs(rng.normal(0, 0.003, (2, len(r)))))
        member = np.zeros(len(r))
        member[len(r) // 5:] = 1.0  # the warm-up first
        seg_exit = np.zeros(len(r))
        ends = np.flatnonzero(np.diff(r) > 1)
        seg_exit[np.maximum(ends - 1, 0)] = 1.0  # the next-to-last bar before a hole
        idx = pd.MultiIndex.from_arrays([times[r], [f"C{j:03d}USDT"] * len(r)], names=["open_time", "instrument"])
        parts.append(pd.DataFrame({"open": o, "high": np.maximum(o, c) * wick[0], "low": np.minimum(o, c) / wick[1],
                                   "close": c, "member": member, "seg_exit": seg_exit}, index=idx))
    return pd.concat(parts).sort_index(level=0, sort_remaining=False)


def load(synthetic: bool) -> tuple[pd.DataFrame, str]:
    path = os.path.join(sweeps.study.intraday.DATA, "panel_15m.pkl")
    if not synthetic and os.path.exists(path):
        return sweeps.study.load_panel(), "case study 3b's panel"
    return synthetic_panel(), "a synthetic panel of case study 3b's shape"


def one(workers: int, selection: bool, n_settings: int, synthetic: bool) -> dict:
    long, what = load(synthetic)
    n = long.index.get_level_values(1).nunique()
    T = long.index.get_level_values(0).nunique()
    base = _maxrss_mb(resource.RUSAGE_SELF)
    grid = random_settings({"key": uniform(0.5, 4.0), "atr_period": integers(5, 30)}, n=n_settings, seed=1)
    patch = mock.patch.object(S, "_outputs", lambda prog, layout: None) if not selection else mock.MagicMock()
    t0 = time.perf_counter()
    with patch, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sw = weir.sweep(sweeps.UtBot(n), long, settings=grid, periods=365, freq="D", workers=workers, keep=20)
    wall = time.perf_counter() - t0
    out = {"data": what, "rows": len(long), "coins": n, "timestamps": T, "present": len(long) / (n * T),
           "workers": workers, "selection": selection, "settings": n_settings,
           "ran": int(sw.table["error"].isna().sum()), "wall": wall, "per_setting_ms": wall / n_settings * 1000,
           "base_mb": base, "parent_mb": _maxrss_mb(resource.RUSAGE_SELF),
           "child_mb": _maxrss_mb(resource.RUSAGE_CHILDREN), "returns_mb": sw.returns.to_numpy().nbytes / 2**20,
           "best_sharpe": float(sw.table["sharpe"].astype(float).max())}
    return out


def _rss_mb() -> float:
    with open("/proc/self/status") as f:  # Linux
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024
    return float("nan")


def stages(selection: bool, synthetic: bool) -> dict:
    """One setting (the published one) stage by stage; run in a fresh process."""
    from weir.compiler import _engine
    long, what = load(synthetic)
    n = long.index.get_level_values(1).nunique()
    out = {"data": what, "selection": selection, "panel_mb": _rss_mb()}
    prog = sweeps.UtBot(n)()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        layout = prog._prepare(long)
    out["layout_mb"] = _rss_mb() - out["panel_mb"]
    eng = _engine(None, prog.ir)
    program = prog._program(eng)
    sel = S._outputs(prog, layout) if selection else None
    t, lane, cells = layout.engine
    T, N = layout.g.shape
    before = _rss_mb()
    t0 = time.perf_counter()
    raw = program.batch_panel_long(layout.arrays, t, lane, N, T, cells, outputs=sel)
    out["engine_s"] = time.perf_counter() - t0
    out["engine_peak_mb"] = _maxrss_mb(resource.RUSAGE_SELF) - before
    out["stored_mb"] = raw.nbytes / 2**20
    out["working_set_mb"] = out["engine_peak_mb"] - out["stored_mb"]
    out["stored"], out["outputs"] = raw.shape[0], len(prog.ir.outputs)
    del raw
    t0 = time.perf_counter()
    res = prog._run(layout, eng, outputs=sel)
    S.reduce_outputs(prog, layout, res, periods=365, freq="D", outputs=sel)
    out["run_and_reduce_s"] = time.perf_counter() - t0
    out["run_peak_mb"] = _maxrss_mb(resource.RUSAGE_SELF) - before
    return out


CONFIGS = [(1, True, 100), (4, True, 100), (1, False, 10), (4, False, 20)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", type=int, default=None, metavar="WORKERS", help="run one configuration in this process")
    ap.add_argument("--no-selection", action="store_true")
    ap.add_argument("--settings", type=int, default=100)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--stages", action="store_true", help="one setting, stage by stage")
    ap.add_argument("--stage-run", choices=["sel", "all"], default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    assert weir.engine() == "rust", "build the engine first: python scripts/build_engine.py"
    if a.stage_run:
        print(json.dumps(stages(a.stage_run == "sel", a.synthetic)))
        return
    if a.stages:
        for mode in ("sel", "all"):
            cmd = [sys.executable, __file__, "--stage-run", mode] + (["--synthetic"] if a.synthetic else [])
            p = subprocess.run(cmd, capture_output=True, text=True, check=True)
            r = json.loads(p.stdout.strip().splitlines()[-1])
            label = "with the output selection" if r["selection"] else "every output stored"
            print(f"{label} ({r['stored']} of {r['outputs']} outputs): panel {r['panel_mb']:,.0f} MB, layout "
                  f"+{r['layout_mb']:,.0f} MB; engine call {r['engine_s']:.1f} s, peak +{r['engine_peak_mb']:,.0f} MB "
                  f"above the layout, of which stored outputs {r['stored_mb']:,.0f} MB and the engine's working set "
                  f"{r['working_set_mb']:,.0f} MB; run and reduction {r['run_and_reduce_s']:.1f} s, peak "
                  f"+{r['run_peak_mb']:,.0f} MB", flush=True)
        return
    if a.one is not None:
        print(json.dumps(one(a.one, not a.no_selection, a.settings, a.synthetic)))
        return
    rows = []
    for workers, selection, n in CONFIGS:
        cmd = [sys.executable, __file__, "--one", str(workers), "--settings", str(n)]
        cmd += ([] if selection else ["--no-selection"]) + (["--synthetic"] if a.synthetic else [])
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            print(f"{workers} workers, selection {selection}: failed ({p.returncode})\n{p.stderr[-2000:]}")
            continue
        r = json.loads(p.stdout.strip().splitlines()[-1])
        rows.append(r)
        print(f"{r['settings']} settings, {workers} workers, {'with' if selection else 'without'} the output "
              f"selection: {r['wall']:.0f} s ({r['per_setting_ms'] / 1000:.2f} s per setting); parent "
              f"{r['parent_mb']:,.0f} MB (data loaded: {r['base_mb']:,.0f} MB), largest worker {r['child_mb']:,.0f} MB",
              flush=True)
    if rows:
        r = rows[0]
        print(f"data: {r['data']}: {r['rows']:,} rows, {r['coins']} coins x {r['timestamps']:,} timestamps, "
              f"{r['present']:.1%} present")


if __name__ == "__main__":
    main()
