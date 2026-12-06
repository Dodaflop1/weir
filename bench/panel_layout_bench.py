"""Panel layout benchmark (LUC-71): the dense layout (``batch_panel``, a
timestamps x instruments grid) against the long layout (``batch_panel_long``,
the present cells only, LUC-57) at several presences, stage by stage.

    python scripts/build_engine.py
    python bench/panel_layout_bench.py            # rewrites the layout table in bench/results.md
    python bench/panel_layout_bench.py --quick    # smaller panels, prints only

The panel: N instruments over T business days, each listed over one span of
the history with 1% of its bars missing, the spans sized so that the panel
holds the target fraction of the T x N cells (100% is every cell). The
programs are the four of ``bench/panel_memory.py``: a plain signal, a
``cs_*`` signal, a ``@strategy(sleeves=N)`` and a ``@portfolio``.

Each backtest is ``program.backtest(df)``, from the long frame to the
result, with its stages timed by wrapping the functions it calls:

- **layout**: everything in Python before the engine call: the long table and
  the grid (``from_long``, ``grid``), the input arrays, and the layout itself
  (dense: ``lay_out`` per input, the presence mask and, for a ticked program,
  the long rows; long: ``to_engine``, which reorders rows only when they are
  not sorted by time);
- **FFI**: inside ``RustProgram.batch_panel*``, everything but the C call: the
  dtype and transposition copies of the arguments (dense: the lane-major
  columns and the mask; long: the ``t`` / ``lane`` indices) and the output;
- **engine**: the C call itself (``weir_panel_batch`` /
  ``weir_panel_batch_long``): the Rust layout, gathering, the node loop and
  scattering the outputs. On the Python engine, ``batch_panel*`` whole;
- **back**: the engine output to the long rows' order (dense: ``gather``;
  long: ``from_engine``);
- **result**: building the returned Series / ``PanelResult`` /
  ``PortfolioResult``.

The dense run is the backtest as it was before LUC-57: the same
``_run_panel`` with ``to_engine`` / ``batch_panel_long`` / ``from_engine``
replaced by ``lay_out`` / ``batch_panel`` / ``gather``. Both runs' outputs are
checked equal bit for bit before anything is timed. Timings are medians of
15 runs (3 on the Python engine), dense and long alternating so that drift in
the machine's speed hits both alike, single-threaded. Long / dense is the
median of the pairs' ratios.
"""

import os
import statistics
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import engine_py, engine_rust, panel  # noqa: E402
from panel_memory import CASES, build  # noqa: E402
from panel_bench import machine  # noqa: E402

PRESENCES = (1.0, 0.92, 0.50, 0.15)
STAGES = ("layout", "ffi", "engine", "back", "result")


def make_panel(N: int, T: int, presence: float, seed: int = 0) -> pd.DataFrame:
    """A long daily OHLC frame, timestamp-major, holding about ``presence`` of the T x N cells."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2010-01-04", periods=T, tz="UTC")
    holes = 0.0 if presence >= 1.0 else 0.01
    span = min(T, int(round(presence / (1 - holes) * T)))
    t_parts, i_parts = [], []
    for j in range(N):
        start = int(rng.integers(0, T - span + 1))
        keep = np.arange(start, start + span)
        if holes:
            keep = keep[rng.random(span) >= holes]
        t_parts.append(keep)
        i_parts.append(np.full(len(keep), j))
    t, i = np.concatenate(t_parts), np.concatenate(i_parts)
    order = np.lexsort((i, t))  # timestamp-major, as data usually comes
    t, i = t[order], i[order]
    R = len(t)
    close = np.round(100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, (T, N)), axis=0))[t, i], 2)
    open_ = np.round(close * np.exp(rng.normal(0, 0.002, R)), 2)
    high = np.maximum(open_, close) + np.round(np.abs(rng.normal(0, 0.1, R)), 2)
    low = np.minimum(open_, close) - np.round(np.abs(rng.normal(0, 0.1, R)), 2)
    names = np.array([f"S{j:04d}" for j in range(N)], dtype=object)
    index = pd.MultiIndex.from_arrays([days[t], names[i]], names=["date", "symbol"])
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=index)


# --- the two layouts, timed stage by stage ------------------------------------------------
class Timer:
    def __init__(self):
        self.t = dict.fromkeys(STAGES + ("batch", "run_panel", "total"), 0.0)

    def add(self, key, dt):
        self.t[key] += dt


def _timed(fn, timer, key):
    def wrapper(*a, **k):
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            timer.add(key, time.perf_counter() - t0)
    return wrapper


class Patch:
    """Context manager: set attributes, restore them on exit."""

    def __init__(self):
        self.saved = []

    def set(self, owner, name, value):
        self.saved.append((owner, name, owner.__dict__.get(name, _MISSING) if isinstance(owner, type) else
                           getattr(owner, name, _MISSING)))
        setattr(owner, name, value)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for owner, name, old in reversed(self.saved):
            if old is _MISSING:
                delattr(owner, name)
            else:
                setattr(owner, name, old)


_MISSING = object()


def run(prog, df, engine: str, layout: str):
    """One backtest with the given layout; returns (result, {stage: seconds})."""
    timer = Timer()
    program = prog._program(weir.compiler._engine(engine, prog.ir))
    rust = isinstance(program, engine_rust.RustProgram)
    with Patch() as p:
        if layout == "dense":
            def to_engine(g, arrays):
                grids = [panel.lay_out(g, a) for a in arrays]
                rows = g.rows if getattr(program, "_ticked", True) else None
                return grids, (g, rows), None, None

            def batch(columns, gr, _lane, N, T, cells):
                g, rows = gr
                return program.batch_panel(columns, g.presence, rows), g

            def back(out, cells):
                out, g = out
                return panel.gather(g, out)

            p.set(panel, "to_engine", _timed(to_engine, timer, "layout"))
            p.set(program, "batch_panel_long", _timed(batch, timer, "batch"))
            p.set(panel, "from_engine", _timed(back, timer, "back"))
            c_name = "weir_panel_batch"
        else:
            p.set(panel, "to_engine", _timed(panel.to_engine, timer, "layout"))
            p.set(program, "batch_panel_long", _timed(program.batch_panel_long, timer, "batch"))
            p.set(panel, "from_engine", _timed(panel.from_engine, timer, "back"))
            c_name = "weir_panel_batch_long"
        if rust:
            p.set(program._lib, c_name, _timed(getattr(program._lib, c_name), timer, "engine"))
        p.set(prog, "_run_panel", _timed(prog._run_panel, timer, "run_panel"))
        t0 = time.perf_counter()
        res = prog.backtest(df, engine=engine)
        timer.add("total", time.perf_counter() - t0)
    t = timer.t
    batch = t.pop("batch", 0.0)
    if rust:
        t["ffi"] = batch - t["engine"]
    else:
        t["engine"], t["ffi"] = batch, 0.0
    # layout: everything in _run_panel before and around the engine call, but the call and `back`
    t["layout"] = t["run_panel"] - batch - t["back"]
    t["result"] = t["total"] - t["run_panel"]
    return res, t


def frame_of(res) -> pd.DataFrame:
    if isinstance(res, pd.Series):
        return res.to_frame()
    if isinstance(res, pd.DataFrame):
        return res
    return res.bars


def same_bits(a, b) -> bool:
    fa, fb = frame_of(a), frame_of(b)
    if list(fa.columns) != list(fb.columns) or not fa.index.equals(fb.index):
        return False
    for c in fa.columns:
        x, y = fa[c].to_numpy(), fb[c].to_numpy()
        if x.dtype.kind == "f" and y.dtype.kind == "f":
            if not np.array_equal(x.view(np.uint64), y.view(np.uint64)):
                return False
        elif not np.array_equal(x, y):
            return False
    return True


def measure(case, df, engine, repeat):
    prog = build(case, len(df.index.levels[1]))
    a, _ = run(prog, df, engine, "dense")
    b, _ = run(prog, df, engine, "long")
    assert same_bits(a, b), f"{case} on {engine}: dense and long differ"
    # dense and long alternate, so that drift in the machine's speed hits both alike
    runs = {"dense": [], "long": []}
    for _ in range(repeat):
        for layout in ("dense", "long"):
            runs[layout].append(run(prog, df, engine, layout)[1])
    out = {layout: {k: statistics.median(r[k] for r in rs) for k in rs[0]} for layout, rs in runs.items()}
    out["ratio"] = statistics.median(b["total"] / a["total"] for a, b in zip(runs["dense"], runs["long"]))
    return out


def fmt(t):
    return f"{t * 1e3:,.0f}" if t >= 0.1 else f"{t * 1e3:.1f}"


def main():
    args = sys.argv[1:]
    quick = "--quick" in args or "--print" in args  # --print: full sizes, prints only
    warnings.simplefilter("ignore")
    assert weir.engine() == "rust", "build the engine first: python scripts/build_engine.py"
    sizes = {"rust": (500, 2520, 15), "python": (50, 250, 3)}
    if "--quick" in args:
        sizes = {"rust": (200, 1000, 3), "python": (20, 100, 1)}
    if "--rust-only" in args:
        del sizes["python"]
    rows = []
    for engine, (N, T, repeat) in sizes.items():
        for presence in PRESENCES:
            df = make_panel(N, T, presence)
            actual = len(df) / (N * T)
            for case in CASES:
                m = measure(case, df, engine, repeat)
                d, lg = m["dense"], m["long"]
                rows.append((engine, N, T, actual, case, d, lg, m["ratio"]))
                print(f"{engine:6} {N}x{T} {actual:5.1%} {case:10} dense {fmt(d['total']):>7} ms "
                      f"long {fmt(lg['total']):>7} ms ({m['ratio']:.2f}x)  "
                      + "  ".join(f"{s} {fmt(d[s])}/{fmt(lg[s])}" for s in STAGES), flush=True)
    lines = [
        "<!-- generated by bench/panel_layout_bench.py: everything between these markers is rewritten -->",
        "",
        f"Machine: {machine()}.",
        "",
        "Milliseconds, medians of runs alternating dense and long; long / dense is the median of the "
        "pairs' ratios. Each stage cell is dense / long.",
        "",
        "| Engine | Panel | Present | Program | Dense | Long | Long / dense "
        "| Layout (Python) | FFI copies | Engine call | Back to long rows | Result |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for engine, N, T, actual, case, d, lg, ratio in rows:
        stage = " | ".join(f"{fmt(d[s])} / {fmt(lg[s])}" for s in STAGES)
        lines.append(f"| {engine} | {N} × {T:,} | {actual:.0%} | {case} | {fmt(d['total'])} | {fmt(lg['total'])} "
                     f"| {ratio:.2f} | {stage} |")
    lines += ["", "<!-- end generated -->"]
    if quick:
        print("\n".join(lines))
        return
    path = os.path.join(HERE, "results.md")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    start = "<!-- generated by bench/panel_layout_bench.py"
    block = "\n".join(lines)
    if start in text:
        head, rest = text.split(start, 1)
        tail = rest.split("<!-- end generated -->", 1)[1]
        text = head + block + tail
    else:
        text = text.rstrip("\n") + "\n\n## Panel layouts: dense against long (LUC-71)\n\n" + block + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"rewrote the layout table in {path}")


if __name__ == "__main__":
    main()
