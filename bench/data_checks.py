"""Data checks benchmark (design 0028, §5 and §7): what the checks cost.

    python scripts/build_engine.py
    python bench/data_checks.py                 # 50,000 x 200 at 15% present (about 1.5M rows), Rust engine
    python bench/data_checks.py --T 5000        # a quick run
    python bench/data_checks.py --write         # also refresh the table in bench/results.md

The panel is ``bench/panel_memory.py``'s ``make_panel(T, N, 0.15)``: 15-minute
OHLC with listings and delistings staggered, plus a ``volume`` column with 1%
of its bars at zero, so W0934 has fills to find. It times, best of ``--repeat``:

- loading (``panel.grid(panel.from_long(df, {}))``) and a signal backtest,
  which run no check (D1);
- the bar checks (W0931-W0933: the fused gate and the exact pass) on the
  panel, and on the same panel with 10% of the bars missing their low, where
  every one of them is a false candidate the exact pass clears (§3.2);
- W0934 on a strategy's bars, with the 1% of dry bars and with none;
- a strategy backtest and a portfolio backtest, with the time the backtest's
  own thread spends in the checks during that same run (starting them,
  waiting for their thread, W0934): what a backtest pays, against the
  design's budget of 1% (D10). The checks' thread runs beside the engine,
  which releases the GIL. Running the backtest with and without the checks
  and subtracting doesn't work: two runs of a 1-second backtest differ by
  more than 1% from noise alone;
- ``weir.check_data`` on the panel (the load, W0901 and the bar checks);
- one instrument: ``--rows`` 1-minute bars (2,000,000 by default), the bar
  checks alone (W0930 on the index and W0931-W0933, as their thread runs
  them), the strategy's backtest, and the time its thread spends in the
  checks, on data with 1% of the bars dry and on data with none.
"""

import argparse
import math
import os
import sys
import time
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

from panel_memory import build, make_panel  # noqa: E402

RESULTS = os.path.join(HERE, "results.md")
HEADING = "## Data checks (design 0028, phase 1)"


def best(fn, repeat: int) -> float:
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


class _Timed:
    """Wraps what a backtest calls of ``checks``, adding up the time its own thread spends there: starting the
    checks, waiting for their thread (``join``), and W0934. The checks' thread runs beside the engine, so the
    rest of its time is hidden behind the engine's (outer calls only: W0934 waits inside itself)."""

    def __init__(self, checks):
        self.targets = [(checks.DataChecks, "__init__"), (checks.DataChecks, "join"), (checks, "strategy_fills"),
                        (checks, "portfolio_fills")]
        self.seconds, self.depth = 0.0, 0

    def __enter__(self):
        self.patches = [mock.patch.object(owner, n, self._wrap(getattr(owner, n))) for owner, n in self.targets]
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in self.patches:
            p.stop()

    def _wrap(self, fn):
        def timed(*args, **kw):
            if self.depth:
                return fn(*args, **kw)
            self.depth += 1
            t0 = time.perf_counter()
            try:
                return fn(*args, **kw)
            finally:
                self.seconds += time.perf_counter() - t0
                self.depth -= 1
        return timed


def run(T: int, N: int, density: float, repeat: int, engine: str, rows_single: int) -> list:
    import warnings

    import weir
    from weir import checks, panel

    warnings.simplefilter("ignore")
    df = make_panel(T, N, density)
    rng = np.random.default_rng(1)
    vol = rng.lognormal(8, 1, len(df))
    vol[rng.random(len(df)) < 0.01] = 0.0
    df["volume"] = vol
    no_low = df.copy()
    no_low.loc[rng.random(len(df)) < 0.10, "low"] = np.nan
    R = len(df)

    long = panel.from_long(df, {})
    g = panel.grid(long)
    where = checks.Where.of_panel(long, g)
    names = list(checks.OHLC)
    strat, port, sig = build("strategy", N), build("portfolio", N), build("signal", N)
    res = strat.backtest(df, engine=engine)
    dc = checks.DataChecks(long.src, names, where)
    long_nl = panel.from_long(no_low, {})
    where_nl = checks.Where.of_panel(long_nl, panel.grid(long_nl))
    cand = int(checks.candidates({k: np.asarray(long_nl.src[k], dtype=float) for k in names}).sum())

    rows = []

    def add(what, seconds, note=""):
        rows.append((what, seconds, note))
        print(f"{what:<58} {seconds * 1e3:9.1f} ms  {note}", flush=True)

    print(f"panel: {R:,} rows, {N} instruments, {T:,} timestamps; engine {engine}; best of {repeat}")
    add("load: panel.grid(panel.from_long(df, {}))", best(lambda: panel.grid(panel.from_long(df, {})), repeat))
    add("signal backtest (no check)", best(lambda: sig.backtest(df, engine=engine), repeat))
    add("bar checks W0931-W0933 (and reading `volume`)",
        best(lambda: checks.DataChecks(long.src, names, where).join(), repeat))
    add("bar checks, 10% of the bars missing their low",
        best(lambda: checks.DataChecks(long_nl.src, names, where_nl).join(), repeat), f"{cand:,} false candidates")
    col = lambda name: res.bars[name].to_numpy()  # noqa: E731
    fills = int(sum(np.count_nonzero(~np.isnan(col(c))) for c in ("entry_price", "exit_price", "exit2_price")))
    def fills_of(d):  # the dry rows (found on the checks' thread in a backtest), then W0934
        d.join()
        d._dry = checks._dry(d.volume)
        return checks.strategy_fills(col, d, None)

    add("W0934 on the strategy's bars, 1% of the bars dry", best(lambda: fills_of(dc), repeat), f"{fills:,} fills")
    wet = checks.DataChecks({**long.src, "volume": np.where(vol > 0, vol, 1.0)}, names, where)
    add("W0934 on the strategy's bars, none dry", best(lambda: fills_of(wet), repeat))
    for label, prog in (("strategy", strat), ("portfolio", port)):
        total, inside = math.inf, math.inf
        for _ in range(repeat):
            with _Timed(checks) as tm:
                t0 = time.perf_counter()
                prog.backtest(df, engine=engine)
                t = time.perf_counter() - t0
            if t < total:
                total, inside = t, tm.seconds
        add(f"{label} backtest", total)
        add(f"{label} backtest: its thread in the checks", inside, f"{100 * inside / total:.2f}% of the backtest")
    add("weir.check_data(df)", best(lambda: weir.check_data(df), repeat), f"{R:,} rows")
    single(rows_single, repeat, engine, add)
    return rows, R


def make_single(R: int, seed: int = 2):
    """One instrument: R 1-minute OHLC bars and a volume with 1% zeros."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 1e-4, R)))
    open_ = close * np.exp(rng.normal(0, 1e-4, R))
    vol = rng.lognormal(8, 1, R)
    vol[rng.random(R) < 0.01] = 0.0
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * 1.0001,
                         "low": np.minimum(open_, close) * 0.9999, "close": close, "volume": vol},
                        index=pd.date_range("2020-01-01", periods=R, freq="1min", tz="UTC"))


def single(R: int, repeat: int, engine: str, add) -> None:
    from weir import Orders, Price, checks, ema, strategy

    @strategy
    def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
        return Orders(entry=close > ema(close, 100) * 1.0005, exit=close < ema(close, 20))

    import pandas as pd

    def fresh(d):  # the same bars under a new index object: nothing the index caches is reused
        return d.set_axis(pd.DatetimeIndex(d.index.asi8.copy()).tz_localize("UTC"))

    df = make_single(R)
    print(f"one instrument: {R:,} rows")
    src = {k: df[k] for k in df.columns}
    alone = math.inf
    for _ in range(repeat):
        index = fresh(df).index
        t0 = time.perf_counter()
        checks.DataChecks.single(src, list(checks.OHLC), index, None, None).join()
        alone = min(alone, time.perf_counter() - t0)
    add("one instrument: the checks alone (their thread's work, a fresh index)", alone, f"{R:,} rows")
    clean = df.assign(volume=df["volume"].clip(lower=1.0))
    for label, frame in (("1% of the bars dry", df), ("none dry", clean)):
        total, inside = math.inf, math.inf
        for _ in range(repeat):
            data = fresh(frame)
            with _Timed(checks) as tm:
                t0 = time.perf_counter()
                trend.backtest(data, engine=engine)
                t = time.perf_counter() - t0
            if t < total:
                total, inside = t, tm.seconds
        add(f"one instrument, {label}: strategy backtest", total)
        add(f"one instrument, {label}: its thread in the checks", inside,
            f"{100 * inside / total:.2f}% of the backtest")


def write(rows, R, T, N, density, repeat, engine) -> None:
    with open(RESULTS) as f:
        text = f.read()
    table = [HEADING, "",
             f"`python bench/data_checks.py`: `make_panel({T:_}, {N}, {density})` ({R:,} rows), "
             f"15-minute OHLC with listings and delistings, plus a `volume` column with 1% zeros; {engine} "
             f"engine, best of {repeat}. A signal backtest and loading run no check (D1); a strategy or portfolio "
             "backtest runs the bar checks once on its layout and W0934 on its fills. The budget is 1% of a "
             "strategy backtest (D10). The time inside the checks is measured within the backtest's own run, "
             "because the run-to-run noise of a 1-second backtest is larger than 1%.", "",
             "| step | time | note |", "|---|---:|---|"]
    table += [f"| {w} | {s * 1e3:,.1f} ms | {n} |" for w, s, n in rows]
    block = "\n".join(table) + "\n"
    if HEADING in text:
        start = text.index(HEADING)
        end = text.find("\n## ", start + len(HEADING))
        text = text[:start] + block + (text[end + 1:] if end >= 0 else "")
    else:
        text = text.rstrip("\n") + "\n\n" + block
    with open(RESULTS, "w") as f:
        f.write(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=50_000)
    ap.add_argument("--N", type=int, default=200)
    ap.add_argument("--density", type=float, default=0.15)
    ap.add_argument("--rows", type=int, default=2_000_000, help="one instrument's 1-minute bars")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--engine", default=None)
    ap.add_argument("--write", action="store_true", help="refresh the table in bench/results.md")
    a = ap.parse_args()
    import weir
    engine = a.engine or weir.engine()
    rows, R = run(a.T, a.N, a.density, a.repeat, engine, a.rows)
    if a.write:
        write(rows, R, a.T, a.N, a.density, a.repeat, engine)


if __name__ == "__main__":
    main()
