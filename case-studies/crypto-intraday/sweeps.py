"""Parameter sweeps of this study's strategies (design 0017, phase 5): how good is the best nearby setting, once the
search is counted?

    python sweeps.py              # needs fetch_data.py's panel; prints the report and writes sweep_results.txt
    python sweeps.py --workers 2  # fewer worker processes for UT Bot (ATR Trend runs on 2; see ATR_WORKERS)

study.py runs the two strategies at their published settings. Here each runs over a grid around them, with
`weir.sweep` on the whole 208-coin 15-minute panel (one panel backtest per setting, on the present bars only,
with the engine storing only the columns the sweep's reduction reads), and the overfitting statistics of design
0017 are reported: the deflated Sharpe ratio (DSR) and `dsr_eff`, the effective number of trials N_eff, the
max-statistic p-value, the probability of backtest overfitting (PBO) and an anchored walk-forward.

The grids, fixed before the first run (design 0017, §7.3: the search itself must not be tuned to the result):

- **UT Bot (long-only on the panel, no costs as published):** key value 0.5 to 4.0 by 0.25 x ATR period 5 to
  30: 15 x 26 = 390 settings, as §7.3 sets for the BTC audit. The published setting is key 1, period 10.
- **ATR Trend + MA (0.04% commission as published):** EMA length 50 to 200 by 25 x ATR band 2.0 to 4.0 by 0.5
  x ATR length 7 and 14: 7 x 5 x 2 = 70 settings. The published setting is EMA 100, band 3, ATR 7. §7.3's
  grid takes ATR lengths 5 to 14 (350 settings); here only two, because every setting's stop and target
  percentiles are a Python loop over the 7.5 million bars (about 10 s), run twice per setting (the sweep's
  parent compiles each setting to find duplicates, and a worker compiles it again to run it).

Everything else is study.py's: entries only in a member month, exits always, one $10,000 sleeve per coin, daily
equity over 365 days. Walk-forward is anchored, with one year of training and quarterly tests, the setting with
the best training Sharpe picked among those with at least 10 trades closed in the window, and no switching cost:
the published numbers were run before design 0017's phase 3, whose walk-forward charges switching costs from
the picks' holdings by default, so this script passes `switch_cost=None` to keep them. Phase 3's best-vs-best
random-entry control is not run.

The signals restate strategies.py's and ut_bot.py's with their constants as parameters: at the published
setting, each program is the study's own, text for text (checked when the script starts). Like those files,
this one restates TradingView scripts published under the Mozilla Public License 2.0, so it is MPL-2.0
(https://mozilla.org/MPL/2.0/).
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import sys
import time
import warnings

import numpy as np

try:
    import resource  # Unix only: the peak-memory line is left out on Windows
except ImportError:
    resource = None

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name: str, path: str):
    """Import a module by path, once: the case studies share file names (study.py)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


study = _load("crypto_intraday_study", os.path.join(HERE, "study.py"))  # puts ../tradingview-strategies on the path

import weir  # noqa: E402
from strategies import NAN, percentile, rma, true_range  # noqa: E402
from weir import (Costs, Orders, Price, Ratio, ffill, fillna, from_entry, lag, maximum, minimum,  # noqa: E402
                  percent_of_equity, scan, signal, strategy, where, ema)

UT_GRID = {"key": [0.5 + 0.25 * i for i in range(15)], "atr_period": list(range(5, 31))}
UT_PUBLISHED = {"key": 1.0, "atr_period": 10}
ATR_GRID = {"ema_len": list(range(50, 201, 25)), "band": [2.0, 2.5, 3.0, 3.5, 4.0], "atr_len": [7, 14]}
ATR_PUBLISHED = {"ema_len": 100, "band": 3.0, "atr_len": 7}
TRAIN, TEST, MIN_TRADES = "365D", "90D", 10
WORKERS = 4      # UT Bot's sweep: each worker holds the shared layout (0.2 GB) and one setting's run (2.3 GB)
ATR_WORKERS = 2  # ATR Trend's settings each have their own columns, hence their own layout, and a worker keeps up
                 # to 4 layouts: 2 workers stay within 16 GB of memory


# =============================================================================
# The signals, with their constants as parameters
# =============================================================================
def ut_bot_signal(key=1.0, atr_period=10):
    """ut_bot.ut_bot with its key value and ATR period as parameters."""
    @signal
    def ut_bot(high: Price, low: Price, close: Price) -> Ratio:
        loss = key * rma(true_range(high, low, close), atr_period)
        prev_close = lag(close, 1)

        def trail(stop):
            up = (close > stop) & (prev_close > stop)
            down = (close < stop) & (prev_close < stop)
            return where(up, maximum(stop, close - loss),
                         where(down, minimum(stop, close + loss),
                               where(close > stop, close - loss, close + loss)))

        stop = scan(0.0, trail, unit=Price)
        prev_stop = lag(stop, 1)
        buy = (close > stop) & (prev_close <= prev_stop)
        sell = (close < stop) & (prev_close >= prev_stop)
        return fillna(where(buy, 1.0, where(sell, -1.0, 0.0)), 0.0)

    return ut_bot


def atr_trend_signal(ema_len=100, band=3.0, atr_len=7):
    """strategies.atr_trend with its EMA length, ATR band and ATR length as parameters."""
    @signal
    def atr_trend(high: Price, low: Price, close: Price) -> Ratio:
        ma = lag(ema(close, ema_len), 1)
        atr = lag(rma(true_range(high, low, close), atr_len), 1)
        upper, lower = ma + band * atr, ma - band * atr
        up_raw, dn_raw = high > upper, low < lower
        up_ok = up_raw & lag(up_raw, 1) & ~lag(up_raw, 2)
        dn_ok = dn_raw & lag(dn_raw, 1) & ~lag(dn_raw, 2)
        event = where(dn_ok, -1.0, where(up_ok, 1.0, NAN))
        return fillna(ffill(event), 0.0)

    return atr_trend


def targets_from_trend(trend, h, l, cl):
    """strategies.trend_targets's loop, on a given trend: the 70th percentiles of the favourable and adverse
    excursions of the last 500 trends, as known at each bar."""
    n = len(cl)
    mfe_arr, mae_arr = [], []
    start = hi_p = lo_p = mfe = mae = NAN
    tbars = 0
    tp_pct, sl_pct = np.full(n, NAN), np.full(n, NAN)
    tp_now = sl_now = NAN
    for i in range(n):
        t, tp = trend[i], (trend[i - 1] if i else 0.0)
        if (tp == 1 and t != 1) or (tp == -1 and t != -1):
            if start == start:
                if mfe / start > 0:
                    mfe_arr.append(mfe / start * 100)
                if mae / start > 0:
                    mae_arr.append(mae / start * 100)
                mfe_arr, mae_arr = mfe_arr[-500:], mae_arr[-500:]
                tp_now, sl_now = percentile(sorted(mfe_arr), 0.7), percentile(sorted(mae_arr), 0.7)
        if (t == 1 and tp != 1) or (t == -1 and tp != -1):
            start = hi_p = lo_p = cl[i]
            mfe = mae = 0.0
            tbars = 0
        tbars = tbars + 1 if t in (1.0, -1.0) else 0
        if tbars > 1:
            hi_p, lo_p = max(hi_p, h[i]), min(lo_p, l[i])
            if t == 1:
                mfe, mae = hi_p - start, start - lo_p
            elif t == -1:
                mfe, mae = start - lo_p, hi_p - start
        tp_pct[i], sl_pct[i] = tp_now, sl_now
    return tp_pct, sl_pct


def atr_levels(long, sig) -> dict:
    """study's add_atr_levels for a given trend signal: each coin's percentages from its own bars only."""
    tp, sl = np.full(len(long), NAN), np.full(len(long), NAN)
    for _, pos in long.groupby(level="instrument", sort=False).indices.items():
        sub = long.iloc[pos]
        h, l, cl = (sub[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
        trend = sig.backtest(high=h, low=l, close=cl)
        tp[pos], sl[pos] = targets_from_trend(trend, h, l, cl)
    return {"tp_pct": tp, "sl_pct": sl}


# =============================================================================
# The factories (design 0017, D1): a setting's arguments -> the strategy it would be deployed as
# =============================================================================
class UtBot:
    """UT Bot, long-only on the panel (study.ut_bot_panel), for `n` coins."""

    def __init__(self, n, comm_pct=0.0):
        self.n, self.comm_pct = n, comm_pct

    def __call__(self, key=1.0, atr_period=10):
        sig = ut_bot_signal(key, atr_period)

        @strategy(size=percent_of_equity(100), costs=Costs(commission_pct=self.comm_pct), **study._account(self.n))
        def ut_bot_15m(open: Price, high: Price, low: Price, close: Price, member: Ratio, seg_exit: Ratio) -> Orders:
            s = sig(high, low, close)
            return Orders(entry=where((s > 0.0) & (member > 0.5), 1.0, 0.0), exit=(s < 0.0) | (seg_exit > 0.5))

        return ut_bot_15m


class AtrTrend:
    """ATR Trend + MA (study.atr_trend_panel), for `n` coins on `long`: returns (strategy, its own stop and target
    percentage columns), design 0017's per-setting inputs."""

    def __init__(self, n, long, comm_pct=0.04):
        self.n, self.long, self.comm_pct = n, long, comm_pct

    def program(self, ema_len=100, band=3.0, atr_len=7):
        sig = atr_trend_signal(ema_len, band, atr_len)

        @strategy(size=percent_of_equity(10), costs=Costs(commission_pct=self.comm_pct), **study._account(self.n))
        def atr_trend_15m(open: Price, high: Price, low: Price, close: Price, member: Ratio, seg_exit: Ratio,
                          tp_pct: Ratio, sl_pct: Ratio) -> Orders:
            trend = sig(high, low, close)
            flip = (trend != lag(trend, 1)) & (abs(trend) == 1.0)
            return Orders(entry=where(flip & (member > 0.5), trend, 0.0), exit=seg_exit > 0.5,
                          when_in_position="ignore", stop=from_entry(-sl_pct / 100.0),
                          target=from_entry(tp_pct / 100.0))

        return atr_trend_15m, sig

    def __call__(self, ema_len=100, band=3.0, atr_len=7):
        prog, sig = self.program(ema_len, band, atr_len)
        return prog, atr_levels(self.long, sig)


def check_published(n) -> None:
    """At the published settings the factories give the study's own programs, text for text."""
    ut, st = UtBot(n)(**UT_PUBLISHED), study.ut_bot_panel(n)
    assert ut.program_text() == st.program_text(), "UT Bot's factory differs from study.ut_bot_panel"
    at = AtrTrend(n, None).program(**ATR_PUBLISHED)[0]
    assert at.program_text() == study.atr_trend_panel(n).program_text(), "ATR Trend's factory differs from the study's"


# =============================================================================
# The report
# =============================================================================
def _maxrss_mb(who) -> float:
    r = resource.getrusage(who).ru_maxrss
    return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024


def fmt_ci(x) -> str:
    return f"({x[0]:+.2f} to {x[1]:+.2f})"


def fmt_setting(setting) -> str:
    return ", ".join(f"{k} {float(v):g}" for k, v in setting.items())


def median_lines(table, grid) -> list:
    """The median setting's Sharpe at each value of each parameter, one line per parameter."""
    s = table["sharpe"].astype(float)
    return [f"      median Sharpe by {k}: " + ", ".join(f"{float(v):g} {s[table[k] == v].median():+.2f}" for v in vals)
            for k, vals in grid.items()]


def describe(name, sw, rep, grid, wall, workers, say) -> None:
    t = sw.table
    say(f"   {name}")
    say(f"      grid: {' x '.join(f'{k} {v[0]}..{v[-1]} ({len(v)})' for k, v in grid.items())} = {len(t)} settings; "
        f"{rep['programs']} distinct programs, {rep['errors']} errors; swept in {wall / 60:.1f} min on {workers} workers")
    ref = rep.get("reference")
    if ref is not None and not (isinstance(ref, float) and math.isnan(ref)):
        r = t.loc[ref]
        say(f"      published setting ({fmt_setting(sw.settings[ref])}): Sharpe {r['sharpe']:+.2f} "
            f"{fmt_ci((r['sharpe_lo'], r['sharpe_hi']))}, return {r['return_pct']:+.1f}%, {int(r['trades']):,} trades; "
            f"beats {rep['reference_percentile']:.0f}% of the other settings")
    say(f"      median setting: Sharpe {rep['median_sharpe']:+.2f}; "
        f"settings with a positive Sharpe: {(t['sharpe'].astype(float) > 0).mean() * 100:.0f}%; "
        f"with an interval above zero: {(t['sharpe_lo'].astype(float) > 0).mean() * 100:.0f}%")
    for line in median_lines(t, grid):
        say(line)
    b = t.loc[rep["best"]]
    say(f"      best setting ({fmt_setting(rep['best_setting'])}): Sharpe {rep['best_sharpe']:+.2f} {fmt_ci(rep['best_sharpe_ci'])} "
        f"(not adjusted for selection), return {b['return_pct']:+.1f}%, max DD {b['max_drawdown_pct']:.1f}%, "
        f"{int(b['trades']):,} trades, halves {b['halves'][0]:+.2f} / {b['halves'][1]:+.2f}")
    say(f"      trials N = {rep['trials']}, N_eff = {rep['n_eff']:.1f}")
    say(f"      deflated Sharpe ratio: DSR = {rep['dsr']:.3f}, dsr_eff = {rep['dsr_eff']:.3f}; "
        f"max-statistic p = {rep['p_max']:.4f}")
    say(f"      PBO (16 blocks, 12,870 splits) = {rep['pbo']:.3f}")
    if "walk_forward_sharpe" in rep:
        wf = sw.walk_forward(train=TRAIN, test=TEST, min_trades=MIN_TRADES, switch_cost=None)
        w = wf["windows"]
        say(f"      walk-forward (anchored, {TRAIN} first training window, {TEST} tests, >= {MIN_TRADES} trades): "
            f"out-of-sample Sharpe {rep['walk_forward_sharpe']:+.2f} {fmt_ci(rep['walk_forward_ci'])}, "
            f"{len(w)} windows, {rep['walk_forward_picks']} distinct picks, no switching cost")
    for n in rep["notes"]:
        say(f"      note: {n}")


def add_medians(path) -> None:
    """Insert each sweep's median-by-parameter lines (from the table the run saved under data/) after its
    "median setting" line in `path`, replacing any there already."""
    import pandas as pd

    with open(path, encoding="utf-8") as f:
        lines = [x for x in f.read().splitlines() if not x.startswith("      median Sharpe by ")]
    out, section = [], None
    for line in lines:
        out.append(line)
        if line.startswith("   UT BOT"):
            section = ("ut", UT_GRID)
        elif line.startswith("   ATR TREND"):
            section = ("atr", ATR_GRID)
        elif line.startswith("      median setting:") and section is not None:
            table = pd.read_csv(os.path.join(study.intraday.DATA, f"sweep_{section[0]}.csv"), index_col=0)
            out += median_lines(table, section[1])
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print(f"updated {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--only", choices=["ut", "atr"], default=None)
    ap.add_argument("--from-tables", action="store_true",
                    help="add the median-by-parameter lines to sweep_results.txt from the tables a run saved, "
                         "without sweeping again")
    a = ap.parse_args()
    if a.from_tables:
        add_medians(os.path.join(HERE, "sweep_results.txt"))
        return
    out = os.path.join(HERE, "sweep_results.txt")
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    long = study.load_panel()
    coins = long.index.get_level_values("instrument").unique()
    n = len(coins)
    check_published(n)
    say("PARAMETER SWEEPS OF ATR TREND AND UT BOT ON 15-MINUTE BARS OF THE 20 LARGEST BINANCE COINS")
    say(f"   panel: {len(long):,} bars of {n} coins (study.py's); one panel backtest per setting, Rust engine")
    say(f"   Sharpe annualised from daily equity (365 days); every row is its setting run alone (weir.sweep)")
    say()
    runs = [("ut", "UT BOT (long-only on the panel, no costs as published)", UtBot(n), UT_GRID, UT_PUBLISHED,
             a.workers),
            ("atr", "ATR TREND + MA (long and short, the script's 0.04% commission)", AtrTrend(n, long), ATR_GRID,
             ATR_PUBLISHED, min(a.workers, ATR_WORKERS))]
    for key, name, make, grid, ref, workers in runs:
        if a.only and key != a.only:
            continue
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sw = weir.sweep(make, long, grid=grid, reference=ref, periods=study.PERIODS, freq=study.FREQ,
                            workers=workers, keep=5)
            wall = time.perf_counter() - t0
            rep = sw.report(train=TRAIN, test=TEST, min_trades=MIN_TRADES, switch_cost=None)
        describe(name, sw, rep, grid, wall, workers, say)
        if resource is not None:
            say(f"      peak memory: parent {_maxrss_mb(resource.RUSAGE_SELF):,.0f} MB, largest worker "
                f"{_maxrss_mb(resource.RUSAGE_CHILDREN):,.0f} MB")
        sw.table.to_csv(os.path.join(study.intraday.DATA, f"sweep_{key}.csv"))
        say()
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
