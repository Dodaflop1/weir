"""Parameter sweeps of the five strategies (design 0017, phase 4): how good is the best nearby setting, once the
search is counted?

    python fetch_data.py       # once: the data strategies.py uses
    python sweeps.py           # prints the report and writes sweep_results.txt (about 4 minutes on 4 vCPUs)
    python sweeps.py --only ut --workers 2

strategies.py runs each strategy at its published setting. Here each runs over a grid around it with
`weir.sweep` (one backtest per setting, each row bit for bit that setting run alone), on the same data, with the
same costs, sizing and Sharpe annualisation as strategies.py's report, and the overfitting statistics of design
0017 are reported: the deflated Sharpe ratio (DSR) and `dsr_eff`, the effective number of trials N_eff, the
max-statistic p-value, the probability of backtest overfitting (PBO), an anchored walk-forward with switching
costs from the picks' holdings, and the best-vs-best random-entry control.

The grids, fixed before the first run (design 0017, §7.3: the search itself must not be tuned to the result):

- **UT Bot** (BTC/USDT 15m, no costs, 100% of equity): key value 0.5 to 4.0 by 0.25 x ATR period 5 to 30:
  15 x 26 = 390 settings. Published: key 1, ATR period 10.
- **ATR Trend + MA** (BTC/USDT 15m, 0.04% commission and 2 ticks of slippage): EMA length 50 to 200 by 25 x
  ATR band 2.0 to 4.0 by 0.5 x ATR length 5 to 14: 7 x 5 x 10 = 350 settings. Published: EMA 100, band 3,
  ATR length 7. Each setting's stop and target percentiles come from its own trend (strategies.trend_targets).
- **EWO/RSI Exhaustion** (SPY 1h, no costs): RSI cross levels 35/65, 40/60, 45/55 x fast/slow EWO 3/21, 5/34,
  8/55 x volume factor 0.6 to 1.0 by 0.1: 3 x 3 x 5 = 45 settings. Published: 40/60, 5/34, 0.8.
- **Momentum Sequence** (NQ futures 1h, $2.50 per contract and one tick): sequence length 3 to 7 x
  reward/risk 1.0 to 3.0 by 0.5: 5 x 5 = 25 settings. Published: 5 candles, 1.5R.
- **TASC 1% a Week** (TQQQ 1h, no costs): limit offset 0.5% to 2% x target 0.5% to 2% x break-even 0.25% to
  1%, each in 4 steps: 4 x 4 x 4 = 64 settings. Published: 1%, 1%, 0.5%.

Walk-forward is anchored, with one year of first training and 90-day (quarterly) tests, the setting with the best
training Sharpe picked among those with at least 10 trades closed in the window, and the switching cost from the
picks' holdings (design 0017 phase 3's default). The random-entry control compares the best with the best: 100
runs, each the best Sharpe among up to 200 sampled settings given random entries (each with its own count and
sides, after the first 50 bars), against the real best of the same sample. Its figures are printed but not
interpreted: phase 3's control draws each setting's random entries independently while the real settings are
correlated, so it compares the real best with the best of many more effective trials (a fix is pending: design
0017 §16, open items).

The signals and strategies restate strategies.py's and ut_bot.py's with their constants as parameters: at the
published setting each factory gives the study's own program, text for text (checked when the script starts),
and its row equals the study's backtest (checked after each sweep). Like those files, this one restates
TradingView scripts published under the Mozilla Public License 2.0, so it is MPL-2.0
(https://mozilla.org/MPL/2.0/).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))

import strategies as st  # noqa: E402
import weir  # noqa: E402
from strategies import NAN, flag, rma, true_range  # noqa: E402
from weir import (Costs, Orders, Price, Ratio, Time, Volume, contracts, ema, ffill, fillna, from_entry,  # noqa: E402
                  lag, limit, maximum, minimum, notional, percent_of_equity, rolling_max, rolling_mean, rolling_sum,
                  scan, session_close, session_open, signal, strategy, weekday, where)

UT_GRID = {"key": [0.5 + 0.25 * i for i in range(15)], "atr_period": list(range(5, 31))}
UT_PUBLISHED = {"key": 1.0, "atr_period": 10}
ATR_GRID = {"ema_len": list(range(50, 201, 25)), "band": [2.0, 2.5, 3.0, 3.5, 4.0], "atr_len": list(range(5, 15))}
ATR_PUBLISHED = {"ema_len": 100, "band": 3.0, "atr_len": 7}
EWO_GRID = {"rsi_levels": ["35/65", "40/60", "45/55"], "ewo": ["3/21", "5/34", "8/55"],
            "volume_factor": [0.6, 0.7, 0.8, 0.9, 1.0]}
EWO_PUBLISHED = {"rsi_levels": "40/60", "ewo": "5/34", "volume_factor": 0.8}
MOM_GRID = {"length": [3, 4, 5, 6, 7], "rr": [1.0, 1.5, 2.0, 2.5, 3.0]}
MOM_PUBLISHED = {"length": 5, "rr": 1.5}
TASC_GRID = {"limit_pct": [0.5, 1.0, 1.5, 2.0], "target_pct": [0.5, 1.0, 1.5, 2.0],
             "breakeven_pct": [0.25, 0.5, 0.75, 1.0]}
TASC_PUBLISHED = {"limit_pct": 1.0, "target_pct": 1.0, "breakeven_pct": 0.5}

TRAIN, TEST, MIN_TRADES, ANCHORED, SWITCH_COST = "365D", "90D", 10, True, "holdings"
CONTROL_RUNS, CONTROL_SAMPLE, CONTROL_SEED, CONTROL_START = 100, 200, 0, 50
WORKERS = 4


# =============================================================================
# The signals and strategies, with their constants as parameters (design 0017, D1: a setting's arguments ->
# the strategy it would be deployed as)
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


def ut_bot(key=1.0, atr_period=10):
    """strategies.ut_bot_strategy() (no costs, 100% of equity, reversing) at this setting."""
    sig = ut_bot_signal(key, atr_period)

    @strategy(size=percent_of_equity(100.0), costs=Costs(commission_pct=0.0 * 100, slippage=0.0), capital=10_000.0)
    def ut_bot_trades(open: Price, high: Price, low: Price, close: Price) -> Orders:
        return Orders(entry=sig(high, low, close), when_in_position="reverse")

    return ut_bot_trades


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


class AtrTrend:
    """ATR Trend + MA (strategies.atr_trend_strategy(), the script's costs) on `df`: returns (strategy, its own
    stop and target percentage columns), design 0017's per-setting inputs. A class, not a closure, so that spawned
    workers can unpickle it."""

    def __init__(self, df):
        self.df = df

    @staticmethod
    def program(ema_len=100, band=3.0, atr_len=7):
        sig = atr_trend_signal(ema_len, band, atr_len)

        @strategy(size=percent_of_equity(10), costs=Costs(commission_pct=0.0004 * 100, slippage=2.0),
                  capital=10_000.0)
        def atr_trend_trades(open: Price, high: Price, low: Price, close: Price, tp_pct: Ratio,
                             sl_pct: Ratio) -> Orders:
            trend = sig(high, low, close)
            flip = (trend != lag(trend, 1)) & (abs(trend) == 1.0)
            return Orders(entry=where(flip, trend, 0.0), when_in_position="ignore",
                          stop=from_entry(-sl_pct / 100.0), target=from_entry(tp_pct / 100.0))

        return atr_trend_trades, sig

    def __call__(self, ema_len=100, band=3.0, atr_len=7):
        prog, sig = self.program(ema_len, band, atr_len)
        tp_pct, sl_pct = st.trend_targets(self.df, sig)
        return prog, {"tp_pct": tp_pct, "sl_pct": sl_pct}


def _pair(s):
    a, b = s.split("/")
    return a, b


def ewo_signal_of(rsi_levels="40/60", ewo="5/34", volume_factor=0.8):
    """strategies.ewo_signal with its RSI cross levels, EWO lengths and volume factor as parameters."""
    rsi_up, rsi_dn = (float(x) for x in _pair(rsi_levels))
    fast, slow = (int(x) for x in _pair(ewo))

    @signal
    def ewo_signal(high: Price, low: Price, close: Price, volume: Volume) -> Ratio:
        hl2 = (high + low) / 2.0
        ewo_ = rolling_mean(hl2, fast) - rolling_mean(hl2, slow)
        move = close - lag(close, 1)
        gain, loss = rma(maximum(move, 0.0), 14), rma(maximum(-move, 0.0), 14)
        rsi = where(gain + loss > 0.0, 100.0 * gain / (gain + loss), 0.0)
        tp = (high + low + close) / 3.0
        dtp = tp - lag(tp, 1)
        mf = tp * volume
        up_mf = rolling_sum(where(dtp > 0.0, mf, 0.0), 14)
        dn_mf = rolling_sum(where(dtp < 0.0, mf, 0.0), 14)
        mfi = 100.0 - 100.0 / (1.0 + up_mf / dn_mf)
        vol_ok = volume > volume_factor * rolling_mean(volume, 20)
        ewo_up, ewo_dn = ewo_ > lag(ewo_, 1), ewo_ < lag(ewo_, 1)
        cross_up = (rsi > rsi_up) & (lag(rsi, 1) <= rsi_up)
        cross_dn = (rsi < rsi_dn) & (lag(rsi, 1) >= rsi_dn)
        buy_core = cross_up & (mfi > 30.0) & ewo_up & vol_ok
        breakout = close > lag(rolling_max(high, 10), 1)
        sell = cross_dn & (mfi < 70.0) & ewo_dn & vol_ok
        oversold = rsi < 30.0

        def step(zone, last, _action):
            zone = zone | oversold
            buy = buy_core & (breakout | zone)
            zone = zone & ~buy
            go_long = buy & (last != 1.0)
            last = where(go_long, 1.0, last)
            go_short = sell & (last != -1.0)
            last = where(go_short, -1.0, last)
            return zone, last, where(go_short, -1.0, where(go_long, 1.0, 0.0))

        _zone, _last, action = scan((False, 0.0, 0.0), step)
        return fillna(action, 0.0)

    return ewo_signal


def ewo(rsi_levels="40/60", ewo="5/34", volume_factor=0.8):
    """strategies.ewo_strategy() (no costs, $10,000 per entry, reversing) at this setting."""
    sig = ewo_signal_of(rsi_levels, ewo, volume_factor)

    @strategy(size=notional(10_000.0), costs=Costs(slippage=0.0), capital=10_000.0)
    def ewo_trades(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
        return Orders(entry=sig(high, low, close, volume), when_in_position="reverse")

    return ewo_trades


def momentum_sequence_of(open, low, close, n):
    """strategies._momentum_sequence with the sequence length `n` as a parameter."""
    main_low = lag(low, n)
    ok = lag(close, n) < lag(open, n)
    for i in range(n):
        ci, oi, li = (close, open, low) if i == 0 else (lag(close, i), lag(open, i), lag(low, i))
        ok = ok & (ci > oi) & (li > main_low)
        if i < n - 1:
            ok = ok & (ci > lag(close, i + 1))
    return flag(ok)


def momentum(length=5, rr=1.5):
    """strategies.momentum_strategy()[0] (one NQ contract, $2.50 per contract and one tick) at this setting."""
    @strategy(size=contracts(1, point_value=20.0), costs=Costs(commission_per_unit=2.50, slippage=0.25),
              capital=50_000.0)
    def momentum_trades(open: Price, high: Price, low: Price, close: Price) -> Orders:
        stop = lag(low, length)
        return Orders(entry=momentum_sequence_of(open, low, close, length), stop=stop,
                      target=close + (close - stop) * rr, frozen=True)

    return momentum_trades


def tasc(limit_pct=1.0, target_pct=1.0, breakeven_pct=0.5):
    """strategies.tasc_strategy() (no costs, 10% of equity) at this setting: the Monday limit `limit_pct`% below
    the open, the target `target_pct`% above the fill, break-even once price trades `breakeven_pct`% below it."""
    ny = st.NY
    below = (100.0 - limit_pct) / 100.0       # 0.99 at 1%, the same double as strategies.py's literal
    target = target_pct / 100.0
    be = -(breakeven_pct / 100.0)

    @strategy(size=percent_of_equity(10), costs=Costs(slippage=0.0), capital=1_000.0)
    def tasc_trades(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
        first = session_open(t, "09:30", ny)
        monday = first & (weekday(t, ny) == 0.0)
        friday_close = session_close(t, "16:00", ny, bar="1h") & (weekday(t, ny) == 4.0)
        return Orders(entry=where(monday, 1.0, 0.0), entry_type=limit(open * below),
                      target=from_entry(where(first, target, NAN)), breakeven=from_entry(be),
                      exit_on_close=friday_close)

    return tasc_trades


# =============================================================================
# The five sweeps: data, grid, published setting, the study's own program and run
# =============================================================================
def specs(data):
    """Per strategy: (key, title, factory, grid, published, data name, periods, freq, the study's program and the
    keywords its backtest takes, the study's own run as strategies.py's report runs it)."""
    btc = data.get("btc")
    out = {
        "ut": dict(title="UT BOT (BTC/USDT 15m, no costs as published, 100% of equity)", make=ut_bot,
                   grid=UT_GRID, published=UT_PUBLISHED, df=btc, periods=365, freq="D",
                   study=lambda df: (st.ut_bot_strategy(), {}), run=lambda df: st.run_ut_bot(df)),
        "atr": dict(title="ATR TREND + MA (BTC/USDT 15m, the script's 0.04% commission and 2-tick slippage)",
                    make=AtrTrend(btc), grid=ATR_GRID, published=ATR_PUBLISHED, df=btc, periods=365, freq="D",
                    study=lambda df: (st.atr_trend_strategy(), dict(zip(("tp_pct", "sl_pct"), st.trend_targets(df)))),
                    run=lambda df: st.run_atr_trend(df)),
        "ewo": dict(title="EWO/RSI EXHAUSTION (SPY 1h, no costs as published)", make=ewo, grid=EWO_GRID,
                    published=EWO_PUBLISHED, df=data.get("spy"), periods=252, freq="B",
                    study=lambda df: (st.ewo_strategy(), {}), run=lambda df: st.run_ewo(df)),
        "mom": dict(title="MOMENTUM SEQUENCE (NQ futures 1h, the script's $2.50/contract + 1 tick)", make=momentum,
                    grid=MOM_GRID, published=MOM_PUBLISHED, df=data.get("nq"), periods=252, freq="B",
                    study=lambda df: (st.momentum_strategy()[0], {}), run=lambda df: st.run_momentum(df)),
        "tasc": dict(title="TASC 1% A WEEK (TQQQ 1h, no costs as published)", make=tasc, grid=TASC_GRID,
                     published=TASC_PUBLISHED, df=data.get("tqqq"), periods=252, freq="B",
                     study=lambda df: (st.tasc_strategy(), {}), run=lambda df: st.run_tasc(df)),
    }
    return out


def published_programs() -> dict:
    """Each factory's program at the published setting (ATR Trend's without its columns)."""
    return {"ut": ut_bot(**UT_PUBLISHED), "atr": AtrTrend.program(**ATR_PUBLISHED)[0], "ewo": ewo(**EWO_PUBLISHED),
            "mom": momentum(**MOM_PUBLISHED), "tasc": tasc(**TASC_PUBLISHED)}


def study_programs() -> dict:
    """strategies.py's programs, as its report runs them."""
    return {"ut": st.ut_bot_strategy(), "atr": st.atr_trend_strategy(), "ewo": st.ewo_strategy(),
            "mom": st.momentum_strategy()[0], "tasc": st.tasc_strategy()}


def check_published() -> None:
    """At the published settings the factories give the study's own programs, text for text."""
    mine = published_programs()
    for key, prog in study_programs().items():
        assert mine[key].program_text() == prog.program_text(), f"{key}: the factory differs from strategies.py's"


def check_row(sw, spec) -> dict:
    """The sweep's published row against the study's backtest on the same data: the program's own `stats()`,
    and the study's equity, trade P&L and report (strategies.stats, as results.txt prints it)."""
    df, ref = spec["df"], sw.reference
    prog, kw = spec["study"](df)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alone = prog.backtest(df, **kw)
        own = alone.stats(spec["periods"], spec["freq"])
        again = sw.result(ref)
    row = sw.table.loc[ref]
    keys = ("sharpe", "sharpe_lo", "sharpe_hi", "return_pct", "max_drawdown_pct", "trades", "win_rate_pct",
            "profit_factor")
    same_stats = all(row[k] == own[k] or (isinstance(own[k], float) and math.isnan(own[k]) and math.isnan(row[k]))
                     for k in keys)
    eq, pnl, cap = spec["run"](df)
    same_equity = np.array_equal(again.equity.to_numpy(), eq.to_numpy()) and again.equity.index.equals(eq.index)
    same_trades = np.array_equal(again.trades["pnl"].to_numpy(), pnl)
    report = st.stats(eq, pnl, cap, periods=spec["periods"], freq=spec["freq"])
    return {"stats": same_stats, "equity": same_equity, "trades": same_trades, "report": report}


# =============================================================================
# The report
# =============================================================================
def fmt_ci(x) -> str:
    return f"({x[0]:+.2f} to {x[1]:+.2f})"


def fmt_value(v) -> str:
    return v if isinstance(v, str) else f"{float(v):g}"


def fmt_setting(setting) -> str:
    return ", ".join(f"{k} {fmt_value(v)}" for k, v in setting.items())


def median_lines(table, grid) -> list:
    """The median setting's Sharpe at each value of each parameter, one line per parameter."""
    s = table["sharpe"].astype(float)
    return [f"      median Sharpe by {k}: " + ", ".join(f"{fmt_value(v)} {s[table[k] == v].median():+.2f}" for v in vals)
            for k, vals in grid.items()]


def describe(spec, sw, rep, wf, ctl, check, wall, workers, say) -> None:
    t, grid, df = sw.table, spec["grid"], spec["df"]
    say(f"   {spec['title']}")
    say(f"      data: {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}, {len(df):,} bars; Sharpe from "
        f"{'daily' if spec['freq'] == 'D' else 'business-day'} equity, {spec['periods']} periods a year")
    say(f"      grid: {' x '.join(f'{k} {fmt_value(v[0])}..{fmt_value(v[-1])} ({len(v)})' for k, v in grid.items())} "
        f"= {len(t)} settings; {rep['programs']} distinct programs, {rep['errors']} errors; swept in "
        f"{wall:.1f} s on {workers} workers")
    ref = sw.reference
    r = t.loc[ref]
    say(f"      published setting ({fmt_setting(sw.settings[ref])}): Sharpe {r['sharpe']:+.2f} "
        f"{fmt_ci((r['sharpe_lo'], r['sharpe_hi']))}, return {r['return_pct']:+.1f}%, {int(r['trades']):,} trades; "
        f"beats {rep['reference_percentile']:.0f}% of the other settings")
    s = check["report"]
    say(f"      its row == the study's backtest: stats() {check['stats']}, equity bit for bit {check['equity']}, "
        f"trade P&L {check['trades']}; strategies.py's report on this data: Sharpe {s['sharpe']:+.2f} "
        f"{fmt_ci((s['lo'], s['hi']))}, return {s['ret']:+.1f}%, {s['n']} trades")
    say(f"      median setting: Sharpe {rep['median_sharpe']:+.2f}; "
        f"settings with a positive Sharpe: {(t['sharpe'].astype(float) > 0).sum()} of {len(t)}; "
        f"with an interval above zero: {(t['sharpe_lo'].astype(float) > 0).sum()} of {len(t)}, "
        f"below zero: {(t['sharpe_hi'].astype(float) < 0).sum()} of {len(t)}")
    for line in median_lines(t, grid):
        say(line)
    b = t.loc[rep["best"]]
    say(f"      best setting ({fmt_setting(rep['best_setting'])}): Sharpe {rep['best_sharpe']:+.2f} "
        f"{fmt_ci(rep['best_sharpe_ci'])} (not adjusted for selection), return {b['return_pct']:+.1f}%, "
        f"max DD {b['max_drawdown_pct']:.1f}%, {int(b['trades']):,} trades, halves {b['halves'][0]:+.2f} / "
        f"{b['halves'][1]:+.2f}")
    saturated = rep["n_eff"] >= rep["trials"]
    say(f"      trials N = {rep['trials']}, N_eff = {rep['n_eff']:.1f}"
        + (" (saturated: N_eff is capped at N when the null's expected maximum is at or above sqrt(V) e(N); "
           "it does not mean the settings are independent)" if saturated else ""))
    say(f"      deflated Sharpe ratio: DSR = {rep['dsr']:.3f}, dsr_eff = {rep['dsr_eff']:.3f} (against the null's "
        f"expected maximum from the multiplier draws); max-statistic p = {rep['p_max']:.4f}")
    say(f"      PBO (16 blocks, 12,870 splits) = {rep['pbo']:.3f}")
    if wf is not None:
        w, stt = wf["windows"], wf["stats"]
        say(f"      walk-forward ({'anchored' if ANCHORED else 'rolling'}, {TRAIN} first training window, {TEST} tests, "
            f">= {MIN_TRADES} trades, switching costs: {wf['switch_cost_model']}): out-of-sample Sharpe {stt['sharpe']:+.2f} "
            f"{fmt_ci((stt['sharpe_lo'], stt['sharpe_hi']))}, return {stt['return_pct']:+.1f}%, {len(w)} windows "
            f"from {w['test_start'].iloc[0]:%Y-%m-%d}, {wf['picks']} distinct pick{'s' if wf['picks'] != 1 else ''}, switching costs "
            f"{w['switch_cost'].sum() * 100:.3f}% of equity in all")
    if ctl is not None:
        say(f"      best-vs-best random-entry control ({len(ctl['runs'])} runs, a sample of {len(ctl['sample'])} settings, "
            f"{ctl['with_entries']} with entries, {ctl['backtests']:,} backtests): the sample's best has Sharpe "
            f"{ctl['sharpe']:+.2f} (setting {fmt_setting(sw.settings[ctl['best']])}); random entries' best per run: "
            f"median {ctl['median']:+.2f}, middle 90% {ctl['p5']:+.2f} to {ctl['p95']:+.2f}; "
            f"the real best beats {ctl['percentile']:.0f}% of them")
        say("      control caveat: not interpreted. Phase 3's control draws each setting's random entries independently "
            "while the real settings are correlated, so it compares the real best with the best of many more "
            "effective trials; a fix is pending (design 0017 §16, open items)")
    for n in rep["notes"]:
        say(f"      note: {n}")


def load_data(keys) -> dict:
    data = {}
    if {"ut", "atr"} & set(keys):
        data["btc"] = st.load("BTCUSDT_15m")
    if "ewo" in keys:
        data["spy"] = st.load("SPY_1h")
    if "mom" in keys:
        data["nq"] = st.load("NQ_1h")
    if "tasc" in keys:
        data["tqqq"] = st.load("TQQQ_1h")
    return data


def run_one(spec, workers, say, *, control_runs=CONTROL_RUNS):
    """One strategy's sweep and its statistics, written through `say`. Returns the SweepResult."""
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sw = weir.sweep(spec["make"], spec["df"], grid=spec["grid"], reference=spec["published"],
                        periods=spec["periods"], freq=spec["freq"], workers=workers, keep=5)
        wall = time.perf_counter() - t0
        rep = sw.report()
        try:
            wf = sw.walk_forward(train=TRAIN, test=TEST, min_trades=MIN_TRADES, anchored=ANCHORED,
                                 switch_cost=SWITCH_COST)
        except ValueError as e:
            wf = None
            rep["notes"].append(f"walk_forward: {e}")
        ctl = None
        if control_runs:
            ctl = sw.random_entry_control(runs=control_runs, sample=CONTROL_SAMPLE, seed=CONTROL_SEED,
                                          start=CONTROL_START, workers=workers)
    check = check_row(sw, spec)
    describe(spec, sw, rep, wf, ctl, check, wall, workers, say)
    say(f"      total time with the statistics and the control: {time.perf_counter() - t0:.0f} s")
    return sw


ORDER = ("ut", "atr", "ewo", "mom", "tasc")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--only", choices=ORDER, nargs="*", default=None)
    a = ap.parse_args()
    keys = a.only or ORDER
    # a partial run goes under data/ (git-ignored), so it can't be mistaken for the committed results
    out = os.path.join(HERE, "sweep_results.txt") if not a.only else os.path.join(HERE, "data", "sweep_results_partial.txt")
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    check_published()
    data = load_data(keys)
    sp = specs(data)
    say("PARAMETER SWEEPS OF THE FIVE STRATEGIES AROUND THEIR PUBLISHED SETTINGS (design 0017, phase 4)")
    say(f"   one backtest per setting with weir.sweep (each row bit for bit its setting run alone), engine "
        f"{weir.engine()}; the factories give strategies.py's programs at the published settings, text for text")
    say()
    for key in keys:
        sw = run_one(sp[key], a.workers, say)
        if os.path.isdir(os.path.join(HERE, "data")):
            sw.table.to_csv(os.path.join(HERE, "data", f"sweep_{key}.csv"))
        say()
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
