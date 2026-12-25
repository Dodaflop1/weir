"""The bull flag with the video's buy-stop entry (design 0036, phases 1 to 3, §9).

    python ../bull-flag/fetch_data.py   # once: the bull-flag study's Yahoo bars (git-ignored, about 75 minutes)
    python buy_stop.py                  # prints the report and writes results.txt

The bull-flag study (case-studies/bull-flag/) is read, never changed: its files are hashed by the live shadow
run, and its pre-registered rules can't change mid-run. This file loads its `study.py` and `pattern.py` and its
data, and reruns both timeframes' headline variants with the order the video uses:

- **The decision moves one candle earlier.** A buy-stop at the previous candle's high has to be at the broker
  before the breakout candle opens, so it is decided at the close of the last flag candle: `flag_ready` is the
  study's pattern with every rule read one candle earlier and no breakout candle yet. The order is
  `Orders(entry_type=stop(high), expire=1)`: a buy stop at this candle's high, good for the next candle only. If
  that candle doesn't break out, the flag has one more candle, and the next close decides again.
- **Same stops, targets, sizing, costs and stock filter**, read at the decision candle: the stop is the flag's
  low, the target the high of the day so far (the study's target for a breakout on the next candle), both fixed
  at the fill (`frozen`). The stock filter and "room for the stop and target" are checked on the decision
  candle, because the breakout candle's close doesn't exist yet: the study's filter on that close can't be
  applied, so the two runs take overlapping but different trades.
- **The comparison.** On the trades both runs take (the same stock-day, the buy-stop filling on the candle
  before the study's next-open entry), the buy-stop's fill should be the price the study already computes for
  the video's order, `max(breakout open, previous high)`, and the gap between the two runs' entries in R should
  reproduce the study's median (0.21 R on 1-minute bars, 0.08 R on 5-minute bars). The trades only one run takes
  are listed apart, then the headline table with the buy-stop.

Brackets act from the bar after the fill, as in the study (0014's rule). Phase 2 of design 0036 adds the same
run with `exits_on_fill_bar=True`: the flag's low and the target then act on the breakout candle itself, from the
fill on (the study's README: "a breakout candle that reverses through the flag's low"), and the report lists the
trades whose exit that changes (TradingView acts on the fill bar too). Phase 3 adds the same run sized by risk, as
the video does (the study's README: "Ross Cameron sizes by risk"): $100 at risk a trade (1% of the sleeve), in whole
shares, the quantity fixed when the buy-stop is placed. The real-data run needs the study's data on the owner's
machine; the tests run on synthetic candles (tests/test_order_layer_v2.py).
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FLAG_DIR = os.path.join(HERE, "..", "bull-flag")
for p in (os.path.join(HERE, "..", "..", "python"),):
    if p not in sys.path:
        sys.path.insert(0, p)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _flag_study():
    """The bull-flag study's `study.py`, loaded under its own name (every case study has a study.py), read-only."""
    if "bull_flag_study" in sys.modules:
        return sys.modules["bull_flag_study"]
    spec = importlib.util.spec_from_file_location("bull_flag_study", os.path.join(FLAG_DIR, "study.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bull_flag_study"] = mod
    spec.loader.exec_module(mod)
    return mod


FS = _flag_study()
P = FS.P

from weir import (Bool, Orders, Price, Time, Volume, cummax, ema, fillna, isnan, lag,  # noqa: E402
                  percent_of_equity, risk, rolling_max, rolling_mean, rolling_min, rolling_sum, signal, stop, strategy,
                  where)

EXPIRE = 1   # the buy-stop is good for the next candle only
RISK = 100.0  # phase 3's run: the money at risk per trade, 1% of the study's $10,000 sleeve
# the study's inputs but its random-entry control's stop distance (`ctl_stop`): the control isn't rerun here
INPUTS = [c for c in FS.INPUTS if c != "ctl_stop"]


# =============================================================================
# The pattern, one candle earlier, and the strategy
# =============================================================================
def flag_ready(open, high, low, close, volume, *, need_ema: bool = False, no_doji: bool = False) -> dict:
    """The study's flag (pattern.bull_flag), complete at this candle's close, before any breakout: for a flag of
    k = 2, 3 or 4 pullback candles ending at this one, the pole's last candle is k candles back. Every rule is
    pattern.bull_flag's with its lags one shorter; the breakout candle is the next one, which the buy-stop waits
    for. Returns `ready` (Bool), `flag_low` (the stop; NaN when not ready) and `k`. The shortest flag wins."""
    up, n, start, top, vol, big = P.pole_state(open, high, low, close, volume)
    red = P._f(close < open)
    newhigh = P._f(high > lag(high, 1))
    above_ema = close - ema(close, P.EMA_LEN)
    dj = P.doji_or_star(open, high, low, close)
    ready = flag_low = k_used = None
    for k in range(P.FLAG_MIN, P.FLAG_MAX + 1):
        p_top, p_start, p_n = lag(top, k), lag(start, k), lag(n, k)
        lo = rolling_min(low, k)
        ok = (lag(up, k) & ((p_n >= P.POLE_MIN) | (lag(big, k) > 0.5))      # a pole ends right before the flag
              & ~lag(up, k - 1)                                              # ... and the flag's first candle isn't in it
              & (rolling_sum(red, k) >= P.FLAG_MIN_RED)                      # 2+ red candles
              & (rolling_sum(newhigh, k - 1) < 0.5)                          # no new high inside the flag
              & (rolling_max(high, k) <= p_top)                              # no false breakout over the pole
              & (lo >= p_top - P.RETRACE_MAX * (p_top - p_start))            # retrace <= 50%
              & (rolling_mean(volume, k) < lag(vol, k) / p_n))               # lighter volume than the pole
        if need_ema:
            ok = ok & (rolling_min(above_ema, k) >= 0.0)
        if no_doji:
            ok = ok & ~lag(dj, k) & ~lag(dj, k - 1)
        ok = fillna(ok, False)
        ready = ok if ready is None else ready | ok
        lo_k, k_k = where(ok, lo, math.nan), where(ok, float(k), math.nan)
        flag_low = lo_k if flag_low is None else where(isnan(flag_low), lo_k, flag_low)
        k_used = k_k if k_used is None else where(isnan(k_used), k_k, k_used)
    return {"ready": ready, "flag_low": flag_low, "k": k_used}


def _orders(t, open, high, low, close, volume, prev_close, base_vol, variant):
    """The flag ready at this close, the stock filter at this close, the stop (the flag's low), the target (the
    high of the day so far, this candle included: the study's target for a breakout on the next candle), and
    `room`: this close is under the target and above the stop."""
    need_ema, no_doji, regular_hod = FS.VARIANTS[variant]
    b = flag_ready(open, high, low, close, volume, need_ema=need_ema, no_doji=no_doji)
    f = FS.stock_filter(t, close, volume, prev_close, base_vol)
    target = cummax(where(f["regular"], high, math.nan)) if regular_hod else cummax(high)
    ready = fillna(b["ready"], False)
    room = fillna((close < target) & (close > b["flag_low"]), False)
    return b, f, target, ready & f["ok"] & room


def make_strategy(n: int, variant: str = "pattern", costs: str = "none", fill_bar: bool = False,
                  by_risk: bool = False):
    """The buy-stop strategy; with `fill_bar`, its stop and target act on the breakout candle too (phase 2, D6); with
    `by_risk`, `RISK` dollars at risk per trade in whole shares, fixed when the buy-stop is placed (phase 3, D5)."""
    sizing = {"size": risk(RISK), "size_at": "decision", "lot": 1} if by_risk else {"size": percent_of_equity(100)}

    @strategy(**sizing, costs=FS.COSTS[costs], capital=FS.SLEEVE * n, sleeves=n)
    def bull_flag_buy_stop(t: Time, open: Price, high: Price, low: Price, close: Price, volume: Volume,
                           prev_close: Price, base_vol: Volume) -> Orders:
        b, f, target, place = _orders(t, open, high, low, close, volume, prev_close, base_vol, variant)
        return Orders(entry=where(place, 1.0, 0.0), entry_type=stop(high), expire=EXPIRE, stop=b["flag_low"],
                      target=target, frozen=True, exits_on_fill_bar=fill_bar)

    return bull_flag_buy_stop


def make_scanner(variant: str = "pattern"):
    """Where a buy-stop is placed, the flag's readiness alone, and the breakout candle the study's pattern sees."""
    @signal
    def bull_flag_buy_stop_scan(t: Time, open: Price, high: Price, low: Price, close: Price, volume: Volume,
                                prev_close: Price, base_vol: Volume) -> {
            "place": Bool, "ready": Bool, "breakout": Bool}:
        b, f, target, place = _orders(t, open, high, low, close, volume, prev_close, base_vol, variant)
        return {"place": place, "ready": fillna(b["ready"], False), "breakout": fillna(high > lag(high, 1), False)}

    return bull_flag_buy_stop_scan


def backtest(long: pd.DataFrame, variant: str, costs: str, engine: str = "auto", fill_bar: bool = False,
             by_risk: bool = False):
    """The buy-stop strategy over the study's stacked stock-days (each closed at its last bar, `_delist`)."""
    n = long.index.get_level_values("instrument").nunique()
    strat = make_strategy(n, variant, costs, fill_bar, by_risk)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = strat.backtest(long[INPUTS], engine=engine, **{strat.DELIST_INPUT: FS.delist_flags(long)})
    backtest.warnings.update(str(w.message)[:200] for w in caught if str(w.message)[:1] == "W")
    return res


backtest.warnings = set()


# =============================================================================
# The comparison
# =============================================================================
def video_price(trades: pd.DataFrame, long: pd.DataFrame) -> np.ndarray:
    """The study's price for the video's buy-stop on each next-open trade (study.buy_stop_gap's formula): the
    breakout candle's open if it opened above the previous candle's high, else that high."""
    g = long.groupby(level="instrument", sort=False)
    sig_open, prev_high = g["open"].shift(1), g["high"].shift(2)
    key = pd.MultiIndex.from_arrays([trades["entry_time"], trades["instrument"]])
    return np.maximum(sig_open.reindex(key).to_numpy(), prev_high.reindex(key).to_numpy())


def matched(next_open: pd.DataFrame, buy_stop: pd.DataFrame, long: pd.DataFrame) -> pd.DataFrame:
    """The trades both runs take: the same stock-day, the buy-stop filled on the candle before the study's
    next-open entry. One row per pair: the study's entry and stop, the price the study computes for the
    video's order, the buy-stop's fill, and both gaps in R of the study's trade (its entry less its stop)."""
    pos = long.groupby(level="instrument", sort=False).cumcount()  # each stock-day's own bar number
    a = next_open.assign(row=pos.reindex(pd.MultiIndex.from_arrays([next_open["entry_time"],
                                                                    next_open["instrument"]])).to_numpy())
    b = buy_stop.assign(row=pos.reindex(pd.MultiIndex.from_arrays([buy_stop["entry_time"],
                                                                   buy_stop["instrument"]])).to_numpy() + 1)
    m = a.merge(b, on=["instrument", "row"], suffixes=("", "_bs"))
    ideal = video_price(m, long)
    risk = (m["entry_price"] - m["stop"]).to_numpy()
    risk = np.where(risk > 0, risk, np.nan)
    return pd.DataFrame({"instrument": m["instrument"], "entry_time": m["entry_time"],
                         "entry_time_bs": m["entry_time_bs"], "next_open": m["entry_price"], "stop": m["stop"], "video": ideal,
                         "buy_stop": m["entry_price_bs"],
                         "gap_study_R": (m["entry_price"] - ideal) / risk,
                         "gap_run_R": (m["entry_price"] - m["entry_price_bs"]) / risk,
                         "R": m["R"], "R_bs": m["R_bs"], "reason": m["reason"], "reason_bs": m["reason_bs"]})


def only_in(a: pd.DataFrame, pairs: pd.DataFrame, which: str) -> pd.DataFrame:
    """The trades of run `a` with no partner in `pairs` (`which`: "next_open" or "buy_stop")."""
    keys = set(zip(pairs["instrument"], pairs["entry_time" if which == "next_open" else "entry_time_bs"]))
    return a[[k not in keys for k in zip(a["instrument"], a["entry_time"])]]


def compare(next_open_tr: pd.DataFrame, buy_stop_tr: pd.DataFrame, long: pd.DataFrame) -> dict:
    pairs = matched(next_open_tr, buy_stop_tr, long)
    same_fill = np.isclose(pairs["buy_stop"], pairs["video"], rtol=0, atol=1e-9)
    return {"pairs": pairs, "same_fill": int(same_fill.sum()),
            "median_study_R": float(np.nanmedian(pairs["gap_study_R"])) if len(pairs) else math.nan,
            "median_run_R": float(np.nanmedian(pairs["gap_run_R"])) if len(pairs) else math.nan,
            "mean_run_R": float(np.nanmean(pairs["gap_run_R"])) if len(pairs) else math.nan,
            "only_next_open": only_in(next_open_tr, pairs, "next_open"),
            "only_buy_stop": only_in(buy_stop_tr, pairs, "buy_stop")}


def fill_bar_changes(off: pd.DataFrame, on: pd.DataFrame) -> dict:
    """What fill-bar brackets change (phase 2, §9): the trades both runs open on the same candle whose exit
    differs (`changed`, with both exits and R, and whether the new exit is on the fill candle), and the trades only
    one run takes (an earlier exit can free the sleeve for another buy-stop the same day)."""
    keys = ["instrument", "entry_time"]
    m = off.merge(on, on=keys, suffixes=("", "_fb"))
    differs = (m["exit_time"] != m["exit_time_fb"]) | (m["exit_price"] != m["exit_price_fb"]) | \
        (m["reason"] != m["reason_fb"])
    changed = m[differs].assign(on_fill_bar=lambda d: d["exit_time_fb"] == d["entry_time"])
    both = set(zip(m["instrument"], m["entry_time"]))
    return {"changed": changed, "same": int((~differs).sum()),
            "only_off": off[[k not in both for k in zip(off["instrument"], off["entry_time"])]],
            "only_on": on[[k not in both for k in zip(on["instrument"], on["entry_time"])]]}


def risk_sizing(sleeve: pd.DataFrame, res, by_risk: pd.DataFrame) -> dict:
    """What sizing by risk changes (phase 3, §9): the prices don't depend on the size, so both runs take the same
    trades, but for a setup whose size rounds to 0 shares (`zero`). `short`: the entries that cost more than the
    sleeve (a stop so close that $100 at risk is more than $10,000 of stock)."""
    keys = ["instrument", "entry_time"]
    m = sleeve.merge(by_risk, on=keys, suffixes=("", "_risk"))
    same = (m["entry_price"] == m["entry_price_risk"]) & (m["exit_price"] == m["exit_price_risk"])
    return {"pairs": m, "same": int(same.sum()), "zero": int(res.bars["size_zero"].sum()),
            "short": int(res.bars["cash_short"].sum())}


# =============================================================================
# Report
# =============================================================================
def main() -> None:
    import io

    class Tee(io.TextIOBase):
        def __init__(self, stream):
            self.stream, self.buf = stream, io.StringIO()

        def write(self, s):
            self.stream.write(s)
            self.buf.write(s)
            return len(s)

    tee = Tee(sys.stdout)
    say = lambda s="": print(s, file=tee, flush=True)  # noqa: E731
    t0 = time.time()
    b5 = FS.load("5m")
    splits = FS.Splits.load(os.path.join(FS.DATA, "splits.csv"))
    ses = FS.Sessions(b5, splits)
    say("THE BULL FLAG WITH THE VIDEO'S BUY-STOP (design 0036, phases 1 to 3), on the bull-flag study's data")
    say(f"   a buy stop at the last flag candle's high, decided at its close, good for {EXPIRE} candle; stop, target, "
        "sizing, costs and stock filter as the study's, read at the decision candle")
    heads = []
    for tf, minutes in FS.TIMEFRAMES.items():
        bars = b5 if tf == "5m" else FS.load("1m")
        first = None
        if tf == "1m":
            _, _, d = FS.ny(bars.index.get_level_values(0))
            first = sorted(set(d))[1]
        long, _ = FS.eligible_panel(FS.stock_days(bars, minutes, ses, first_day=first))
        days = sorted({pd.Timestamp(x) for x in FS.ny(bars.index.get_level_values(0))[2]})
        days = [d for d in days if d.date() >= first] if tf == "1m" else days[FS.RVOL_DAYS:]
        all_days = pd.DatetimeIndex(days)
        say(f"\n=== {tf} bars: {all_days[0]:%Y-%m-%d} to {all_days[-1]:%Y-%m-%d}, {len(all_days)} trading days, "
            f"{long.index.get_level_values('instrument').nunique():,} eligible stock-days ===")
        for variant in FS.VARIANTS:
            placed = int(make_scanner(variant).backtest(long[INPUTS])["place"].fillna(0).sum())
            setups = int(FS.make_scanner(variant).backtest(long[FS.INPUTS])["setup"].fillna(0).sum())
            row = {"tf": tf, "variant": variant}
            for c in FS.COSTS:
                study = FS.summarize(FS.backtest(long, variant, c), long, all_days, setups)
                res = backtest(long, variant, c)
                mine = FS.summarize(res, long, all_days, placed)
                row[c] = (study["stats"], mine["stats"])
                say(f"   {variant:<16} costs {c:<9} buy-stops placed {placed:,}: {FS.fmt(mine['stats'])}")
                if c == "none":
                    cmp = compare(study["trades"], mine["trades"], long)
                    row["cmp"] = cmp
                    say(f"      trades both runs take: {len(cmp['pairs'])} (the study {len(study['trades'])}, the "
                        f"buy-stop {len(mine['trades'])}); the buy-stop filled at the study's price for the video's "
                        f"order on {cmp['same_fill']} of them")
                    say(f"      next open vs the buy-stop on those trades: median {cmp['median_run_R']:+.2f} R (mean "
                        f"{cmp['mean_run_R']:+.2f} R); the study's own estimate on the same trades "
                        f"{cmp['median_study_R']:+.2f} R")
                    for name, part in (("only the study (next open)", cmp["only_next_open"]),
                                       ("only the buy-stop", cmp["only_buy_stop"])):
                        rs = ", ".join(f"{r:+.1f}" for r in sorted(part["R"].dropna())) if len(part) else "none"
                        say(f"      trades {name}: {len(part)}; their R: {rs}")
                    on = FS.summarize(backtest(long, variant, c, fill_bar=True), long, all_days, placed)
                    fb = fill_bar_changes(mine["trades"], on["trades"])
                    ch = fb["changed"]
                    say(f"      with exits_on_fill_bar=True (TradingView's rule): {fb['same']} trades exit as "
                        f"before, {len(ch)} differently ({int(ch['on_fill_bar'].sum())} on their breakout candle), "
                        f"their R {ch['R'].sum():+.1f} before and {ch['R_fb'].sum():+.1f} after; trades only "
                        f"without it {len(fb['only_off'])}, only with it {len(fb['only_on'])}; "
                        f"{FS.fmt(on['stats'])}")
                sized = backtest(long, variant, c, by_risk=True)
                by = FS.summarize(sized, long, all_days, placed)
                rs = risk_sizing(mine["trades"], sized, by["trades"])
                shares = by["trades"]["qty"]
                say(f"      ${RISK:,.0f} at risk a trade, in whole shares fixed at the decision: {rs['same']} trades "
                    f"at the same prices, {rs['zero']} setups too small for a share, {rs['short']} entries dearer "
                    f"than the sleeve; median {shares.median() if len(shares) else 0:,.0f} shares; "
                    f"{FS.fmt(by['stats'])}")
            heads.append(row)
    say(f"\nWeir runtime warnings: {'; '.join(sorted(backtest.warnings)) or 'none'}")
    say("\nHEADLINE (Sharpe, no costs / 1c per share / 0.2% per side): the study's next open, then the buy-stop")
    say(f"   {'timeframe':<10}{'variant':<22}{'trades':>14}{'win':>12}{'avg R':>14}{'P&L':>20}"
        f"{'Sharpe none':>16}{'1c/sh':>14}{'0.2%':>14}")
    for r in heads:
        (a0, b0), (a1, b1), (a2, b2) = (r[c] for c in FS.COSTS)
        say(f"   {r['tf']:<10}{r['variant']:<22}{a0['trades']:>6} / {b0['trades']:<6}{a0['win']:>4.0f}% / "
            f"{b0['win']:>3.0f}%{a0['avg_R']:>+6.2f} / {b0['avg_R']:<+6.2f}{a0['pnl']:>+9,.0f} / {b0['pnl']:<+9,.0f}"
            f"{a0['sharpe']:>+7.2f} / {b0['sharpe']:<+6.2f}{a1['sharpe']:>+6.2f} / {b1['sharpe']:<+6.2f}"
            f"{a2['sharpe']:>+6.2f} / {b2['sharpe']:<+6.2f}")
    say(f"\n(total run time {(time.time() - t0) / 60:.0f} min)")
    with open(os.path.join(HERE, "results.txt"), "w", encoding="utf-8") as f:
        f.write(tee.buf.getvalue())


if __name__ == "__main__":
    main()
