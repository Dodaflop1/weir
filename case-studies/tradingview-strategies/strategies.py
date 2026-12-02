"""Four popular TradingView strategies, re-tested with Weir.

    python fetch_data.py      # once: downloads price data into ./data
    python strategies.py      # ~10 s; prints the results in results.txt

The strategy logic is reimplemented from these open-source TradingView scripts,
published under the Mozilla Public License 2.0; this file is therefore also
MPL-2.0 (https://mozilla.org/MPL/2.0/), unlike the MIT-licensed rest of Weir:
  - "ATR Trend Strategy with Moving Average | Fixed TP/SL version" by lahonglam
  - "EWO,RSI advanced Signals Strategy - Exhaustion Filter" by Pridarasx
  - "Momentum Sequence Strategy+ [Herman]" by helmans13
  - "TASC 2026.03 One Percent A Week" by PineCodersTASC (article by Dion Kurczek)

Signals (everything indicator-based) are Weir programs. Order handling mirrors
TradingView's broker emulator: market orders fill at the next bar's open,
exit orders become active the bar after they are placed, gaps fill at the
open, and when a bar touches both stop and target the path is assumed to go
to whichever extreme is nearer the open first.

Pieces Weir cannot express yet (calendar logic, and arrays of past trades)
run in small Python loops and are marked as such. Recursive state such as
EWO's oversold latch is a Weir `scan`.
"""

import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from weir import (Notional, Price, Ratio, Volume, ema, ffill, fillna, lag, maximum, rolling_max,  # noqa: E402
                  rolling_mean, rolling_sum, scan, signal, where)

NAN = float("nan")


def load(name):
    df = pd.read_csv(os.path.join(HERE, "data", f"{name}.csv"), index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df.dropna(subset=["open", "high", "low", "close"])


def cols(df, *names):
    return {n: df[n].to_numpy(dtype=float) for n in names}


def rma(x, n):  # Pine ta.rma (Wilder): alpha = 1/n  <=>  ema span 2n-1
    return ema(x, 2 * n - 1)


def true_range(high, low, close):
    pc = lag(close, 1)
    return maximum(maximum(high - low, abs(high - pc)), abs(pc - low))


def flag(b):  # Bool series -> 1.0 / 0.0 (NaN while warming up)
    return where(b, 1.0, 0.0)


# =============================================================================
# 1. ATR Trend Strategy with Moving Average (lahonglam) - BTC/USD 15m
# =============================================================================
@signal
def atr_trend(high: Price, low: Price, close: Price) -> Ratio:
    """Trend state: +1 / -1 once price holds beyond MA +/- 3 ATR for exactly 2 bars
    (Pine: ta.barssince(not raw) == 2), carried forward until the opposite confirms."""
    ma = lag(ema(close, 100), 1)
    atr = lag(rma(true_range(high, low, close), 7), 1)
    upper, lower = ma + 3.0 * atr, ma - 3.0 * atr
    up_raw, dn_raw = high > upper, low < lower
    up_ok = up_raw & lag(up_raw, 1) & ~lag(up_raw, 2)
    dn_ok = dn_raw & lag(dn_raw, 1) & ~lag(dn_raw, 2)
    event = where(dn_ok, -1.0, where(up_ok, 1.0, NAN))   # down is checked last in Pine, so it wins
    return fillna(ffill(event), 0.0)


@signal
def atr_band_atr(high: Price, low: Price, close: Price) -> Price:
    """ATRval (the previous bar's 7-period ATR), used by the trend analytics."""
    return lag(rma(true_range(high, low, close), 7), 1)


def tv_exit_fill(side, o, h, l, stop, limit):
    """TradingView broker emulator for one bar with an active stop and/or limit.
    Returns the fill price or None."""
    has_s, has_l = stop is not None and math.isfinite(stop), limit is not None and math.isfinite(limit)
    if side > 0:
        if has_s and o <= stop:
            return o
        if has_l and o >= limit:
            return o
        hit_s, hit_l = has_s and l <= stop, has_l and h >= limit
    else:
        if has_s and o >= stop:
            return o
        if has_l and o <= limit:
            return o
        hit_s, hit_l = has_s and h >= stop, has_l and l <= limit
    if hit_s and hit_l:
        high_first = (h - o) < (o - l)        # open nearer the high: O -> H -> L -> C
        if side > 0:
            return limit if high_first else stop
        return stop if high_first else limit
    if hit_s:
        return stop
    if hit_l:
        return limit
    return None


def percentile(sorted_vals, p):
    if not sorted_vals:
        return NAN
    idx = (len(sorted_vals) - 1) * p
    lo, hi = math.floor(idx), math.ceil(idx)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def run_atr_trend(df, *, slip=2.0, comm=0.0004, capital=10_000.0):
    c = cols(df, "open", "high", "low", "close")
    o, h, l, cl = c["open"], c["high"], c["low"], c["close"]
    trend = atr_trend.backtest(high=h, low=l, close=cl)
    atrv = atr_band_atr.backtest(high=h, low=l, close=cl)
    n = len(cl)
    # --- Python: trend analytics (Pine arrays + percentiles; Weir has no arrays) ---
    mfe_arr, mae_arr = [], []
    start = hi_p = lo_p = mfe = mae = NAN
    tbars = 0
    tp_pct, sl_pct = np.full(n, NAN), np.full(n, NAN)
    for i in range(n):
        t, tp = trend[i], (trend[i - 1] if i else 0.0)
        if (tp == 1 and t != 1) or (tp == -1 and t != -1):          # trend ended
            if start == start:
                if mfe / start > 0:
                    mfe_arr.append(mfe / start * 100)
                if mae / start > 0:
                    mae_arr.append(mae / start * 100)
                mfe_arr, mae_arr = mfe_arr[-500:], mae_arr[-500:]
        if (t == 1 and tp != 1) or (t == -1 and tp != -1):          # trend started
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
        tp_pct[i] = percentile(sorted(mfe_arr), 0.7)
        sl_pct[i] = percentile(sorted(mae_arr), 0.7)
    # --- trading ---
    cash, pos, avg, eq = capital, 0.0, NAN, np.empty(n)
    pending, exit_lv, trades = None, None, []
    for i in range(n):
        if pending is not None:                                  # market order fills at this open
            side = pending
            px = o[i] + side * slip
            qty = 0.10 * cash / px
            entry_cash = cash
            cash -= qty * px * comm
            pos, avg, pending = side * qty, px, None
        if pos and exit_lv is not None:
            side = 1 if pos > 0 else -1
            fill = tv_exit_fill(side, o[i], h[i], l[i], exit_lv[0], exit_lv[1])
            if fill is not None:
                px = fill - side * slip
                pnl = pos * (px - avg) - abs(pos) * px * comm
                cash += pnl
                trades.append(cash - entry_cash)  # net of both commissions
                pos, avg, exit_lv = 0.0, NAN, None
        # bar close: decide orders for the next bar
        bp = trend[i] if (i and trend[i] != trend[i - 1] and trend[i] in (1.0, -1.0)) else 0.0
        if pos == 0 and pending is None and bp:
            pending = int(bp)
        if pos:
            side = 1 if pos > 0 else -1
            tpv, slv = tp_pct[i], sl_pct[i]
            if tpv == tpv and slv == slv:
                exit_lv = (avg * (1 - side * slv / 100), avg * (1 + side * tpv / 100))  # (stop, limit)
        eq[i] = cash + (pos * (cl[i] - avg) if pos else 0.0)
    return pd.Series(eq, index=df.index), np.array(trades), capital


# =============================================================================
# 2. EWO, RSI advanced Signals Strategy - Exhaustion Filter (Pridarasx)
# =============================================================================
@signal
def ewo_signal(high: Price, low: Price, close: Price, volume: Volume) -> Ratio:
    """+1 = go long, -1 = go short, 0 = no new signal this bar.

    Buy: RSI crosses up 40, MFI > 30, EWO rising, volume OK, and either the
    close breaks the prior 10-bar high or the 'oversold zone' latch is set
    (armed by RSI < 30, disarmed when a buy fires). Sell: RSI crosses down 60,
    MFI < 70, EWO falling, volume OK. Only one signal per leg."""
    hl2 = (high + low) / 2.0
    ewo = rolling_mean(hl2, 5) - rolling_mean(hl2, 34)
    move = close - lag(close, 1)
    gain, loss = rma(maximum(move, 0.0), 14), rma(maximum(-move, 0.0), 14)
    rsi = where(gain + loss > 0.0, 100.0 * gain / (gain + loss), 0.0)
    tp = (high + low + close) / 3.0
    dtp = tp - lag(tp, 1)
    mf = tp * volume
    up_mf = rolling_sum(where(dtp > 0.0, mf, 0.0), 14)
    dn_mf = rolling_sum(where(dtp < 0.0, mf, 0.0), 14)
    mfi = 100.0 - 100.0 / (1.0 + up_mf / dn_mf)
    vol_ok = volume > 0.8 * rolling_mean(volume, 20)
    ewo_up, ewo_dn = ewo > lag(ewo, 1), ewo < lag(ewo, 1)
    cross_up = (rsi > 40.0) & (lag(rsi, 1) <= 40.0)
    cross_dn = (rsi < 60.0) & (lag(rsi, 1) >= 60.0)
    buy_core = cross_up & (mfi > 30.0) & ewo_up & vol_ok
    breakout = close > lag(rolling_max(high, 10), 1)
    sell = cross_dn & (mfi < 70.0) & ewo_dn & vol_ok
    oversold = rsi < 30.0

    # The latch and the one-signal-per-leg rule are recursive state: a scan.
    # State: the latch, the side of the last signal, and this bar's action.
    def step(zone, last, _action):
        zone = zone | oversold
        buy = buy_core & (breakout | zone)
        zone = zone & ~buy                    # a buy uses up the latch
        go_long = buy & (last != 1.0)
        last = where(go_long, 1.0, last)
        go_short = sell & (last != -1.0)      # a sell on the same bar wins
        last = where(go_short, -1.0, last)
        return zone, last, where(go_short, -1.0, where(go_long, 1.0, 0.0))

    _zone, _last, action = scan((False, 0.0, 0.0), step)
    return fillna(action, 0.0)  # NaN while the indicators warm up


def run_ewo(df, *, slip=0.0, capital=10_000.0):
    c = cols(df, "open", "high", "low", "close", "volume")
    o, cl = c["open"], c["close"]
    desired = ewo_signal.backtest(high=c["high"], low=c["low"], close=cl, volume=c["volume"])
    n = len(cl)
    # --- trading: always-in reversal, fills at next open, fixed $capital notional ---
    cash, pos, avg, pending, eq, trades = capital, 0.0, NAN, 0, np.empty(n), []
    for i in range(n):
        if pending:
            px_in = o[i] + pending * slip
            if pos:  # close the old position at the same open
                px_out = o[i] - (1 if pos > 0 else -1) * slip
                pnl = pos * (px_out - avg)
                cash += pnl
                trades.append(pnl)
            pos, avg, pending = pending * capital / px_in, px_in, 0
        if desired[i] and (pos == 0 or (pos > 0) != (desired[i] > 0)):
            pending = int(desired[i])
        eq[i] = cash + (pos * (cl[i] - avg) if pos else 0.0)
    return pd.Series(eq, index=df.index), np.array(trades), capital


# =============================================================================
# 3. Momentum Sequence Strategy+ (Herman) - NQ futures, long only
# =============================================================================
N_SEQ = 5


@signal
def momentum_sequence(open: Price, high: Price, low: Price, close: Price) -> Ratio:
    """1 = long setup: a bearish 'main' candle 5 bars ago, then 5 bullish candles,
    each closing higher than the last and all staying above the main candle's low."""
    main_low = lag(low, N_SEQ)
    ok = lag(close, N_SEQ) < lag(open, N_SEQ)
    for i in range(N_SEQ):
        ci, oi, li = (close, open, low) if i == 0 else (lag(close, i), lag(open, i), lag(low, i))
        ok = ok & (ci > oi) & (li > main_low)
        if i < N_SEQ - 1:
            ok = ok & (ci > lag(close, i + 1))
    return flag(ok)


def run_momentum(df, *, point_value=20.0, tick=0.25, comm=2.50, capital=50_000.0, rr=1.5, override=None):
    c = cols(df, "open", "high", "low", "close")
    o, h, l, cl = c["open"], c["high"], c["low"], c["close"]
    setup = momentum_sequence.backtest(open=o, high=h, low=l, close=cl)
    main_low = np.concatenate([np.full(N_SEQ, NAN), l[:-N_SEQ]])
    if override is not None:                   # random-entry control: (setup flags, stop levels)
        setup, main_low = override
    n = len(cl)
    cash, pos, avg, pending, levels, eq, trades = capital, 0, NAN, None, None, np.empty(n), []
    for i in range(n):
        if pending is not None:
            avg, levels, pending, pos = o[i] + tick, pending, None, 1
            cash -= comm
            entry_cash, levels_active = cash, False
        elif pos and levels_active:
            fill = tv_exit_fill(1, o[i], h[i], l[i], levels[0], levels[1])
            if fill is not None:
                px = fill - tick
                pnl = (px - avg) * point_value - comm
                cash += pnl
                trades.append(cash - entry_cash - comm)
                pos, avg = 0, NAN
        if pos:
            levels_active = True               # exit order placed at this close, live from next bar
        elif pending is None and setup[i] == 1.0:
            sl = main_low[i]
            pending = (sl, cl[i] + (cl[i] - sl) * rr)
        eq[i] = cash + ((cl[i] - avg) * point_value if pos else 0.0)
    return pd.Series(eq, index=df.index), np.array(trades), capital


# =============================================================================
# 4. TASC 2026.03 One Percent A Week (PineCodersTASC) - TQQQ
#    Calendar rules only: Python (Weir has no timestamps yet - roadmap issue #3)
# =============================================================================
def run_tasc(df, *, slip=0.0, capital=1_000.0):
    o, h, l, cl = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    ny = df.index.tz_convert("America/New_York")
    day = ny.normalize()
    first = np.r_[True, day[1:] != day[:-1]]
    last = np.r_[day[1:] != day[:-1], True]
    dow = ny.dayofweek.to_numpy()
    n = len(cl)
    cash, qty, avg, eq, trades = capital, 0.0, NAN, np.empty(n), []
    entry_limit = None          # resting limit buy
    exit_limit = None           # resting limit sell (profit target or break-even)
    send_pt = be_sent = False
    for i in range(n):
        # --- intrabar fills (orders placed on earlier bars) ---
        filled_now = False
        if qty == 0 and entry_limit is not None and l[i] <= entry_limit:
            px = min(o[i], entry_limit) + slip
            qty, avg, entry_limit, filled_now = 0.10 * cash / px, px, None, True
            entry_cash = cash
        elif qty and exit_limit is not None and h[i] >= exit_limit:
            px = max(o[i], exit_limit) - slip
            cash += qty * (px - avg)
            trades.append(cash - entry_cash)
            qty, avg, exit_limit = 0.0, NAN, None
            filled_now = True
        # --- bar-close logic, in the script's order ---
        if dow[i] == 0 and first[i]:                       # Monday, first regular bar
            entry_limit = o[i] * 0.99
        if qty and filled_now:
            send_pt, be_sent = True, False
        if send_pt and first[i] and not be_sent and qty:
            exit_limit, send_pt = avg * 1.01, False
        if qty and l[i] < avg * 0.995 and not be_sent:
            exit_limit, be_sent = avg, True
        if dow[i] == 4 and qty and last[i]:                # Friday close: flat immediately
            px = cl[i] - slip
            cash += qty * (px - avg)
            trades.append(cash - entry_cash)
            qty, avg, exit_limit = 0.0, NAN, None
        eq[i] = cash + (qty * (cl[i] - avg) if qty else 0.0)
    return pd.Series(eq, index=df.index), np.array(trades), capital


# =============================================================================
# Statistics
# =============================================================================
def stats(eq, trades, capital, periods=252, freq="B"):
    daily = eq.resample(freq).last().ffill().dropna()
    r = daily.pct_change().dropna()
    r = r[np.isfinite(r)]
    sr_d = r.mean() / r.std(ddof=1) if r.std(ddof=1) > 0 else NAN
    sr = sr_d * math.sqrt(periods)
    se = math.sqrt((1 + 0.5 * sr_d ** 2) / max(1, len(r))) * math.sqrt(periods)
    wins, losses = trades[trades > 0], trades[trades <= 0]
    dd = (daily / daily.cummax() - 1).min()
    return {"sharpe": sr, "lo": sr - 1.96 * se, "hi": sr + 1.96 * se, "ret": (eq.iloc[-1] / capital - 1) * 100,
            "dd": dd * 100, "n": len(trades), "win": len(wins) / max(1, len(trades)) * 100,
            "pf": wins.sum() / abs(losses.sum()) if losses.sum() else float("inf"),
            "years": (eq.index[-1] - eq.index[0]).days / 365.25}


def halves(eq, trades, capital, **kw):
    mid = eq.index[0] + (eq.index[-1] - eq.index[0]) / 2
    a, b = eq[eq.index < mid], eq[eq.index >= mid]
    return stats(a, trades[:0], capital, **kw)["sharpe"], stats(b / b.iloc[0] * capital, trades[:0], capital, **kw)["sharpe"]


def show(label, res, **kw):
    s = stats(*res, **kw)
    h1, h2 = halves(*res, **kw)
    print(f"   {label}")
    print(f"      Sharpe {s['sharpe']:+.2f} (95% CI {s['lo']:+.2f} to {s['hi']:+.2f}) | return {s['ret']:+.1f}% over "
          f"{s['years']:.1f} yrs | max DD {s['dd']:.1f}% | {s['n']} trades, win {s['win']:.0f}%, PF {s['pf']:.2f} | "
          f"halves {h1:+.2f} / {h2:+.2f}")
    return s


def parity(sig, **arrays):
    live = sig.live()
    names = [n for n, _ in sig.inputs]
    rows = zip(*[arrays[n] for n in names])
    ticks = np.array([live.update(*r) for r in rows])
    return np.array_equal(ticks, sig.backtest(**arrays), equal_nan=True)


def main():
    out = {}
    print("1. ATR TREND STRATEGY WITH MA  (TradingView: BTC/USD 15m, +9.6%, 53 trades, PF 2.61)")
    btc = load("BTCUSDT_15m")
    out["atr"] = show("Binance BTC/USDT 15m, script's own costs (0.04% commission, 2-tick slippage)",
                      run_atr_trend(btc), periods=365, freq="D")
    show("same, no costs", run_atr_trend(btc, slip=0.0, comm=0.0), periods=365, freq="D")

    print("\n2. EWO/RSI EXHAUSTION FILTER  (TradingView: ASX 200 1h, +12.2%, 91 trades, PF 1.44)")
    spy = load("SPY_1h")
    out["ewo"] = show("SPY 1h (Yahoo has no ASX volume), no costs as published", run_ewo(spy))
    show("SPY 1h, + 1 cent slippage per fill", run_ewo(spy, slip=0.01))

    print("\n3. MOMENTUM SEQUENCE STRATEGY+  (TradingView: NQ 1m, +23.8%, 84 trades, PF 1.37)")
    nq5, nq1h = load("NQ_5m"), load("NQ_1h")
    show("NQ futures 5m, last 60 days, script's own costs ($2.50/contract + 1 tick)", run_momentum(nq5))
    out["mom"] = show("NQ futures 1h, 2.4 years, script's own costs", run_momentum(nq1h))
    # Control: same number of entries, same stop distances, same 1.5R targets, random timing
    c = cols(nq1h, "open", "high", "low", "close")
    setup = momentum_sequence.backtest(**{k: c[k] for k in ("open", "high", "low", "close")})
    idx = np.flatnonzero(setup == 1.0)
    risk = c["close"][idx] - np.concatenate([np.full(N_SEQ, NAN), c["low"][:-N_SEQ]])[idx]
    rng, sims = np.random.default_rng(1), []
    for _ in range(300):
        pick = rng.choice(np.arange(300, len(setup) - 1), size=len(idx), replace=False)
        fake, stops = np.zeros(len(setup)), np.full(len(setup), NAN)
        fake[pick] = 1.0
        stops[pick] = c["close"][pick] - rng.choice(risk, size=len(pick))
        sims.append(stats(*run_momentum(nq1h, override=(fake, stops)))["sharpe"])
    sims = np.array(sims)
    pct = (sims < out["mom"]["sharpe"]).mean() * 100
    bh = stats(nq1h["close"] / nq1h["close"].iloc[0] * 50_000, np.array([]), 50_000)["sharpe"]
    print(f"      control: random entries (300 runs) Sharpe median {np.median(sims):+.2f}, "
          f"middle 90% {np.percentile(sims, 5):+.2f} to {np.percentile(sims, 95):+.2f}; "
          f"the strategy beats {pct:.0f}% of them | buy-and-hold NQ Sharpe {bh:+.2f}")

    print("\n4. TASC ONE PERCENT A WEEK  (TradingView: TQQQ 15m, +13.3%, 250 trades, PF 2.85)")
    tq = load("TQQQ_1h")
    out["tasc"] = show("TQQQ 1h, no costs as published", run_tasc(tq))
    show("TQQQ 1h, + 1 cent slippage per fill", run_tasc(tq, slip=0.01))

    print("\nWEIR CHECKS")
    for name, sig, df, need in [("atr_trend", atr_trend, btc, ("high", "low", "close")),
                                ("ewo_signal", ewo_signal, spy, ("high", "low", "close", "volume")),
                                ("momentum_sequence", momentum_sequence, nq1h, ("open", "high", "low", "close"))]:
        ok = parity(sig, **cols(df, *need))
        print(f"   {name}: compiled ({sum(1 for _ in sig.ir.walk())} nodes, no lookahead), live == backtest bit for bit: {ok}")
    return out


if __name__ == "__main__":
    main()
