"""The hand-written trade simulators the case study used before Weir had an
order layer (#14). They are kept as test oracles: `tests/test_orders.py`
checks that the built-in broker reproduces their equity curves bit for bit
and their trades.

MPL-2.0, like strategies.py (see there for the original scripts' authors).
"""

import math
import numbers
import os
import sys
from fractions import Fraction

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from strategies import (NAN, N_SEQ, atr_trend, cols, ewo_signal, momentum_sequence,  # noqa: E402
                        trend_targets)
from weir import Ratio, Time, fillna, lag, local_date, signal, weekday, where  # noqa: E402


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


def run_atr_trend(df, *, slip=2.0, comm=0.0004, capital=10_000.0):
    c = cols(df, "open", "high", "low", "close")
    o, h, l, cl = c["open"], c["high"], c["low"], c["close"]
    trend = atr_trend.backtest(high=h, low=l, close=cl)
    n = len(cl)
    tp_pct, sl_pct = trend_targets(df)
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


def run_ut_bot(df, *, slip=0.0, comm=0.0, capital=10_000.0, pct=100.0):
    """UT Bot's strategy rules, written for this oracle (it never had an old
    simulator). The signal is ut_bot.pine_reference, the line-by-line Pine
    transcription, not the Weir port. Buy -> be long, sell -> be short, at the
    next open; an opposite signal closes and reopens at the same open, a
    same-side one is ignored. `pct` percent of equity (cash) per entry; a
    commission of `comm` times notional and `slip` against the trader per fill."""
    from ut_bot import pine_reference

    c = cols(df, "open", "high", "low", "close")
    o, cl = c["open"], c["close"]
    sig = pine_reference(c["high"], c["low"], cl)
    frac = pct / 100.0
    n = len(cl)
    cash, pos, avg, entry_comm, pending, eq, trades = capital, 0.0, NAN, 0.0, 0, np.empty(n), []
    for i in range(n):
        if pending:                                   # market order at this open
            if pos:                                   # reverse: close the old position first
                px_out = o[i] - (1 if pos > 0 else -1) * slip
                pnl = pos * (px_out - avg) - abs(pos) * px_out * comm
                cash += pnl
                trades.append(pnl - entry_comm)       # net of both commissions
            px_in = o[i] + pending * slip
            pos = pending * (frac * cash / px_in)
            entry_comm = abs(pos) * px_in * comm
            cash -= entry_comm
            avg, pending = px_in, 0
        if sig[i] and (pos == 0 or (pos > 0) != (sig[i] > 0)):
            pending = int(sig[i])
        eq[i] = cash + (pos * (cl[i] - avg) if pos else 0.0)
    return pd.Series(eq, index=df.index), np.array(trades), capital


def run_momentum(df, *, point_value=20.0, tick=0.25, comm=2.50, capital=50_000.0, rr=1.5, override=None,
                 round_levels=False):
    """Run the original float simulation, or the independent on-grid order model.

    With ``round_levels``, prices are tick counts and the target, a sell limit,
    rounds up as TradingView's broker does (design 0002, D7). The stop is a
    lagged low, already on the grid."""
    c = cols(df, "open", "high", "low", "close")
    o, h, l, cl = c["open"], c["high"], c["low"], c["close"]
    setup = momentum_sequence.backtest(open=o, high=h, low=l, close=cl)
    main_low = np.concatenate([np.full(N_SEQ, NAN), l[:-N_SEQ]])
    if override is not None:                   # random-entry control: (setup flags, stop levels)
        setup, main_low = override
    slip = tick
    if round_levels:
        grid = Fraction(str(tick))
        p, q = grid.numerator, grid.denominator
        o, h, l, cl, main_low = (np.rint((np.asarray(col, dtype=float) * q) / p) for col in (o, h, l, cl, main_low))
        slip = 1

        def price(count):
            return (int(count) * p) / q if math.isfinite(count) else NAN

        def target(c, stop):
            if not math.isfinite(stop):
                return NAN
            if isinstance(rr, numbers.Integral):
                return int(c) + (int(c) - int(stop)) * rr
            # A long's target is a sell limit, reached by a rise: round up, unless
            # float noise left it within 2^-36 (relative, at most 1/16 tick) of the grid.
            y = ((price(c) + price(int(c) - int(stop)) * rr) * q) / p
            nearest = math.floor(y) + (y - math.floor(y) >= 0.5)
            if abs(y - nearest) <= min(abs(nearest) * 2.0 ** -36, 1 / 16):
                return nearest
            return math.ceil(y)

        def move(a, b):
            return (point_value * ((int(a) - int(b)) * p)) / q
    else:
        def target(c, stop):
            return c + (c - stop) * rr

        def move(a, b):
            return (a - b) * point_value
    n = len(cl)
    cash, pos, avg, pending, levels, eq, trades = capital, 0, NAN, None, None, np.empty(n), []
    for i in range(n):
        if round_levels and np.isnan([o[i], h[i], l[i], cl[i]]).any():
            eq[i] = NAN
            continue
        if pending is not None:
            avg, levels, pending, pos = o[i] + slip, pending, None, 1
            cash -= comm
            entry_cash, levels_active = cash, False
        elif pos and levels_active:
            fill = tv_exit_fill(1, o[i], h[i], l[i], levels[0], levels[1])
            if fill is not None:
                px = fill - slip
                pnl = move(px, avg) - comm
                cash += pnl
                trades.append(pnl - comm if round_levels else cash - entry_cash - comm)
                pos, avg = 0, NAN
        if pos:
            levels_active = True               # exit order placed at this close, live from next bar
        elif pending is None and setup[i] == 1.0:
            sl = main_low[i]
            pending = (sl, target(cl[i], sl))
        eq[i] = cash + (move(cl[i], avg) if pos else 0.0)
    return pd.Series(eq, index=df.index), np.array(trades), capital


@signal
def tasc_calendar(t: Time) -> {"first": Ratio, "weekday": Ratio}:
    """1 on the first bar of each New York day (and on the very first bar), and
    the New York weekday (0 = Monday)."""
    ny = "America/New_York"
    d = local_date(t, ny)
    return {"first": fillna(where(d != lag(d, 1), 1.0, 0.0), 1.0), "weekday": weekday(t, ny)}


def run_tasc(df, *, slip=0.0, capital=1_000.0):
    """TASC's orders as the case study first ran them, in a loop. Its "last bar
    of the day" reads the next row (lookahead, kept here as the oracle)."""
    o, h, l, cl = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    cal = tasc_calendar.backtest(df)
    first, dow = cal["first"].to_numpy() == 1.0, cal["weekday"].to_numpy()
    # Python: "the last bar of the day" means the *next* bar starts a new day. That reads
    # the future, so Weir rejects it; its clock-based form (bar end >= session close) is #3 phase 3.
    day = df.index.tz_convert("America/New_York").normalize()
    last = np.r_[day[1:] != day[:-1], True]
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
