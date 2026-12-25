"""Five popular TradingView strategies, re-tested with Weir.

    python fetch_data.py      # once: downloads price data into ./data
    python strategies.py      # prints the results in results.txt

The strategy logic is reimplemented from these open-source TradingView scripts,
published under the Mozilla Public License 2.0; this file is therefore also
MPL-2.0 (https://mozilla.org/MPL/2.0/), unlike the MIT-licensed rest of Weir:
  - "ATR Trend Strategy with Moving Average | Fixed TP/SL version" by lahonglam
  - "EWO,RSI advanced Signals Strategy - Exhaustion Filter" by Pridarasx
  - "Momentum Sequence Strategy+ [Herman]" by helmans13
  - "TASC 2026.03 One Percent A Week" by PineCodersTASC (article by Dion Kurczek)
  - "UT Bot Alerts" by QuantNomad (the signal is in ut_bot.py)

Signals (everything indicator-based) are Weir programs, and so is the
trading: each strategy is a Weir `@strategy`, whose built-in broker follows
TradingView's broker emulator. Market orders fill at the next bar's open, exit
orders become active the bar after they are placed, gaps fill at the open,
and when a bar touches both stop and target the path is assumed to go to
whichever extreme is nearer the open first.

The one piece Weir cannot express yet (ATR Trend's arrays of past trends)
runs in a small Python loop and is marked as such. Recursive state such as
EWO's oversold latch is a Weir `scan`; TASC's calendar rules (Monday's first
bar, Friday's close) are Weir session rules, and its orders a resting limit
entry, a break-even target and a market-on-close exit. The hand-written simulators these
strategies used before the order layer existed are kept in
`reference_sims.py`, as test oracles.

Section 6 is a daily trend filter in three markets (design 0018): Weir's
`timeframe` against the usual pandas join, which looks ahead. Its NYSE and CME
calendars need `exchange_calendars` (pip install weir-signals[calendars]).
"""

import math
import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from weir import (Costs, Orders, Price, Ratio, Time, Trade, Volume, WeirWarning, contracts, ema, ffill,  # noqa: E402
                  fillna, from_entry, lag, limit, maximum, notional, percent_of_equity, rolling_max, rolling_mean,
                  rolling_sum, scan, session_close, session_open, signal, strategy, timeframe, weekday, where)
from weir.research import random_entry_control  # noqa: E402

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


def percentile(sorted_vals, p):
    if not sorted_vals:
        return NAN
    idx = (len(sorted_vals) - 1) * p
    lo, hi = math.floor(idx), math.ceil(idx)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def trend_targets(df, trend_signal=atr_trend):
    """The script's take-profit / stop-loss percentages: the 70th percentile of
    the favourable and adverse excursions of the last 500 trends.
    Python: Pine arrays and percentiles (Weir has no arrays). `trend_signal` is
    the trend state's signal: the script's, or another setting's (sweeps.py)."""
    c = cols(df, "high", "low", "close")
    h, l, cl = c["high"], c["low"], c["close"]
    trend = trend_signal.backtest(high=h, low=l, close=cl)
    n = len(cl)
    mfe_arr, mae_arr = [], []
    start = hi_p = lo_p = mfe = mae = NAN
    tbars = 0
    tp_pct, sl_pct = np.full(n, NAN), np.full(n, NAN)
    tp_now = sl_now = NAN        # the percentiles change only when a trend ends, so they are computed then
    for i in range(n):
        t, tp = trend[i], (trend[i - 1] if i else 0.0)
        if (tp == 1 and t != 1) or (tp == -1 and t != -1):          # trend ended
            if start == start:
                if mfe / start > 0:
                    mfe_arr.append(mfe / start * 100)
                if mae / start > 0:
                    mae_arr.append(mae / start * 100)
                mfe_arr, mae_arr = mfe_arr[-500:], mae_arr[-500:]
                tp_now, sl_now = percentile(sorted(mfe_arr), 0.7), percentile(sorted(mae_arr), 0.7)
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
        tp_pct[i], sl_pct[i] = tp_now, sl_now
    return tp_pct, sl_pct


def atr_trend_strategy(*, slip=2.0, comm=0.0004, capital=10_000.0):
    """10% of equity per trade; stop and target at the trend percentiles, measured
    from the fill and re-read every bar while both are known."""
    @strategy(size=percent_of_equity(10), costs=Costs(commission_pct=comm * 100, slippage=slip), capital=capital)
    def atr_trend_trades(open: Price, high: Price, low: Price, close: Price, tp_pct: Ratio, sl_pct: Ratio) -> Orders:
        trend = atr_trend(high, low, close)
        flip = (trend != lag(trend, 1)) & (abs(trend) == 1.0)
        return Orders(entry=where(flip, trend, 0.0), when_in_position="ignore",
                      stop=from_entry(-sl_pct / 100.0), target=from_entry(tp_pct / 100.0))

    return atr_trend_trades


def result(res):
    """A weir Result as the (equity, trade P&L, capital) triple `show` takes."""
    return res.equity, res.trades["pnl"].to_numpy(), res.capital


def run_atr_trend(df, *, slip=2.0, comm=0.0004, capital=10_000.0):
    tp_pct, sl_pct = trend_targets(df)
    return result(atr_trend_strategy(slip=slip, comm=comm, capital=capital).backtest(df, tp_pct=tp_pct, sl_pct=sl_pct))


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


def ewo_strategy(*, slip=0.0, capital=10_000.0):
    """Always in the market: an opposite signal reverses at the next open; a
    fixed $capital notional per entry."""
    @strategy(size=notional(capital), costs=Costs(slippage=slip), capital=capital)
    def ewo_trades(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
        return Orders(entry=ewo_signal(high, low, close, volume), when_in_position="reverse")

    return ewo_trades


def run_ewo(df, *, slip=0.0, capital=10_000.0):
    return result(ewo_strategy(slip=slip, capital=capital).backtest(df))


# =============================================================================
# 3. Momentum Sequence Strategy+ (Herman) - NQ futures, long only
# =============================================================================
N_SEQ = 5


def _momentum_sequence(open, low, close):
    main_low = lag(low, N_SEQ)
    ok = lag(close, N_SEQ) < lag(open, N_SEQ)
    for i in range(N_SEQ):
        ci, oi, li = (close, open, low) if i == 0 else (lag(close, i), lag(open, i), lag(low, i))
        ok = ok & (ci > oi) & (li > main_low)
        if i < N_SEQ - 1:
            ok = ok & (ci > lag(close, i + 1))
    return flag(ok)


@signal
def momentum_sequence(open: Price, high: Price, low: Price, close: Price) -> Ratio:
    """1 = long setup: a bearish 'main' candle 5 bars ago, then 5 bullish candles,
    each closing higher than the last and all staying above the main candle's low."""
    return _momentum_sequence(open, low, close)


def momentum_strategy(*, point_value=20.0, tick=0.25, comm=2.50, capital=50_000.0, rr=1.5, fixed_point=False):
    """One contract, long only. The stop is the main candle's low and the target
    rr times the risk, both fixed at the signal bar; one tick of slippage per fill."""
    P = Price(tick=tick) if fixed_point else Price
    costs = Costs(commission_per_unit=comm, slippage_ticks=1) if fixed_point else Costs(
        commission_per_unit=comm, slippage=tick)

    @strategy(size=contracts(1, point_value=point_value), costs=costs, capital=capital)
    def momentum_trades(open: P, high: P, low: P, close: P) -> Orders:
        stop = lag(low, N_SEQ)
        return Orders(entry=_momentum_sequence(open, low, close), stop=stop,
                      target=close + (close - stop) * rr, frozen=True)

    # the random-entry control: the same orders, with entries and stops given as data
    @strategy(size=contracts(1, point_value=point_value), costs=costs, capital=capital)
    def momentum_control(open: P, high: P, low: P, close: P, setup: Ratio, stop: P) -> Orders:
        return Orders(entry=setup, stop=stop, target=close + (close - stop) * rr, frozen=True)

    return momentum_trades, momentum_control


def run_momentum(df, **kw):
    return result(momentum_strategy(**kw)[0].backtest(df))


# =============================================================================
# 4. TASC 2026.03 One Percent A Week (PineCodersTASC) - TQQQ
#    Sessions are read from the clock (#3): the Friday exit fires on the bar
#    that ends at 16:00 New York time, never by peeking at the next row
# =============================================================================
NY = "America/New_York"


def tasc_strategy(*, slip=0.0, capital=1_000.0, bar="1h"):
    """Every Monday at the first bar of the session, a limit buy at 1% below that
    bar's open, resting until it fills (or next Monday's replaces it); 10% of
    equity. The profit target, 1% above the fill, is placed at the first bar of
    the next session. If price trades 0.5% below the fill, the target drops to
    the fill price (break-even) for the rest of the trade. Flat at Friday's
    close, at the close: a market-on-close exit, on the bar that ends at 16:00."""
    @strategy(size=percent_of_equity(10), costs=Costs(slippage=slip), capital=capital)
    def tasc_trades(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
        first = session_open(t, "09:30", NY)
        monday = first & (weekday(t, NY) == 0.0)
        friday_close = session_close(t, "16:00", NY, bar=bar) & (weekday(t, NY) == 4.0)
        return Orders(entry=where(monday, 1.0, 0.0), entry_type=limit(open * 0.99),
                      target=from_entry(where(first, 0.01, NAN)), breakeven=from_entry(-0.005),
                      exit_on_close=friday_close)

    return tasc_trades


def tasc_trade_strategy(*, slip=0.0, capital=1_000.0, bar="1h"):
    """`tasc_strategy` with the script's own logic: rules that read the trade (design 0036, phase 4) instead of
    `from_entry` levels. Pine keeps a "filled now" flag and moves the target itself: `trade.filled` and `trade.bars`
    say whether the entry has filled, `trade.worst` whether price has been 0.5% below it since. The two give the same
    trades and equity, bit for bit (tests/test_trade_state.py)."""
    @strategy(size=percent_of_equity(10), costs=Costs(slippage=slip), capital=capital)
    def tasc_trades(t: Time, open: Price, high: Price, low: Price, close: Price, trade: Trade) -> Orders:
        first = session_open(t, "09:30", NY)
        monday = first & (weekday(t, NY) == 0.0)
        friday_close = session_close(t, "16:00", NY, bar=bar) & (weekday(t, NY) == 4.0)
        in_trade = trade.filled | (trade.bars >= 1)
        dropped = trade.worst < trade.entry_price * 0.995
        target = where(dropped, trade.entry_price, where(first & in_trade, trade.entry_price * 1.01, NAN))
        return Orders(entry=where(monday, 1.0, 0.0), entry_type=limit(open * 0.99), target=target,
                      exit_on_close=friday_close)

    return tasc_trades


def run_tasc(df, *, slip=0.0, capital=1_000.0):
    return result(tasc_strategy(slip=slip, capital=capital).backtest(df))


# =============================================================================
# 5. UT Bot Alerts (QuantNomad), traded as its strategy version - BTC/USD 15m
#    The signal (the ATR trailing stop, a Weir `scan`) is in ut_bot.py
# =============================================================================
def ut_bot_strategy(*, slip=0.0, comm=0.0, capital=10_000.0, pct=100.0):
    """Always in the market once the first signal fires: a buy enters long and a
    sell enters short (`strategy.entry`), so an opposite signal reverses at the
    next open, and a repeated signal on the same side is ignored (Pine's default
    pyramiding = 0). No stop or target: the trailing stop is only the signal
    line, not an order.

    Choices the Pine script leaves open, or leaves at TradingView's defaults:
      - Sizing. The script sets none, so TradingView trades 1 contract on its
        $1,000,000 default capital. Here: `pct` percent of equity at each fill
        (100% by default, so returns read as an unleveraged, compounding account).
      - Costs. The script sets none (the published default); the report also
        runs it with the ATR Trend script's BTC costs.
      - Heikin Ashi input. Off by default, so the signal uses the plain close.
      - Warm-up. As in ut_bot.py, the ATR's Wilder average is seeded with its
        first value, not Pine's simple average of the first 10 bars, so the first
        few dozen bars' signals can differ from TradingView's.
    """
    from ut_bot import ut_bot  # here, not at the top: ut_bot.py imports this module

    costs = Costs(commission_pct=comm * 100, slippage=slip)

    @strategy(size=percent_of_equity(pct), costs=costs, capital=capital)
    def ut_bot_trades(open: Price, high: Price, low: Price, close: Price) -> Orders:
        return Orders(entry=ut_bot(high, low, close), when_in_position="reverse")

    return ut_bot_trades


def run_ut_bot(df, **kw):
    return result(ut_bot_strategy(**kw).backtest(df))


# =============================================================================
# 6. A daily trend filter in each market (design 0018, §7)
#    Weir's `timeframe` against the usual pandas join, on 24/7 crypto (BTC),
#    an exchange's sessions (SPY on NYSE) and futures sessions (NQ on CME)
# =============================================================================
# Each market: its data, calendar, base bar, Sharpe annualisation, and the study's costs for it.
# Every version trades 100% of equity, so the markets and buy-and-hold read alike. NQ's costs are the
# Momentum script's ($2.50 per contract and one 0.25 tick per fill): a contract is 20 index units, so
# $2.50 per contract is $0.125 per unit.
FILTER_MARKETS = {
    "BTC": dict(calendar="24/7", bar="15min", periods=365, freq="D",
                costs=Costs(commission_pct=0.04, slippage=2.0), cost_label="0.04% commission, 2-tick slippage"),
    "SPY": dict(calendar="XNYS", bar="1h", periods=252, freq="B",
                costs=Costs(slippage=0.01), cost_label="1 cent slippage per fill"),
    "NQ": dict(calendar="CMES", bar="1h", periods=252, freq="B",
               costs=Costs(commission_per_unit=2.50 / 20, slippage=0.25), cost_label="$2.50/contract + 1 tick"),
}
SMA_DAYS = 20


def daily_up(t, close, *, calendar, bar):
    """The filter: the last completed day's close is above its 20-day SMA. `day.last(close)` is held
    on every bar until the next day closes, on the bar whose end reaches the day's end (the 23:45 bar
    for a UTC day, 15:30 for an NYSE session, 15:00 Chicago time for a CME session)."""
    day = timeframe("1D", calendar=calendar, bar=bar, t=t)
    d_close = day.last(close)
    return d_close > rolling_mean(d_close, SMA_DAYS)     # a 20-day SMA: it steps once per completed day


def naive_daily_up(df):
    """THE BUG, the usual pandas join: daily closes from `resample("1D").last()` (UTC days, labelled
    by their start, 00:00), a 20-day SMA on them, reindexed onto the bars and forward-filled. Day D's
    close then appears on D's first bar, a whole day before it is known. On SPY and NQ the UTC day is
    not the session either. Empty days (weekends, holidays) are dropped before the SMA."""
    d_close = df["close"].resample("1D").last().dropna()
    up = (d_close > d_close.rolling(SMA_DAYS).mean()).astype(float)
    return up.reindex(df.index, method="ffill").fillna(0.0).to_numpy()


def daily_filter_strategy(market, version, *, costs=True):
    """Long while the filter is true, flat otherwise; orders fill at the next bar's open.
    version: "correct" (`timeframe`), "late" (the same filter one bar late: lagged one base bar, so it
    acts on the first bar after the day closed), or "naive" (the filter given as an input column)."""
    m = FILTER_MARKETS[market]
    deco = strategy(size=percent_of_equity(100), costs=m["costs"] if costs else None, capital=10_000.0)
    if version == "naive":
        def naive_filter(open: Price, high: Price, low: Price, close: Price, up: Ratio) -> Orders:
            return Orders(entry=where(up > 0.5, 1.0, 0.0), exit=up <= 0.5)
        return deco(naive_filter)

    def daily_filter(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
        up = flag(daily_up(t, close, calendar=m["calendar"], bar=m["bar"]))
        if version == "late":
            up = lag(up, 1, on="bar")
        return Orders(entry=where(up > 0.5, 1.0, 0.0), exit=up <= 0.5)
    return deco(daily_filter)


def run_daily_filter(market, df, version, *, costs=True):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)    # W0909 on Yahoo's half bars, see `straddling_bars`
        kw = {"up": naive_daily_up(df)} if version == "naive" else {}
        return daily_filter_strategy(market, version, costs=costs).backtest(df, **kw)


def straddling_bars(market, df):
    """W0909: bars that straddle a session's close (Yahoo's last SPY bar, 15:30-16:00, is a half bar
    stamped like the others, and so are NQ's 11:30 bars on half days that close at 12:00). Each still
    closes its session, as it should; the warning says the declared bar runs past the close."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", WeirWarning)
        daily_filter_strategy(market, "correct").backtest(df)
    return [str(x.message).splitlines()[0] for x in w if issubclass(x.category, WeirWarning)]


def filtered_atr_trend_strategy(version, *, slip=2.0, comm=0.0004, capital=10_000.0):
    """ATR Trend (section 1) with the daily filter on its long entries; shorts unchanged."""
    m = FILTER_MARKETS["BTC"]

    def orders(trend, ok, sl_pct, tp_pct):
        flip = (trend != lag(trend, 1)) & (abs(trend) == 1.0)
        return Orders(entry=where(flip & ((trend < 0.0) | ok), trend, 0.0), when_in_position="ignore",
                      stop=from_entry(-sl_pct / 100.0), target=from_entry(tp_pct / 100.0))

    deco = strategy(size=percent_of_equity(10), costs=Costs(commission_pct=comm * 100, slippage=slip),
                    capital=capital)
    if version == "naive":
        @deco
        def atr_trend_naive(open: Price, high: Price, low: Price, close: Price, tp_pct: Ratio, sl_pct: Ratio,
                            up: Ratio) -> Orders:
            return orders(atr_trend(high, low, close), up > 0.5, sl_pct, tp_pct)
        return atr_trend_naive

    @deco
    def atr_trend_filtered(t: Time, open: Price, high: Price, low: Price, close: Price, tp_pct: Ratio,
                           sl_pct: Ratio) -> Orders:
        ok = daily_up(t, close, calendar=m["calendar"], bar=m["bar"])
        return orders(atr_trend(high, low, close), ok, sl_pct, tp_pct)

    return atr_trend_filtered


def filtered_ut_bot_strategy(version, *, capital=10_000.0):
    """UT Bot (section 5) with the daily filter on its buys; sells unchanged. No costs, as published."""
    from ut_bot import ut_bot
    m = FILTER_MARKETS["BTC"]

    def orders(sig, ok):
        return Orders(entry=where((sig > 0.0) & ~ok, 0.0, sig), when_in_position="reverse")

    deco = strategy(size=percent_of_equity(100), capital=capital)
    if version == "naive":
        @deco
        def ut_bot_naive(open: Price, high: Price, low: Price, close: Price, up: Ratio) -> Orders:
            return orders(ut_bot(high, low, close), up > 0.5)
        return ut_bot_naive

    @deco
    def ut_bot_filtered(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
        return orders(ut_bot(high, low, close), daily_up(t, close, calendar=m["calendar"], bar=m["bar"]))

    return ut_bot_filtered


def daily_filter_oracle(df, bar_us, sessions=None):
    """The filter computed in pandas the way design 0018 §6 checks it, without Weir's calendars:
    group the bars into days (UTC days, or the exchange's sessions `(opens, closes)` from
    `exchange_calendars`), take each day's last close, drop the first day if the data starts partway
    through it, take a 20-day SMA over the days, and give each bar the latest day whose end is at or
    before the bar's end (`merge_asof` on t + bar). 1.0 / 0.0, NaN before the first SMA."""
    t = df.index.as_unit("us").asi8.astype(np.float64)
    if sessions is None:                                   # UTC days
        key = t - np.mod(t, 86_400e6)
        opens = np.unique(key)
        closes = opens + 86_400e6
    else:
        opens, closes = sessions
        j = np.searchsorted(opens, t, side="right") - 1
        inside = (j >= 0) & (t < closes[np.maximum(j, 0)])
        key = np.where(inside, opens[np.maximum(j, 0)], np.nan)
    first = int(np.searchsorted(closes, t[0], side="right"))      # the first day not over at the first bar
    days = pd.Series(df["close"].to_numpy()[~np.isnan(key)], index=key[~np.isnan(key)]).groupby(level=0).last()
    if first < len(opens) and t[0] > opens[first]:
        days = days.drop(opens[first], errors="ignore")             # a partial first day doesn't count
    ends = closes[np.searchsorted(opens, days.index.to_numpy())]
    left = pd.DataFrame({"reach": t + bar_us})
    right = pd.DataFrame({"end": ends, "k": np.arange(len(ends), dtype=np.float64)})
    seen = pd.merge_asof(left, right, left_on="reach", right_on="end", direction="backward")["k"].to_numpy()
    used = np.unique(seen[~np.isnan(seen)]).astype(int)          # the days some bar sees (design §11)
    d = pd.Series(days.to_numpy()[used])
    sma = d.rolling(SMA_DAYS).mean()
    up = np.full(len(ends), NAN)                                  # NaN until the SMA has 20 days, as in Weir
    up[used] = np.where(sma.isna(), NAN, (d > sma).astype(float))
    return np.where(np.isnan(seen), NAN, up[np.nan_to_num(seen).astype(int)])


def exchange_sessions(code, df):
    """(opens, closes) in UTC µs from `exchange_calendars`' own schedule, around the data."""
    import exchange_calendars as xc
    lo, hi = df.index[0] - pd.Timedelta(days=10), df.index[-1] + pd.Timedelta(days=10)
    cal = xc.get_calendar(code, start=str(lo.date()), end=str(hi.date()))
    sch = cal.schedule
    return (sch["open"].dt.as_unit("us").astype("int64").to_numpy().astype(np.float64),
            sch["close"].dt.as_unit("us").astype("int64").to_numpy().astype(np.float64))


# =============================================================================
# Statistics
# =============================================================================
def counted(eq):
    """The equity that counts, and whether the account was ruined: an account whose equity reaches zero or below
    is ruined at that bar (its return there is -100%, and nothing after it counts), as in weir.research.stats
    (LUC-69). Returns below zero mean nothing: -$10,000 to -$20,000 would read as +100%. Every account in this
    study stays above zero, so for them this returns the equity unchanged."""
    bad = np.flatnonzero(eq.to_numpy() <= 0)
    if not len(bad):
        return eq, False
    e = eq.iloc[:bad[0] + 1].copy()
    e.iloc[-1] = 0.0
    return e, True


def stats(eq, trades, capital, periods=252, freq="B"):
    live, ruined = counted(eq)
    daily = live.resample(freq).last().ffill().dropna()
    r = daily.pct_change().dropna()
    r = r[np.isfinite(r)]
    sr_d = r.mean() / r.std(ddof=1) if r.std(ddof=1) > 0 else NAN
    sr = sr_d * math.sqrt(periods)
    se = math.sqrt((1 + 0.5 * sr_d ** 2) / max(1, len(r))) * math.sqrt(periods)
    wins, losses = trades[trades > 0], trades[trades <= 0]
    dd = -1.0 if ruined else (daily / daily.cummax() - 1).min()
    return {"sharpe": sr, "lo": sr - 1.96 * se, "hi": sr + 1.96 * se, "ret": (eq.iloc[-1] / capital - 1) * 100,
            "dd": dd * 100, "n": len(trades), "win": len(wins) / max(1, len(trades)) * 100,
            "pf": wins.sum() / abs(losses.sum()) if losses.sum() else float("inf"),
            "years": (eq.index[-1] - eq.index[0]).days / 365.25}


def halves(eq, trades, capital, **kw):
    mid = eq.index[0] + (eq.index[-1] - eq.index[0]) / 2
    live, ruined = counted(eq)                   # a ruined account's halves stop at the ruin
    a, b = live[live.index < mid], live[live.index >= mid]
    if ruined and len(b) < 2:                    # the ruin alone in the second half: the first half shows it
        a, b = live, live.iloc[:0]
    first = stats(a, trades[:0], capital, **kw)["sharpe"] if len(a) else NAN
    second = stats(b / b.iloc[0] * capital, trades[:0], capital, **kw)["sharpe"] if len(b) else NAN
    return first, second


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


def daily_up_signal(market):
    """The filter alone, as a Weir signal (for the checks and the share of bars where versions differ)."""
    m = FILTER_MARKETS[market]

    @signal
    def daily_up_filter(t: Time, close: Price) -> Ratio:
        return flag(daily_up(t, close, calendar=m["calendar"], bar=m["bar"]))
    return daily_up_filter


def filter_line(label, res, res_costs, market):
    m = FILTER_MARKETS[market]
    s, c = (stats(*result(r), periods=m["periods"], freq=m["freq"]) for r in (res, res_costs))
    entries = int((~np.isnan(res.bars["entry_price"].to_numpy())).sum())
    exposure = (res.bars["position"].to_numpy() != 0).mean() * 100
    print(f"      {label:<26} Sharpe {s['sharpe']:+.2f} (95% CI {s['lo']:+.2f} to {s['hi']:+.2f}) | return "
          f"{s['ret']:+,.1f}% | with costs: Sharpe {c['sharpe']:+.2f} (95% CI {c['lo']:+.2f} to {c['hi']:+.2f}), "
          f"return {c['ret']:+,.1f}% | {entries} entries, {exposure:.0f}% in market")
    return {"sharpe": s["sharpe"], "lo": s["lo"], "hi": s["hi"], "ret": s["ret"], "sharpe_costs": c["sharpe"],
            "ret_costs": c["ret"], "entries": entries, "exposure": exposure}


def daily_filter_market(market, df, label):
    m = FILTER_MARKETS[market]
    print(f"   {label}, calendar \"{m['calendar']}\", bar=\"{m['bar']}\": "
          f"{df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}, {len(df):,} bars; costs: {m['cost_label']}")
    bh = stats(df["close"] / df["close"].iloc[0] * 10_000, np.array([]), 10_000, periods=m["periods"], freq=m["freq"])
    print(f"      {'buy and hold':<26} Sharpe {bh['sharpe']:+.2f} (95% CI {bh['lo']:+.2f} to {bh['hi']:+.2f}) | "
          f"return {bh['ret']:+,.1f}%")
    out = {"buy_and_hold": {"sharpe": bh["sharpe"], "lo": bh["lo"], "hi": bh["hi"], "ret": bh["ret"]}}
    for version, name in (("correct", "correct (timeframe)"), ("late", "correct, one bar late"),
                          ("naive", "NAIVE PANDAS JOIN (bug)")):
        out[version] = filter_line(name, run_daily_filter(market, df, version, costs=False),
                                   run_daily_filter(market, df, version), market)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        right = daily_up_signal(market).backtest(df)
    wrong = naive_daily_up(df)
    known = ~np.isnan(right)
    share = (right[known] != wrong[known]).mean() * 100
    print(f"      the naive filter differs from the correct one on {share:.1f}% of bars")
    out["differs_pct"] = share
    return out


def filtered_line(label, res, periods=365, freq="D"):
    s = stats(*result(res), periods=periods, freq=freq)
    print(f"      {label:<26} Sharpe {s['sharpe']:+.2f} (95% CI {s['lo']:+.2f} to {s['hi']:+.2f}) | return "
          f"{s['ret']:+,.1f}% | max DD {s['dd']:.1f}% | {s['n']} trades, win {s['win']:.0f}%, PF {s['pf']:.2f}")
    return s


def control_line(ctl):
    print(f"         control: random entries (300 runs, {ctl['entries']} each) Sharpe median {ctl['median']:+.2f}, "
          f"middle 90% {ctl['p5']:+.2f} to {ctl['p95']:+.2f}; beats {ctl['percentile']:.0f}% of them")


def daily_filter_section(btc, spy, nq1h):
    """Section 6 of the report: the filter alone in each market, then ATR Trend and UT Bot with it."""
    out = {}
    print("   The filter alone: long while the last completed day's close is above its 20-day SMA, entering")
    print("   and exiting at the next bar's open, 100% of equity. Correct: Weir's `timeframe`. One bar late: the")
    print("   same, acting a bar after the day closes. Naive: the pandas join (resample(\"1D\").last(), an SMA,")
    print("   reindexed with ffill), which shows each day's close from 00:00 UTC of that day: lookahead.")
    out["BTC"] = daily_filter_market("BTC", btc, "BTC/USDT 15m (Binance)")
    proto = os.path.join(HERE, "data", "BTCUSDT_15m_2023_2025.csv")
    if os.path.exists(proto):
        out["BTC_2023_2025"] = daily_filter_market("BTC", load("BTCUSDT_15m_2023_2025"),
                                                   "BTC/USDT 15m, the design's prototype window")
    out["SPY"] = daily_filter_market("SPY", spy, "SPY 1h (Yahoo)")
    out["NQ"] = daily_filter_market("NQ", nq1h, "NQ futures 1h (Yahoo)")

    print("   ATR Trend + MA with the daily filter on long entries, BTC/USDT 15m, script's own costs")
    tp_pct, sl_pct = trend_targets(btc)
    naive = naive_daily_up(btc)
    versions = (("correct", "correct (timeframe)", {}), ("naive", "NAIVE PANDAS JOIN (bug)", {"up": naive}))
    for version, name, extra in versions:
        strat = filtered_atr_trend_strategy(version)
        out[f"atr_{version}"] = filtered_line(name, strat.backtest(btc, tp_pct=tp_pct, sl_pct=sl_pct, **extra))
        ctl = random_entry_control(strat, btc, runs=300, seed=1, start=50, periods=365, freq="D",
                                   tp_pct=tp_pct, sl_pct=sl_pct, **extra)
        control_line(ctl)
        out[f"atr_{version}"]["control"] = {k: ctl[k] for k in ("median", "p5", "p95", "percentile", "entries")}

    print("   UT Bot with the daily filter on buys, BTC/USDT 15m, no costs as published, 100% of equity")
    for version, name, extra in versions:
        strat = filtered_ut_bot_strategy(version)
        out[f"ut_{version}"] = filtered_line(name, strat.backtest(btc, **extra))
        ctl = random_entry_control(strat, btc, runs=300, seed=1, start=50, periods=365, freq="D", **extra)
        control_line(ctl)
        out[f"ut_{version}"]["control"] = {k: ctl[k] for k in ("median", "p5", "p95", "percentile", "entries")}
    return out


def filter_checks(markets):
    """The filter from `timeframe` against the pandas oracle on the real data (buckets: UTC days, or
    `exchange_calendars`' own schedule), and live == backtest."""
    for market, df in markets:
        m = FILTER_MARKETS[market]
        sig = daily_up_signal(market)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", WeirWarning)
            got = sig.backtest(df)
            live = sig.live()
            ticks = np.array([live.update(t, c) for t, c in zip(df.index, df["close"].to_numpy())])
        bar_us = pd.Timedelta(m["bar"]).value / 1_000
        sessions = None if m["calendar"] == "24/7" else exchange_sessions(m["calendar"], df)
        ok = np.array_equal(got, daily_filter_oracle(df, bar_us, sessions), equal_nan=True)
        straddles = straddling_bars(market, df)
        note = f"; W0909 ({straddles[0].split(' ', 2)[1]} bars straddle a session's close)" if straddles else ""
        print(f"   daily filter, {market} on \"{m['calendar']}\": == pandas oracle bit for bit: {ok}, "
              f"live == backtest bit for bit: {np.array_equal(ticks, got, equal_nan=True)}{note}")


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
    control = momentum_strategy()[1]
    rng, sims = np.random.default_rng(1), []
    for _ in range(300):
        pick = rng.choice(np.arange(300, len(setup) - 1), size=len(idx), replace=False)
        fake, stops = np.zeros(len(setup)), np.full(len(setup), NAN)
        fake[pick] = 1.0
        stops[pick] = c["close"][pick] - rng.choice(risk, size=len(pick))
        sims.append(stats(*result(control.backtest(nq1h, setup=fake, stop=stops)))["sharpe"])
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

    print("\n5. UT BOT ALERTS, STRATEGY VERSION  (TradingView: no published report; BTC/USD 15m is its usual chart)")
    out["ut"] = show("Binance BTC/USDT 15m, no costs as published, 100% of equity per trade",
                     run_ut_bot(btc), periods=365, freq="D")
    show("same, ATR Trend's BTC costs (0.04% commission, 2-tick slippage)",
         run_ut_bot(btc, slip=2.0, comm=0.0004), periods=365, freq="D")
    # Control: as many entries, with the same sides, at random bars; same reversal rule and costs
    ctl = random_entry_control(ut_bot_strategy(), btc, runs=300, seed=1, start=50, periods=365, freq="D")
    bh = stats(btc["close"] / btc["close"].iloc[0] * 10_000, np.array([]), 10_000, periods=365, freq="D")["sharpe"]
    print(f"      control, no costs: random entries (300 runs, {ctl['entries']} each) Sharpe median {ctl['median']:+.2f}, "
          f"middle 90% {ctl['p5']:+.2f} to {ctl['p95']:+.2f}; the strategy beats {ctl['percentile']:.0f}% of them | "
          f"buy-and-hold BTC Sharpe {bh:+.2f}")

    print("\n6. A DAILY TREND FILTER IN EACH MARKET  (design 0018: higher timeframes inside a signal)")
    out["filter"] = daily_filter_section(btc, spy, nq1h)

    from ut_bot import ut_bot
    print("\nWEIR CHECKS")
    for name, sig, df, need in [("atr_trend", atr_trend, btc, ("high", "low", "close")),
                                ("ut_bot", ut_bot, btc, ("high", "low", "close")),
                                ("ewo_signal", ewo_signal, spy, ("high", "low", "close", "volume")),
                                ("momentum_sequence", momentum_sequence, nq1h, ("open", "high", "low", "close"))]:
        ok = parity(sig, **cols(df, *need))
        print(f"   {name}: compiled ({sum(1 for _ in sig.ir.walk())} nodes, no lookahead), live == backtest bit for bit: {ok}")
    filter_checks([("BTC", btc), ("SPY", spy), ("NQ", nq1h)])
    return out


if __name__ == "__main__":
    main()
