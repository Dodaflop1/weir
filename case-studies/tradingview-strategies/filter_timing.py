"""Timing checks for section 6 (the daily trend filter, design 0018 §7 and §15).

    python fetch_data.py      # once
    python filter_timing.py

1. The design's prototype figures, reproduced. The prototype applied each bar's
   position to that same bar's open-to-next-open return. The position is decided
   at the bar's close, so that is one bar early: the 23:45 bar's move, which
   decides the signal, is counted in it. Shifted by one bar (the position held
   from the next open, as the order layer fills it), the same calculation gives
   the figures of section 6.
2. How often "one bar late" differs from the correct filter, as a share of all
   bars.
3. NQ bars outside `exchange_calendars`' CMES sessions, which Weir and the oracle
   leave out of every day and the naive UTC join keeps.
4. SPY with `bar="30min"` instead of `"1h"`: the same outputs, without W0909.

Everything here is plain pandas on the filter's output, apart from the filter
itself (Weir's `timeframe`).
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import strategies as st  # noqa: E402
from weir import Price, Ratio, Time, WeirWarning, rolling_mean, signal, timeframe  # noqa: E402

warnings.simplefilter("ignore", WeirWarning)   # W0909 on Yahoo's half bars, see strategies.straddling_bars


def open_to_open(df, position, *, early):
    """Equity of 100% of equity in `position` (1 or 0 per bar, decided at the bar's close), compounding the
    open-to-next-open returns. early=False holds bar t's position from open t+1 to open t+2, as the order layer
    fills it; early=True (the prototype) from open t to open t+1."""
    r = df["open"].shift(-1) / df["open"] - 1
    p = pd.Series(np.nan_to_num(position), index=df.index)
    if not early:
        p = p.shift(1).fillna(0.0)
    return 10_000.0 * (1 + (p * r).fillna(0.0)).cumprod()


def line(label, eq):
    s = st.stats(eq, np.array([]), 10_000.0, periods=365, freq="D")
    print(f"   {label:<34} Sharpe {s['sharpe']:+.2f} (95% CI {s['lo']:+.2f} to {s['hi']:+.2f}) | return {s['ret']:+,.1f}%")


def main():
    print("1. THE PROTOTYPE'S BTC FIGURES (design 0018 §7), 2023-2025, plain pandas, Sharpe as in strategies.py")
    btc = st.load("BTCUSDT_15m_2023_2025")
    up = st.daily_up_signal("BTC").backtest(btc)
    naive = st.naive_daily_up(btc)
    print(f"   {len(btc):,} bars, {btc.index[0]:%Y-%m-%d} -> {btc.index[-1]:%Y-%m-%d}")
    line("buy and hold", btc["close"] / btc["close"].iloc[0] * 10_000.0)
    line("correct, one bar early (prototype)", open_to_open(btc, up, early=True))
    line("correct, as filled", open_to_open(btc, up, early=False))
    line("naive, one bar early (prototype)", open_to_open(btc, naive, early=True))
    line("naive, as filled", open_to_open(btc, naive, early=False))

    print("\n2. ONE BAR LATE AGAINST CORRECT: bars where the filter differs, of all bars")
    for market, name in (("BTC", "BTCUSDT_15m"), ("BTC", "BTCUSDT_15m_2023_2025"), ("SPY", "SPY_1h"), ("NQ", "NQ_1h")):
        df = st.load(name)
        up = st.daily_up_signal(market).backtest(df)
        late = np.r_[np.nan, up[:-1]]
        both = ~np.isnan(up) & ~np.isnan(late)
        n = int((up[both] != late[both]).sum())
        print(f"   {name:<22} {n} of {len(df):,} bars ({n / len(df) * 100:.2f}%)")

    print("\n3. NQ BARS OUTSIDE THE CMES SESSIONS (in no day for Weir and the oracle; kept by the naive UTC join)")
    nq = st.load("NQ_1h")
    opens, closes = st.exchange_sessions("CMES", nq)
    t = nq.index.as_unit("us").asi8.astype(np.float64)
    j = np.searchsorted(opens, t, side="right") - 1
    outside = nq.index[~((j >= 0) & (t < closes[np.maximum(j, 0)]))].tz_convert("America/Chicago")
    print(f"   {len(outside)} bars")
    for day, k in pd.Series(outside.strftime("%Y-%m-%d %a")).value_counts().sort_index().items():
        hours = sorted(set(outside[outside.strftime("%Y-%m-%d %a") == day].strftime("%H:%M")))
        print(f"   {day}: {k} ({', '.join(hours)} Chicago time)")

    print("\n4. SPY WITH bar=\"30min\" INSTEAD OF \"1h\"")
    spy = st.load("SPY_1h")

    @signal
    def half_hour(t: Time, close: Price) -> Ratio:
        d = timeframe("1D", calendar="XNYS", bar="30min", t=t).last(close)
        return st.flag(d > rolling_mean(d, st.SMA_DAYS))

    same = np.array_equal(half_hour.backtest(spy), st.daily_up_signal("SPY").backtest(spy), equal_nan=True)
    print(f"   the same filter on every bar: {same}")


if __name__ == "__main__":
    main()
