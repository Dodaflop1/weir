"""A daily momentum filter on hourly bars, across a panel (design 0018, phase 4).

Buy the 2 coins with the strongest 5-day momentum, decided on hourly bars.
The momentum is computed on completed UTC days (`timeframe("1D", bar="1h")`),
so each coin's value changes once a day, on the bar that completes its day.

The point is `among=day.fresh`. Coins don't all report on time: a coin whose
23:00 bar is missing completes its day on its next bar, and a coin with an
outage completes no day at all until it trades again. Until then its daily
momentum is yesterday's (or older). `cs_top(mom, 2, among=day.fresh)` ranks
only the coins whose last completed day is the latest day that has ended, so
today's momentum is never ranked against a stale one. Orders are decided once
a day per coin, on the bar that completes its day (`day.closed`), and held in
between, so a coin that misses an ordinary hourly bar doesn't trade. A stale
coin is left out of the ranking and keeps its position until it completes a
day again.

Each coin decides on its own closing bar, so the book can hold 3 coins for a
day. If a leader misses its 23:00 bar, the others rank without it and the third
coin enters; the late coin completes its day at 00:00, ranks among all of them
and stays a leader. On this example's data that happens 4 times, for about a
day each: 3 coins are held for 94 of the 1,250 hours. Each coin trades its own
sleeve with its own cash, so the third position doesn't borrow from the others.

    python examples/daily_filter.py
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from weir import (Bool, Costs, Orders, Price, Ratio, Time, cs_rank, cs_top, lag, percent_of_equity, signal,  # noqa: E402
                  strategy, timeframe, where)

N_COINS, TOP = 6, 2


@strategy(size=percent_of_equity(95), costs=Costs(commission_pct=0.1), capital=60_000.0, sleeves=N_COINS)
def daily_leaders(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
    day = timeframe("1D", bar="1h")              # UTC days; the 23:00 bar completes a day
    d_close = day.last(close)                    # the last completed day's close, held all day
    mom = d_close / lag(d_close, 5) - 1.0        # 5-day momentum: `lag` steps on completed days
    leader = cs_top(mom, TOP, among=day.fresh)   # ranked among the coins whose day is today's
    decide = day.closed                          # once a day, on the bar that completes the coin's day
    return Orders(entry=where(decide & leader, 1.0, 0.0),  # buy at the next hourly open
                  exit=decide & ~leader)                   # sell once that day's ranking drops it


@signal
def rankings(t: Time, close: Price) -> {"fresh": Bool, "rank": Ratio, "rank_any": Ratio}:
    """What the filter sees: `fresh`, and the rank with and without `among=day.fresh`."""
    day = timeframe("1D", bar="1h")
    d_close = day.last(close)
    mom = d_close / lag(d_close, 5) - 1.0
    return {"fresh": day.fresh, "rank": cs_rank(mom, among=day.fresh), "rank_any": cs_rank(mom)}


def hourly_panel(seed: int = 18, days: int = 60) -> pd.DataFrame:
    """Hourly OHLC for N_COINS coins from 1 March 2024: two list late (mid-day), each misses some bars
    (closing 23:00 bars included), and one has a whole-day outage."""
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2024-03-01", periods=days * 24, freq="h")
    frames = []
    for j in range(N_COINS):
        n = len(hours)
        close = 50.0 * np.exp(np.cumsum(rng.normal(rng.normal(0, 3e-4), 0.008, n)))
        open_ = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.001, n))
        high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.002, n)))
        low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.002, n)))
        keep = rng.random(n) > 0.03                              # missing bars, some of them 23:00 bars
        if j >= N_COINS - 2:
            keep[:24 * int(rng.integers(5, 15)) + int(rng.integers(1, 23))] = False   # lists late, mid-day
        if j == 1:
            keep[24 * 20:24 * 21] = False                        # no bar at all on 21 March
        idx = pd.MultiIndex.from_arrays([hours[keep], [f"COIN{j}"] * int(keep.sum())], names=["time", "coin"])
        frames.append(pd.DataFrame({"open": open_[keep], "high": high[keep], "low": low[keep],
                                    "close": close[keep]}, index=idx))
    return pd.concat(frames).sort_index()


if __name__ == "__main__":
    df = hourly_panel()
    res = daily_leaders.backtest(df)
    print(res)
    st = res.stats(periods=365 * 24, freq="h")
    print(f"account: return {st['return_pct']:.1f}%, max drawdown {st['max_drawdown_pct']:.1f}%, "
          f"{st['trades']} trades")
    r = rankings.backtest(df[["close"]])
    ranked = r["rank_any"].notna()
    stale = ranked & (r["fresh"] == 0.0)
    print(f"coin-hours ranked: {int(ranked.sum())}; with a stale daily value: {int(stale.sum())}, "
          f"left out by among=day.fresh")
    print(f"stale coin-hours by coin: {stale.groupby(level=1).sum().astype(int).to_dict()}")
