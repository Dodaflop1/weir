# A wider spread in the opening half hour, on daily bars stamped at midnight that never fall in it.
import numpy as np
import pandas as pd

from weir import Costs, Orders, Price, by_time, ema, strategy

spread = by_time([("09:30", "10:00", 0.05)], 0.01, tz="America/New_York")


@strategy(costs=Costs(half_spread=spread))
def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
    up = close > ema(close, 10)
    return Orders(entry=up, exit=~up)


days = pd.bdate_range("2024-01-02", periods=80, tz="America/New_York")  # 00:00 each day
c = 100.0 + np.cumsum(np.random.default_rng(0).normal(0, 1, 80))
bars = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c}, index=days)
trend.backtest(bars)
