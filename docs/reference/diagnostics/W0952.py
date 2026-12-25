# A size from a 20-day range, with entries while that range is still warming up (NaN).
import numpy as np
import pandas as pd

from weir import Orders, Price, ema, rolling_mean, strategy, units


@strategy
def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
    daily_range = rolling_mean(high - low, 20)
    return Orders(entry=close > ema(close, 5), exit=close < ema(close, 5), size=units(20.0 * close / daily_range / 100.0))


days = pd.bdate_range("2024-01-02", periods=60)
c = 100.0 + np.cumsum(np.random.default_rng(0).normal(0, 1, 60))
bars = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c}, index=days)
trend.backtest(bars)
