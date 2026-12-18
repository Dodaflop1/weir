# Highs and lows from regular hours, closes from extended hours: some closes fall outside the bar.
import numpy as np
import pandas as pd

from weir import Orders, Price, rolling_mean, strategy


@strategy
def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
    up = close > rolling_mean(close, 5)
    return Orders(entry=up, exit=~up)


t = pd.date_range("2024-01-02", periods=30, freq="B", tz="UTC")
mid = 100.0 + np.cumsum(np.random.default_rng(0).normal(0, 1, 30))
after_hours = mid + np.where(np.arange(30) % 7 == 3, 2.5, 0.0)  # a late move on some days
bars = pd.DataFrame({"open": mid, "high": mid + 1, "low": mid - 1, "close": after_hours}, index=t)
trend.backtest(bars)
