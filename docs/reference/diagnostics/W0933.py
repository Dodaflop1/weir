# A vendor fills a missing day with zeros instead of leaving it empty.
import numpy as np
import pandas as pd

from weir import Orders, Price, rolling_mean, strategy


@strategy
def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
    up = close > rolling_mean(close, 5)
    return Orders(entry=up, exit=~up)


t = pd.date_range("2024-01-02", periods=30, freq="B", tz="UTC")
close = 100.0 + np.cumsum(np.random.default_rng(0).normal(0, 1, 30))
bars = pd.DataFrame({"open": close, "high": close + 1, "low": close - 1, "close": close}, index=t)
bars.iloc[12] = 0.0  # the vendor's placeholder for a missing bar
trend.backtest(bars)
