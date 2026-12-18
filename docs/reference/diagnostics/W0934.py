# Bars with zero volume, where nothing traded, still get fills at their placeholder prices.
import numpy as np
import pandas as pd

from weir import Orders, Price, rolling_mean, strategy


@strategy
def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
    up = close > rolling_mean(close, 3)
    return Orders(entry=up, exit=~up)


t = pd.date_range("2024-01-02", periods=60, freq="B", tz="UTC")
close = 100.0 + np.cumsum(np.random.default_rng(0).normal(0, 1, 60))
volume = np.where(np.arange(60) % 4 == 0, 0.0, 50_000.0)  # an illiquid name: no trades some days
bars = pd.DataFrame({"open": close, "high": close + 1, "low": close - 1, "close": close,
                     "volume": volume}, index=t)
trend.backtest(bars)
