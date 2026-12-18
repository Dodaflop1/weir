# A slippage estimate from a 20-bar average, which has no value yet when the first entries come.
import numpy as np
import pandas as pd

from weir import Costs, Orders, Price, ema, rolling_mean, strategy


@strategy
def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
    up = close > ema(close, 3)
    return Orders(entry=up, exit=~up, costs=Costs(slippage=rolling_mean(high - low, 20) * 0.1))


days = pd.bdate_range("2024-01-02", periods=80)
c = 100.0 + np.cumsum(np.random.default_rng(0).normal(0, 1, 80))
bars = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c}, index=days)
trend.backtest(bars)
