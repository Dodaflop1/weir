# The same daily file appended twice: every bar appears at its timestamp two times.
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
bars = pd.concat([bars, bars.iloc[-5:]]).sort_index()  # the last week loaded again
trend.backtest(bars)
