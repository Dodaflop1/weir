# A perpetual-futures strategy declared with hourly bars, run on daily bars.
import numpy as np
import pandas as pd

from weir import Orders, Price, rolling_mean, strategy


@strategy(bar="1h")
def carry(open: Price, high: Price, low: Price, close: Price, funding: Price) -> Orders:
    up = close > rolling_mean(close, 5)
    return Orders(entry=up, exit=~up, funding=funding)


days = pd.date_range("2024-01-01", periods=60, freq="D", tz="UTC")
c = 40_000 + np.cumsum(np.random.default_rng(0).normal(0, 500, 60))
bars = pd.DataFrame({"open": c, "high": c + 300, "low": c - 300, "close": c,
                     "funding": c * 0.0001 * 3}, index=days)  # three 8-hour settlements a day
carry.backtest(bars)
