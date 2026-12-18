# A benchmark series that starts a year after the backtest does.
import numpy as np
import pandas as pd

from weir import Orders, Price, ema, strategy


@strategy
def cross(open: Price, high: Price, low: Price, close: Price) -> Orders:
    up = ema(close, 5) > ema(close, 20)
    return Orders(entry=up, exit=~up)


days = pd.bdate_range("2022-01-03", "2024-12-31")
close = 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0.0003, 0.012, len(days))))
bars = pd.DataFrame({"open": close, "high": close * 1.005, "low": close * 0.995, "close": close}, index=days)
index = pd.Series(close * 40, index=days)["2023-01-01":]  # the index file you have begins in 2023

res = cross.backtest(bars)
res.stats(benchmark=index)
