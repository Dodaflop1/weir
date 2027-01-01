# $50 of a $100 share, in whole shares.
import numpy as np
import pandas as pd

from weir import Orders, Price, ema, notional, strategy


@strategy(size=notional(50), lot=1)
def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=close > ema(close, 5), exit=close < ema(close, 5))


days = pd.bdate_range("2024-01-02", periods=60)
c = 100.0 + np.cumsum(np.random.default_rng(0).normal(0, 1, 60))
bars = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c}, index=days)
trend.backtest(bars)
