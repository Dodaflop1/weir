# The stop reads the trade's R before there is a trade: NaN with the entry, and so for good.
import numpy as np
import pandas as pd

from weir import Orders, Price, Trade, ema, strategy, units, where


@strategy(size=units(10))
def trend(open: Price, high: Price, low: Price, close: Price, trade: Trade) -> Orders:
    return Orders(entry=close > ema(close, 5), exit=close < ema(close, 5),
                  stop=where(trade.open_r > 1.0, close * 0.99, close * 0.95))


days = pd.bdate_range("2024-01-02", periods=60)
c = 100.0 + np.cumsum(np.random.default_rng(0).normal(0, 1, 60))
bars = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c}, index=days)
trend.backtest(bars)
