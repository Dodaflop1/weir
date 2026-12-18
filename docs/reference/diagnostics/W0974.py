# A spread given as a fraction of the price where Costs expects a percent.
import numpy as np
import pandas as pd

from weir import Costs, Orders, Price, ema, strategy


@strategy
def trend(open: Price, high: Price, low: Price, close: Price, spread: Price) -> Orders:
    up = close > ema(close, 10)
    return Orders(entry=up, exit=~up, costs=Costs(half_spread_pct=spread / 2 / close))  # 0.0001, not 0.01


days = pd.bdate_range("2024-01-02", periods=80)
c = 100.0 + np.cumsum(np.random.default_rng(0).normal(0, 1, 80))
bars = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "spread": 0.02}, index=days)
trend.backtest(bars)
