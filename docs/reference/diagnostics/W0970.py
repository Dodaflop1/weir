# A quoted-spread column with gaps and negative values where the vendor's feed dropped out.
import numpy as np
import pandas as pd

from weir import Costs, Orders, Price, ema, strategy


@strategy
def trend(open: Price, high: Price, low: Price, close: Price, spread: Price) -> Orders:
    up = close > ema(close, 10)
    return Orders(entry=up, exit=~up, costs=Costs(half_spread=spread / 2))


days = pd.bdate_range("2024-01-02", periods=80)
c = 100.0 + np.cumsum(np.random.default_rng(0).normal(0, 1, 80))
spread = np.full(80, 0.04)
spread[30:34] = np.nan  # the feed dropped out
spread[50] = -1.0       # and sent its "no quote" placeholder
bars = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "spread": spread}, index=days)
trend.backtest(bars)
