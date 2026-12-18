# Capping open fills by the fill bar's own volume, which trades after the open.
import numpy as np
import pandas as pd

from weir import Capacity, Orders, Price, Volume, rolling_mean, strategy


@strategy(capacity=Capacity(0.05, open_from="fill_bar"))
def trend(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
    up = close > rolling_mean(close, 5)
    return Orders(entry=up, exit=~up)


days = pd.bdate_range("2024-01-02", periods=60)
rng = np.random.default_rng(0)
c = 100.0 + np.cumsum(rng.normal(0, 1, 60))
bars = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c,
                     "volume": rng.integers(1_000, 5_000, 60).astype(float)}, index=days)
trend.backtest(bars)
