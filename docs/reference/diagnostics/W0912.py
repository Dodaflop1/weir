# Pre-market bars with zero volume: with a capacity cap, an order due there can't fill at all.
import numpy as np
import pandas as pd

from weir import Capacity, Orders, Price, Volume, strategy, units


@strategy(size=units(100), capital=100_000, capacity=Capacity(0.1))
def breakout(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
    return Orders(entry=close > open, exit=close < open)


t = pd.date_range("2024-01-02 08:00", periods=20, freq="15min", tz="America/New_York")
close = 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 2e-3, 20)))
open_ = np.r_[100.0, close[:-1]]
volume = np.where(t.hour * 60 + t.minute < 9 * 60 + 30, 0.0, 50_000.0)   # nothing trades before 09:30
breakout.backtest(pd.DataFrame({"open": open_, "high": np.maximum(open_, close), "low": np.minimum(open_, close),
                                "close": close, "volume": volume}, index=t))
