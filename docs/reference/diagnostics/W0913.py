# A sleeve still holding 5,000 shares when its stock delists on a bar that traded 1,000.
import numpy as np
import pandas as pd

from weir import Capacity, Orders, Price, Volume, strategy, units


@strategy(size=units(5_000), capital=1_000_000, sleeves=2, capacity=Capacity(0.1))
def hold(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
    return Orders(entry=1.0)


days = pd.date_range("2024-01-01", periods=10, freq="D", tz="UTC")
a = pd.DataFrame({"open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0,
                  "volume": [1e9] * 5 + [1_000.0]}, index=days[:6])          # A's last row: it delists
b = pd.DataFrame({"open": 20.0, "high": 20.0, "low": 20.0, "close": 20.0, "volume": 1e9}, index=days)
panel = pd.concat({"A": a, "B": b}, names=["instrument", "time"]).swaplevel().sort_index()
hold.backtest(panel)
