# A quarter of 3 shares, in whole shares: the first leg would sell nothing.
import numpy as np
import pandas as pd

from weir import Orders, Price, ema, from_entry, leg, strategy, units


@strategy(size=units(3), lot=1)
def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=close > ema(close, 5), exit=close < ema(close, 5),
                  target=[leg(from_entry(0.02), 0.25), leg(from_entry(0.04), 0.5), leg(from_entry(0.08))])


days = pd.bdate_range("2024-01-02", periods=60)
c = 100.0 + np.cumsum(np.random.default_rng(0).normal(0, 1, 60))
bars = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c}, index=days)
trend.backtest(bars)
