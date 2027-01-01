# "Not in the trade for 3 bars yet": without a trade, `trade.bars` is NaN, and so is the entry.
import numpy as np
import pandas as pd

from weir import Orders, Price, Trade, strategy, units


@strategy(size=units(10))
def patient(open: Price, high: Price, low: Price, close: Price, trade: Trade) -> Orders:
    return Orders(entry=~(trade.bars >= 3.0), exit=trade.bars >= 5.0)


days = pd.bdate_range("2024-01-02", periods=60)
c = 100.0 + np.cumsum(np.random.default_rng(0).normal(0, 1, 60))
bars = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c}, index=days)
patient.backtest(bars)
