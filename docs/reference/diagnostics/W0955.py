# A buy stop-limit whose limit was written below its stop, so it can never fill.
import numpy as np
import pandas as pd

from weir import Orders, Price, highest, stop_limit, strategy


@strategy
def breakout(open: Price, high: Price, low: Price, close: Price) -> Orders:
    level = highest(high, 10)
    return Orders(entry=1.0, entry_type=stop_limit(level, level - 0.5), exit=close < level - 3)


days = pd.bdate_range("2024-01-02", periods=60)
c = 100.0 + np.cumsum(np.random.default_rng(0).normal(0, 1, 60))
bars = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c}, index=days)
breakout.backtest(bars)
