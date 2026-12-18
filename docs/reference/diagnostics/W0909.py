# 15-minute bars stamped at :07, so the bar that starts at 23:52 ends in the next day.
import numpy as np
import pandas as pd

from weir import Price, Ratio, Time, signal, timeframe


@signal
def vs_yesterday(t: Time, close: Price) -> Ratio:
    day = timeframe("1D", bar="15min")
    return close / day.last(close) - 1


t = pd.date_range("2024-01-01 00:07", periods=3 * 96, freq="15min")
close = 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 1e-3, len(t))))
vs_yesterday.backtest(t=t, close=close)
