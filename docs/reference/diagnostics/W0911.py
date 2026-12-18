# A split table whose announcement date is two days after the split took effect.
import numpy as np
import pandas as pd

from weir import Price, Ratio, Time, adjusted, lag, signal


@signal
def daily_return(t: Time, close: Price) -> Ratio:
    a = adjusted(close)
    return a / lag(a, 1) - 1


days = pd.date_range("2024-06-03 14:30", periods=10, freq="B", tz="UTC")
close = np.r_[np.full(5, 200.0), np.full(5, 100.0)]          # a 2-for-1 split on 2024-06-10
splits = pd.DataFrame({"effective": [pd.Timestamp("2024-06-10", tz="UTC")],
                       "announced": [pd.Timestamp("2024-06-12", tz="UTC")],
                       "kind": ["split"], "value": [2.0]})
daily_return.backtest(pd.DataFrame({"close": close}, index=days), actions=splits)
