# Daily bars with two rows swapped: 5 January comes before 4 January.
import pandas as pd

from weir import Price, rolling_mean, signal


@signal
def average(close: Price) -> Price:
    return rolling_mean(close, 3)


bars = pd.DataFrame({"close": [100.0, 101.0, 103.0, 102.0, 104.0]},
                    index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-05", "2024-01-04", "2024-01-08"]))
average.backtest(bars)
