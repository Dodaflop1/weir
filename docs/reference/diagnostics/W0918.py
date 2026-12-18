# An earnings table with `known_at` and `period` swapped: reports known before the quarter ends.
import numpy as np
import pandas as pd

from weir import Events, Price, Ratio, Time, signal


EPS = Events(actual=Ratio, estimate=Ratio, bar="1h", period=True, vintage="pit")


@signal
def surprise(t: Time, close: Price, eps: EPS) -> Ratio:
    return eps.actual / eps.estimate - 1


hours = pd.date_range("2024-01-02 10:00", periods=24 * 60, freq="1h", tz="UTC")
reports = pd.DataFrame({"known_at": pd.to_datetime(["2023-12-31 23:59"], utc=True),   # the quarter's end
                        "period": pd.to_datetime(["2024-02-01 21:05"], utc=True),     # the release
                        "actual": [1.10], "estimate": [1.00]})
surprise.backtest(t=hours, close=np.full(len(hours), 100.0), eps=reports)
