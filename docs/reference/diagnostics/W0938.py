# A ranking of instruments, run on the bars of only one: its rank is always 1.
import pandas as pd

from weir import Price, Ratio, cs_rank, signal


@signal
def rank(close: Price) -> Ratio:
    return cs_rank(close)


bars = pd.DataFrame({"close": [100.0, 101.0, 102.0]}, index=pd.date_range("2024-01-02", periods=3))
rank.backtest(bars)
