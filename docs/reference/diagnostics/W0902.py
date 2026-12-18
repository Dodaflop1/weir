# Two instruments that never share a timestamp: every cross-section holds one of them.
import numpy as np
import pandas as pd

from weir import Price, Ratio, cs_rank, pct_change, signal


@signal
def ranked(close: Price) -> Ratio:
    return cs_rank(pct_change(close, 1), pct=True)


t = pd.date_range("2024-01-01 09:30", periods=20, freq="1min")
index = pd.MultiIndex.from_arrays([t.append(t + pd.Timedelta("17s")), ["A"] * 20 + ["B"] * 20],
                                  names=["time", "instrument"])
panel = pd.DataFrame({"close": 100.0 + np.arange(40.0)}, index=index)
ranked.backtest(panel)
