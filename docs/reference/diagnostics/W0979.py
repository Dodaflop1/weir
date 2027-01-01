# B's rows stop 40 days early, and nothing says that it delisted: its last ranks, and A's and C's there, stay unknown.
import numpy as np
import pandas as pd

from weir import Price, TrainingSet, cs_rank, lag, training_set
from weir.labels import fwd_return


@training_set
def strongest(close: Price):
    return TrainingSet(features={"mom_5": close / lag(close, 5) - 1}, labels={"rank_5": cs_rank(fwd_return(close, 5))})


rng = np.random.default_rng(0)
days = pd.date_range("2024-01-01", periods=100)
prices = {name: pd.DataFrame({"close": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 100)))}, index=days) for name in "ABC"}
prices["B"] = prices["B"].iloc[:60]
panel = pd.concat(prices, names=["instrument", "timestamp"]).swaplevel().sort_index()
strongest.frame(panel, bar="1D")  # if it delisted, panel["_delist"] is 1 on B's last row and 0 elsewhere
