# Daily bars given as hourly ones: each label would count as known 23 hours early.
import numpy as np
import pandas as pd

from weir import Price, TrainingSet, lag, training_set
from weir.labels import fwd_return


@training_set
def momentum(close: Price):
    return TrainingSet(features={"mom_5": close / lag(close, 5) - 1}, labels={"fwd_5": fwd_return(close, 5)})


days = pd.date_range("2024-01-01", periods=100)
daily = pd.DataFrame({"close": np.linspace(100.0, 120.0, 100)}, index=days)
momentum.frame(daily, bar="1h")  # bar="1D" is right
