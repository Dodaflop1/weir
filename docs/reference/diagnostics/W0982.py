# An `ema` never forgets entirely, so the automatic embargo has to cut it off somewhere.
import numpy as np
import pandas as pd

from weir import Price, TrainingSet, ema, training_set
from weir.labels import fwd_return
from weir.ml import PurgedKFold


@training_set
def trend(close: Price):
    return TrainingSet(features={"trend": close / ema(close, 20) - 1}, labels={"fwd_5": fwd_return(close, 5)})


rng = np.random.default_rng(0)
days = pd.date_range("2024-01-01", periods=300)
ts = trend.frame(pd.DataFrame({"close": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300)))}, index=days), bar="1D")
splits = PurgedKFold(n_splits=5).bind(ts)
