# Splits that don't know when the labels are known: neighbours' labels overlap the test rows.
import numpy as np
import pandas as pd

from weir import Price, TrainingSet, lag, training_set
from weir.labels import fwd_return
from weir.ml import cross_validate


@training_set
def momentum(close: Price):
    return TrainingSet(features={"mom_5": close / lag(close, 5) - 1}, labels={"fwd_5": fwd_return(close, 5)})


class Halves:
    """The first half against the second, as scikit-learn's KFold(2) splits it."""

    def split(self, X, y=None, groups=None):
        first, second = np.array_split(np.arange(len(X)), 2)
        yield second, first
        yield first, second


rng = np.random.default_rng(0)
days = pd.date_range("2024-01-01", periods=300)
ts = momentum.frame(pd.DataFrame({"close": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300)))}, index=days), bar="1D")
cross_validate(ts, lambda X, y: y.mean(), lambda mean, X: np.full(len(X), mean), cv=Halves(), label="fwd_5",
               metric="mse")
