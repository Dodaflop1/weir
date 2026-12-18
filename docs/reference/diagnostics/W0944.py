# A benchmark given as daily returns, with no starting row before its first return.
import numpy as np
import pandas as pd

from weir import Returns

days = pd.bdate_range("2024-01-02", periods=250)
daily = pd.Series(np.random.default_rng(0).normal(0.0004, 0.01, 250), index=days, name="index")
benchmark = Returns(daily)  # the first return has no print before it to start from
