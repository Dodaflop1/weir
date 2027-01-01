# Quintiles of 4 instruments: the group can't fill 5 buckets, so every row is NaN.
import numpy as np
import pandas as pd

from weir import Category, Price, cs_bucket, pct_change, signal


@signal
def quintile(close: Price) -> Category:
    return cs_bucket(pct_change(close, 5), 5)


days = pd.date_range("2024-01-01", periods=30, freq="D", tz="UTC")
index = pd.MultiIndex.from_product([days, list("ABCD")], names=["time", "instrument"])
rng = np.random.default_rng(0)
close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (30, 4)), axis=0)).ravel()
quintile.backtest(pd.DataFrame({"close": close}, index=index))
