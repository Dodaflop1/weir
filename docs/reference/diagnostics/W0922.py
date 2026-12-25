# The market's return is one number per day, the same for every instrument: it can't explain their differences.
import numpy as np
import pandas as pd

from weir import Price, Ratio, cs_mean, cs_residual, pct_change, signal


@signal
def without_market(close: Price) -> Ratio:
    ret = pct_change(close, 1)
    return cs_residual(ret, cs_mean(ret))


days = pd.date_range("2024-01-01", periods=30, freq="D", tz="UTC")
index = pd.MultiIndex.from_product([days, list("ABCDE")], names=["time", "instrument"])
rng = np.random.default_rng(0)
close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (30, 5)), axis=0)).ravel()
without_market.backtest(pd.DataFrame({"close": close}, index=index))
