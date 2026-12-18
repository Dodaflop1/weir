# Z-scores as weights in a long-only portfolio: the below-average half asks for short positions.
import numpy as np
import pandas as pd

from weir import Price, Weights, cs_sum, cs_zscore, pct_change, portfolio


@portfolio(capital=100_000)
def momentum(open: Price, close: Price) -> Weights:
    z = cs_zscore(pct_change(close, 5))
    return Weights(z / cs_sum(abs(z)))


days = pd.date_range("2024-01-01", periods=30, freq="D", tz="UTC")
index = pd.MultiIndex.from_product([days, list("ABCDE")], names=["time", "instrument"])
rng = np.random.default_rng(0)
close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (30, 5)), axis=0)).ravel()
momentum.backtest(pd.DataFrame({"open": close, "close": close}, index=index))
