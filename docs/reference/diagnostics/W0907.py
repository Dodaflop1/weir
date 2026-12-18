# A portfolio that fills at the same close its weights were computed from.
import numpy as np
import pandas as pd

from weir import Price, Weights, cs_top, pct_change, portfolio, where


@portfolio(capital=100_000, fills="close")
def top_two(open: Price, close: Price) -> Weights:
    return Weights(where(cs_top(pct_change(close, 5), 2), 0.5, 0.0))


days = pd.date_range("2024-01-01", periods=30, freq="D", tz="UTC")
index = pd.MultiIndex.from_product([days, list("ABCDE")], names=["time", "instrument"])
rng = np.random.default_rng(0)
close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (30, 5)), axis=0)).ravel()
top_two.backtest(pd.DataFrame({"open": close, "close": close}, index=index))
