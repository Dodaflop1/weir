# A fully invested equal-weight book (`cash_buffer=0`) whose stocks gap up at the next open.
import numpy as np
import pandas as pd

from weir import Price, Weights, cs_count, portfolio


@portfolio(capital=100_000, cash_buffer=0.0)
def equal_weight(open: Price, close: Price) -> Weights:
    return Weights(1.0 / cs_count(close))


days = pd.date_range("2024-01-01", periods=30, freq="D", tz="UTC")
index = pd.MultiIndex.from_product([days, list("ABCDE")], names=["time", "instrument"])
rng = np.random.default_rng(0)
close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (30, 5)), axis=0))
gap = np.vstack([np.ones(5), 1 + rng.normal(0, 0.01, (29, 5))])      # each open vs. the previous close
open_ = np.vstack([close[:1], close[:-1]]) * gap
equal_weight.backtest(pd.DataFrame({"open": open_.ravel(), "close": close.ravel()}, index=index))
