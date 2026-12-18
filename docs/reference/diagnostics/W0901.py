# Today's 50 index members, four years back: no stock in the panel ever delists.
import numpy as np
import pandas as pd

from weir import Price, Ratio, cs_rank, pct_change, signal


@signal
def momentum(close: Price) -> Ratio:
    return cs_rank(pct_change(close, 12), pct=True)


weeks = pd.date_range("2020-01-03", periods=4 * 52, freq="7D")
names = [f"S{j:02d}" for j in range(50)]
index = pd.MultiIndex.from_product([weeks, names], names=["time", "instrument"])
rng = np.random.default_rng(0)
close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (len(weeks), 50)), axis=0))
momentum.backtest(pd.DataFrame({"close": close.ravel()}, index=index))
