# A $10,000 short with no stop on a coin that triples: the account goes below zero.
import numpy as np
import pandas as pd

from weir import Orders, Price, notional, strategy


@strategy(size=notional(10_000), capital=10_000)
def short_it(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=-1.0)


close = np.r_[np.full(5, 10.0), np.linspace(10.0, 30.0, 40)]
bars = pd.DataFrame({"open": close, "high": close, "low": close, "close": close},
                    index=pd.date_range("2024-01-01", periods=len(close), freq="D"))
short_it.backtest(bars).stats(periods=365, freq="D")
