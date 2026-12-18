# 300% of equity per entry on a 2x margin account (initial 50%): each entry is cut to fit.
import numpy as np
import pandas as pd

from weir import Margin, Orders, Price, ema, percent_of_equity, strategy


@strategy(size=percent_of_equity(300), capital=10_000, margin=Margin(initial=0.5, maintenance=0.1, liquidation_fee_pct=1.0))
def levered(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=ema(close, 5) > ema(close, 20), exit=ema(close, 5) < ema(close, 20))


close = 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, 200)))
bars = pd.DataFrame({"open": close, "high": close * 1.002, "low": close * 0.998, "close": close},
                    index=pd.date_range("2024-01-01", periods=200, freq="D"))
levered.backtest(bars)
