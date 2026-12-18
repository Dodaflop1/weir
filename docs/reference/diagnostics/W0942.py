# A weekday stock strategy compared with bitcoin, which prints every day of the week.
import numpy as np
import pandas as pd

from weir import Orders, Price, ema, strategy


@strategy
def cross(open: Price, high: Price, low: Price, close: Price) -> Orders:
    up = ema(close, 5) > ema(close, 20)
    return Orders(entry=up, exit=~up)


days = pd.date_range("2024-01-01", "2024-12-31", freq="D", tz="UTC")
rng = np.random.default_rng(0)
btc = pd.Series(40_000 * np.exp(np.cumsum(rng.normal(0.001, 0.03, len(days)))), index=days)
stock = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, len(days))))
bars = pd.DataFrame({"open": stock, "high": stock * 1.01, "low": stock * 0.99, "close": stock}, index=days)
bars = bars[bars.index.dayofweek < 5]  # the stock trades on weekdays only

res = cross.backtest(bars)
res.stats(periods=365, freq="D", benchmark=btc)
