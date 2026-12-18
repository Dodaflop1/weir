# A crypto strategy that trades every day, compared with a stock index that prints on weekdays.
import numpy as np
import pandas as pd

from weir import Orders, Price, ema, strategy


@strategy
def cross(open: Price, high: Price, low: Price, close: Price) -> Orders:
    up = ema(close, 5) > ema(close, 20)
    return Orders(entry=up, exit=~up)


days = pd.date_range("2024-01-01", "2024-12-31", freq="D", tz="UTC")
rng = np.random.default_rng(0)
coin = 100 * np.exp(np.cumsum(rng.normal(0.001, 0.03, len(days))))
bars = pd.DataFrame({"open": coin, "high": coin * 1.01, "low": coin * 0.99, "close": coin}, index=days)
spx = pd.Series(4_700 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, len(days)))), index=days)
spx = spx[spx.index.dayofweek < 5]  # no prints at the weekend

res = cross.backtest(bars)
res.stats(periods=365, freq="D", benchmark=spx)
