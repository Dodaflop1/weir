# An hourly strategy compared with daily index closes stamped with their date alone (midnight).
import numpy as np
import pandas as pd

from weir import Orders, Price, ema, strategy


@strategy
def cross(open: Price, high: Price, low: Price, close: Price) -> Orders:
    up = ema(close, 12) > ema(close, 48)
    return Orders(entry=up, exit=~up)


hours = pd.date_range("2024-01-01", periods=24 * 60, freq="h", tz="UTC")
rng = np.random.default_rng(0)
c = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, len(hours))))
bars = pd.DataFrame({"open": c, "high": c * 1.001, "low": c * 0.999, "close": c}, index=hours)
days = pd.date_range("2024-01-01", periods=60, freq="D", tz="UTC")  # 00:00, not the close's time
index = pd.Series(4_700 * np.exp(np.cumsum(rng.normal(0, 0.01, 60))), index=days)

res = cross.backtest(bars)
res.stats(periods=365, freq="D", benchmark=index)
