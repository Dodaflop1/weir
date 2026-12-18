# Hourly bars rebuilt from minute bars that cover only part of their window: shift_0 isn't the baseline.
import numpy as np
import pandas as pd

from weir import Costs, Orders, Price, ema, strategy, where
from weir.research import fragility


@strategy(costs=Costs(commission_pct=0.02))
def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=where(ema(close, 10) > ema(close, 40), 1.0, -1.0), when_in_position="reverse")


rng = np.random.default_rng(0)
close = 100 * np.cumprod(1 + 0.001 * (rng.random(20 * 1440) - 0.49))
minutes = pd.DataFrame({"open": np.r_[100.0, close[:-1]], "close": close},
                       index=pd.date_range("2024-01-01", periods=len(close), freq="1min"))
minutes["high"] = minutes[["open", "close"]].max(axis=1)
minutes["low"] = minutes[["open", "close"]].min(axis=1)
hours = minutes.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"})
fragility(trend, hours, base=minutes.iloc[: 10 * 1440], periods=24 * 365, freq=None, drop_best=(), workers=1)
