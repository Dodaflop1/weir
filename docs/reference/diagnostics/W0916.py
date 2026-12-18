# A broker's maintenance margin read in percent (25) where Weir expects a fraction (0.25).
import numpy as np
import pandas as pd

from weir import Margin, Orders, Price, Ratio, ema, notional, strategy


@strategy(size=notional(10_000), capital=10_000,
          margin=Margin(initial=0.5, maintenance=0.1, liquidation_fee_pct=1.0))
def trend(open: Price, high: Price, low: Price, close: Price, mm: Ratio) -> Orders:
    return Orders(entry=ema(close, 5) > ema(close, 20), exit=ema(close, 5) < ema(close, 20),
                  maintenance_margin=mm)


close = 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, 200)))
bars = pd.DataFrame({"open": close, "high": close * 1.002, "low": close * 0.998, "close": close, "mm": 25.0},
                    index=pd.date_range("2024-01-01", periods=200, freq="D"))
trend.backtest(bars)
