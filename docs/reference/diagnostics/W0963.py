# A prop-firm evaluation whose data runs out before it reaches the target or a loss limit.
import numpy as np
import pandas as pd

from weir import Orders, Price, contracts, ema, strategy
from weir.account_rules import AccountRules, MaxDrawdown

rules = AccountRules(calendar="24/7", tz="America/New_York", max_drawdown=MaxDrawdown(2_000), target=3_000)


@strategy(size=contracts(1, point_value=20.0), capital=50_000, account_rules=rules, bar="1h")
def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=close > ema(close, 10), exit=close < ema(close, 10))


hours = pd.date_range("2024-03-04 05:00", periods=24 * 3, freq="h", tz="UTC")  # only three days of data
c = 18_000 + np.cumsum(np.random.default_rng(0).normal(0, 3, len(hours)))
bars = pd.DataFrame({"open": c, "high": c + 2, "low": c - 2, "close": c}, index=hours)
trend.backtest(bars)
