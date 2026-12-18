# A prop-firm evaluation where buying dips in a falling market reaches the maximum drawdown.
import numpy as np
import pandas as pd

from weir import Orders, Price, contracts, ema, strategy
from weir.account_rules import AccountRules, MaxDrawdown

rules = AccountRules(calendar="24/7", tz="America/New_York", max_drawdown=MaxDrawdown(2_000))


@strategy(size=contracts(2, point_value=20.0), capital=50_000, account_rules=rules, bar="1h")
def dip_buyer(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=close < ema(close, 10), exit=close > ema(close, 10))


hours = pd.date_range("2024-03-04", periods=24 * 10, freq="h", tz="UTC")
c = 18_000 - 4.0 * np.arange(len(hours))  # the market falls all fortnight
bars = pd.DataFrame({"open": c + 2, "high": c + 2, "low": c - 2, "close": c - 2}, index=hours)
dip_buyer.backtest(bars)
