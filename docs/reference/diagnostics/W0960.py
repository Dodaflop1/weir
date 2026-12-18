# A strategy sized at five contracts in a prop-firm account that allows two.
import numpy as np
import pandas as pd

from weir import Orders, Price, contracts, ema, strategy
from weir.account_rules import AccountRules

rules = AccountRules(calendar="24/7", tz="America/New_York", max_contracts=2)


@strategy(size=contracts(5, point_value=20.0), capital=50_000, account_rules=rules, bar="1h")
def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=close > ema(close, 10), exit=close < ema(close, 10))


hours = pd.date_range("2024-03-04 05:00", periods=24 * 5, freq="h", tz="UTC")
c = 18_000 + np.cumsum(np.random.default_rng(0).normal(0, 5, len(hours)))
bars = pd.DataFrame({"open": c, "high": c + 3, "low": c - 3, "close": c}, index=hours)
trend.backtest(bars)
