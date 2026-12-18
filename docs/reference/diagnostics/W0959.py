# A prop-firm account allowing three trades a day, run on a strategy that trades every other hour.
import numpy as np
import pandas as pd

from weir import Orders, Price, contracts, lag, strategy
from weir.account_rules import AccountRules

rules = AccountRules(calendar="24/7", tz="America/New_York", max_trades_per_day=3)


@strategy(size=contracts(1, point_value=20.0), capital=50_000, account_rules=rules, bar="1h")
def scalper(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=close > lag(close, 1), exit=close < lag(close, 1))


hours = pd.date_range("2024-03-04 05:00", periods=24 * 3, freq="h", tz="UTC")
c = 18_000 + np.where(np.arange(len(hours)) % 2 == 0, 5.0, -5.0)  # up one hour, down the next
bars = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c}, index=hours)
scalper.backtest(bars)
