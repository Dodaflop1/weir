# An hourly bar that, had its high come before its low, would breach the trailing drawdown.
import pandas as pd

from weir import Orders, Price, contracts, strategy
from weir.account_rules import AccountRules, MaxDrawdown

rules = AccountRules(calendar="24/7", tz="America/New_York",
                     max_drawdown=MaxDrawdown(1_000, trail="intraday"))


@strategy(size=contracts(10, point_value=2.0), capital=50_000, account_rules=rules, bar="1h")
def hold(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=1.0)


times = pd.date_range("2024-03-05 14:00", periods=3, freq="h", tz="UTC")
bars = pd.DataFrame({"open": [18_000.0, 18_000, 18_035],
                     "high": [18_000.0, 18_040, 18_040],  # 40 points up from the open...
                     "low": [18_000.0, 17_985, 18_030],   # ...and 15 down: which came first?
                     "close": [18_000.0, 18_035, 18_035]}, index=times)
hold.backtest(bars)
