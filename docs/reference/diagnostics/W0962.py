# Hourly futures bars missing the 14:00 bar, so the 15:10 flat-by rule closes the position late.
import pandas as pd

from weir import Calendar, Orders, Price, contracts, strategy
from weir.account_rules import AccountRules

cme = Calendar.session("America/Chicago", "17:00", "16:00", start="2024-01-01", end="2024-12-31")
rules = AccountRules(calendar=cme, flat_by="15:10")


@strategy(size=contracts(1, point_value=20.0), capital=50_000, account_rules=rules, bar="1h")
def hold(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=1.0)


times = pd.DatetimeIndex(["2024-03-05 11:00", "2024-03-05 12:00", "2024-03-05 13:00",
                          "2024-03-05 15:00"], tz="America/Chicago")  # no 14:00 bar
bars = pd.DataFrame({"open": [18_000.0, 18_010, 18_020, 18_000], "high": [18_015.0, 18_025, 18_030, 18_010],
                     "low": [17_995.0, 18_005, 18_010, 17_990], "close": [18_010.0, 18_020, 18_015, 18_005]},
                    index=times)
hold.backtest(bars)
