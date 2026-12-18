# A prop-firm daily loss limit with no calendar: Weir can't tell when a trading day ends.
from weir import Orders, Price, contracts, ema, strategy
from weir.account_rules import AccountRules, DailyLoss


@strategy(size=contracts(1), capital=50_000, bar="1h",
          account_rules=AccountRules(daily_loss=DailyLoss(1_000)))
def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=ema(close, 10) > ema(close, 50))
