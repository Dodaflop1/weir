# Account rules without `bar=`: Weir can't tell which bar closes the trading day.
from weir import Orders, Price, contracts, ema, strategy
from weir.account_rules import AccountRules, DailyLoss


@strategy(size=contracts(1), capital=50_000,
          account_rules=AccountRules(calendar="24/7", tz="UTC", daily_loss=DailyLoss(1_000)))
def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=ema(close, 10) > ema(close, 50))
