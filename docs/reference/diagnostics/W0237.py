# A daily loss limit larger than the drawdown limit: the drawdown always stops the account first.
from weir import Orders, Price, contracts, ema, strategy
from weir.account_rules import AccountRules, DailyLoss, MaxDrawdown

rules = AccountRules(calendar="24/7", tz="UTC",
                     daily_loss=DailyLoss(3_000), max_drawdown=MaxDrawdown(2_000))


@strategy(size=contracts(1), capital=50_000, bar="1h", account_rules=rules)
def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=ema(close, 10) > ema(close, 50))
