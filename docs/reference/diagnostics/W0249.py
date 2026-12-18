# A slippage series in the rules and a commission on the decorator: both say what the costs are.
from weir import Costs, Orders, Price, ema, notional, strategy


@strategy(size=notional(10_000), capital=10_000, costs=Costs(commission_pct=0.05))
def trend(open: Price, high: Price, low: Price, close: Price, spread: Price) -> Orders:
    return Orders(entry=ema(close, 10) > ema(close, 50), costs=Costs(slippage=spread / 2))
