# Five basis points typed as a fraction (0.0005) in a field that is in percent.
from weir import Costs, Orders, Price, ema, notional, strategy


@strategy(size=notional(10_000), capital=10_000, costs=Costs(slippage_pct=0.0005))
def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=ema(close, 10) > ema(close, 50))
