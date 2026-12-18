# A quoted spread, a price, given as a percent slippage, which takes a Ratio in percent.
from weir import Costs, Orders, Price, ema, notional, strategy


@strategy(size=notional(10_000), capital=10_000)
def trend(open: Price, high: Price, low: Price, close: Price, spread: Price) -> Orders:
    return Orders(entry=ema(close, 10) > ema(close, 50), costs=Costs(slippage_pct=spread / 2))
