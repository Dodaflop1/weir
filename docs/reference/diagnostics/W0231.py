# R is measured to the stop, and this strategy has none.
from weir import Orders, Price, Trade, ema, notional, strategy


@strategy(size=notional(1_000), capital=10_000)
def two_r(open: Price, high: Price, low: Price, close: Price, trade: Trade) -> Orders:
    return Orders(entry=ema(close, 10) > ema(close, 50), exit=trade.open_r > 2.0)
