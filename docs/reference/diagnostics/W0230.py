# A market-on-close decided from the trade: the order must be placed before the trade is known.
from weir import Orders, Price, Trade, ema, notional, strategy


@strategy(size=notional(1_000), capital=10_000)
def ten_bars(open: Price, high: Price, low: Price, close: Price, trade: Trade) -> Orders:
    return Orders(entry=ema(close, 10) > ema(close, 50), exit_on_close=trade.bars >= 10)
