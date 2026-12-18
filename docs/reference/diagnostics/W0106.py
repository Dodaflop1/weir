# A market-on-close exit that depends on the very close it is supposed to fill at.
from weir import Orders, Price, lag, strategy


@strategy
def fade(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=close > lag(high, 1), exit_on_close=close < open)
