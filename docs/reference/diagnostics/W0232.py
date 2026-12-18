# An expiry on a market entry: it fills at the next open, so there is nothing to expire.
from weir import Orders, Price, contracts, ema, strategy


@strategy(size=contracts(1), capital=10_000)
def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=ema(close, 10) > ema(close, 50), expire=3)
