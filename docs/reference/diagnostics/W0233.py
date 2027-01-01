# A lot of 0, meant as "no lots": leave `lot=` out to trade fractions.
from weir import Orders, Price, ema, notional, strategy


@strategy(size=notional(1_000), capital=10_000, lot=0)
def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=ema(close, 10) > ema(close, 50))
