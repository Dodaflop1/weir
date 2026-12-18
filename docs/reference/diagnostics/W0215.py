# A stop at an adjusted level: a price no share ever traded at.
from weir import Orders, Price, Time, adjusted, ema, strategy, units


@strategy(size=units(100))
def trend(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
    a = adjusted(close)
    return Orders(entry=a > ema(a, 50), stop=ema(a, 50))
