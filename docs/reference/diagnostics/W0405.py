# A stop given as a fraction (a ratio) where a price level is expected.
from weir import Orders, Price, lag, pct_change, rolling_std, strategy


@strategy
def breakout(open: Price, high: Price, low: Price, close: Price) -> Orders:
    vol = rolling_std(pct_change(close, 1), 20)
    return Orders(entry=close > lag(high, 1), stop=1 - 2 * vol)
