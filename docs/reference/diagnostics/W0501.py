# Saving a strategy whose fills are capped by the fill bar's own volume (a backtest-only lookahead).
from weir import Capacity, Orders, Price, Volume, lag, strategy


@strategy(capacity=Capacity(0.1, open_from="fill_bar"))
def breakout(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
    return Orders(entry=close > lag(high, 1), exit=close < lag(low, 1))


breakout.save("breakout.weir-ir")
