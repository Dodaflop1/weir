# Declared to return a ratio, but the body returns a price difference.
from weir import Price, Ratio, lag, signal


@signal
def change(close: Price) -> Ratio:
    return close - lag(close, 1)
