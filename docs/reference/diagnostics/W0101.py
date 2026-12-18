# A negative lag reads the next row: tomorrow's close, today.
from weir import Price, Ratio, lag, signal


@signal
def tomorrow(close: Price) -> Ratio:
    return lag(close, -1) / close - 1
