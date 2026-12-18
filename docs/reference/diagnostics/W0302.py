# Adding a condition to a number: a comparison is a boolean, not 0 or 1.
from weir import Price, Ratio, lag, signal


@signal
def score(open: Price, close: Price) -> Ratio:
    return (close > open) + (close > lag(close, 1))
