# Returning a plain number: a signal must return a series.
from weir import Price, Ratio, signal


@signal
def threshold(close: Price) -> Ratio:
    return 0.5
