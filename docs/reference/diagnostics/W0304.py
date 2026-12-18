# A Python `if` on a series: the condition has no single value when the signal compiles.
from weir import Price, Ratio, signal


@signal
def direction(open: Price, close: Price) -> Ratio:
    if close > open:
        return close / open - 1
    return open / close - 1
