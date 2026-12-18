# An input without a unit annotation.
from weir import Price, Ratio, signal


@signal
def spread(close: Price, fair) -> Ratio:
    return close / fair - 1
