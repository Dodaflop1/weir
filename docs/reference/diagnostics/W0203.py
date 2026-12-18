# The log of a price depends on the currency; the log of a ratio of prices doesn't.
from weir import Price, Ratio, log, signal


@signal
def log_level(close: Price) -> Ratio:
    return log(close)
