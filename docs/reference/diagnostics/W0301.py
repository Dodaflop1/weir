# The window length is a series, but windows must be constants known at compile time.
from weir import Price, Ratio, rolling_mean, signal


@signal
def trend(close: Price, lookback: Ratio) -> Ratio:
    return close / rolling_mean(close, lookback) - 1
