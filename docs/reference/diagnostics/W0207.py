# A five-minute window in a signal that has no timestamp input.
from weir import Price, Ratio, rolling_mean, signal


@signal
def stretch(close: Price) -> Ratio:
    return close / rolling_mean(close, "5min") - 1
