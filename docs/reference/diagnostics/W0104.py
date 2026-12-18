# A centred moving average: half of the window lies in the future.
from weir import Price, Ratio, signal


@signal
def detrended(close: Price) -> Ratio:
    return close / close.rolling(20, center=True).mean() - 1
