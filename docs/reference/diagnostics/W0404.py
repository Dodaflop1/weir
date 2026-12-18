# Calling one signal from another with a volume where it expects a price.
from weir import Price, Ratio, Volume, pct_change, signal


@signal
def momentum(close: Price) -> Ratio:
    return pct_change(close, 20)


@signal
def combined(close: Price, volume: Volume) -> Ratio:
    return momentum(close) + momentum(volume)
