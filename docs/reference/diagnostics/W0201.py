# Adding a price to a volume: the two have different units.
from weir import Price, Ratio, Volume, signal


@signal
def pressure(close: Price, volume: Volume) -> Ratio:
    return (close + volume) / close
