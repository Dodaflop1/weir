# Comparing a price with a volume, usually the wrong column.
from weir import Bool, Price, Volume, signal


@signal
def busy(close: Price, volume: Volume) -> Bool:
    return volume > close
