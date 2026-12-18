# A scan that carries a price, but its state has the default unit, ratio.
from weir import Price, scan, signal


@signal
def last_close(close: Price) -> Price:
    return scan(0.0, lambda prev: close)
