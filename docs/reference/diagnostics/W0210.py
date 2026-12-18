# A tick size far too small for fixed-point prices.
from weir import Price, Ratio, signal


@signal
def change(close: Price(tick=1e-30)) -> Ratio:
    return close / close - 1
