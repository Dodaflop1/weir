# Normalising by the full-sample mean: `.mean()` averages over the future too.
from weir import Price, Ratio, signal


@signal
def stretch(close: Price) -> Ratio:
    return close / close.mean() - 1
