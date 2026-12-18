# Filling gaps with back-fill copies the next valid price into the past.
from weir import Price, Ratio, bfill, pct_change, signal


@signal
def returns(close: Price) -> Ratio:
    return pct_change(bfill(close), 1)
