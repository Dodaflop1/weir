# One 0/1 exposure per sector, for 17 sectors: `absorb=sector` does this for any number of them.
from weir import Category, Price, Ratio, cs_residual, pct_change, signal


@signal
def neutral(close: Price, sector: Category) -> Ratio:
    return cs_residual(pct_change(close, 20), [sector == k for k in range(17)])
