# A regression per sector already has an intercept per sector.
from weir import Category, Price, Ratio, cs_residual, pct_change, signal


@signal
def neutral(close: Price, beta: Ratio, sector: Category) -> Ratio:
    return cs_residual(pct_change(close, 20), beta, by=sector, absorb=sector)
