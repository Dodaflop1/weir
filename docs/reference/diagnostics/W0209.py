# Averaging a sector code as if it were a number.
from weir import Category, Price, Ratio, rolling_mean, signal


@signal
def drift(close: Price, sector: Category) -> Ratio:
    return rolling_mean(sector, 20)
