# Times in seconds since 1970: Weir reads whole numbers as microseconds.
import numpy as np

from weir import Ratio, Time, signal, year


@signal
def in_year(t: Time) -> Ratio:
    return year(t)


in_year.backtest(t=np.array([1704153600, 1704240000, 1704326400]))  # gives 1970, not 2024
