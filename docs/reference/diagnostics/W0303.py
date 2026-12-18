# Passing a pandas Series of data into the signal body instead of as an input.
import numpy as np
import pandas as pd

from weir import Price, Ratio, signal

benchmark = pd.Series(100.0 + np.arange(5.0))


@signal
def relative(close: Price) -> Ratio:
    return close / benchmark - 1
