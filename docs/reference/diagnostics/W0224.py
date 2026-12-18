# Averaging over the last four reports a value that needs the price: the price when?
from weir import Events, Price, Ratio, Time, rolling_mean, signal


@signal
def earnings_yield(t: Time, close: Price, eps: Events(actual=Price, bar="1D")) -> Ratio:
    return rolling_mean(eps.actual / close, 4, on=eps)
