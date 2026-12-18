# Quarterly events that don't say whether they are point-in-time or restated.
from weir import Events, Price, Ratio, Time, signal


@signal
def surprise(t: Time, close: Price, eps: Events(actual=Price, bar="1D", period=True)) -> Ratio:
    return eps.actual / close
