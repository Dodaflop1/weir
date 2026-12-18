# An event input without `bar=`: Weir can't tell when each row ends.
from weir import Events, Price, Ratio, Time, signal


@signal
def surprise(t: Time, close: Price, eps: Events(actual=Price)) -> Ratio:
    return eps.actual / close
