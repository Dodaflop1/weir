# Asking for the first print of a table that has no periods.
from weir import Events, Price, Ratio, Time, signal


@signal
def revision(t: Time, close: Price, eps: Events(actual=Price, bar="1D")) -> Ratio:
    return eps.latest(eps.actual) / eps.first(eps.actual) - 1
