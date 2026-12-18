# Starting a scan from a series: the initial state must be a constant.
from weir import Price, maximum, scan, signal


@signal
def running_high(high: Price) -> Price:
    return scan(high, lambda best: maximum(best, high), unit=Price)
