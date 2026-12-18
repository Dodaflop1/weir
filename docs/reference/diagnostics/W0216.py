# Adjusting a return, which has no scale to adjust.
from weir import Price, Ratio, Time, adjusted, pct_change, signal


@signal
def momentum(t: Time, close: Price) -> Ratio:
    return adjusted(pct_change(close, 20))
