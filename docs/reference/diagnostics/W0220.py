# A signal output built on restated earnings: final figures stamped with the first print's time.
from weir import Events, Price, Ratio, Time, signal


@signal
def surprise(t: Time, close: Price,
             eps: Events(actual=Price, bar="1D", period=True, vintage="restated")) -> Ratio:
    return eps.actual / close
