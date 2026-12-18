# A 20-day average of today's developing close instead of completed daily closes.
from weir import Price, Ratio, Time, rolling_mean, signal, timeframe


@signal
def stretch(t: Time, close: Price) -> Ratio:
    day = timeframe("1D", bar="15min")
    return close / rolling_mean(day.so_far.last(close), 20, on=day) - 1
