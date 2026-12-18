# A three-day timeframe: multi-day periods have no agreed origin.
from weir import Price, Ratio, Time, rolling_mean, signal, timeframe


@signal
def trend(t: Time, close: Price) -> Ratio:
    three_days = timeframe("3D", bar="1h")
    return close / rolling_mean(three_days.last(close), 10) - 1
