# A rolling mean over daily closes and intraday closes at once: 20 of what?
from weir import Price, Ratio, Time, rolling_mean, signal, timeframe


@signal
def gap(t: Time, close: Price) -> Ratio:
    day = timeframe("1D", bar="15min")
    return rolling_mean(close - day.last(close), 20) / close
