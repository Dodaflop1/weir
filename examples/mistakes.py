"""A signal with five classic research bugs. Weir reports all of them at once."""
from weir import Price, Ratio, Volume, lag, log, rolling_std, signal


@signal
def buggy(close: Price, vol: Volume) -> Ratio:
    tomorrow = lag(close, -1)                 # peeks at the future
    norm = close / close.mean()               # full-sample mean: lookahead
    pressure = close + vol                    # price + volume
    vol_ok = vol > close                      # compares volume with price
    trend = log(close)                        # log of a currency amount
    return norm
