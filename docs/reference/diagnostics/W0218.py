# A dividend of $50 on a $10 stock: probably cents entered as dollars.
import pandas as pd

from weir import Price, Ratio, Time, adjusted, lag, signal


@signal
def total_return(t: Time, close: Price) -> Ratio:
    a = adjusted(close, dividends=True)
    return a / lag(a, 1) - 1


days = pd.date_range("2026-03-02 21:00", periods=8, freq="B", tz="UTC")
bars = pd.DataFrame({"close": [10.0, 10.1, 10.2, 10.0, 9.9, 10.0, 10.1, 10.2]}, index=days)
actions = pd.DataFrame({"effective": [days[4]], "kind": ["dividend"], "value": [50.0]})
total_return.backtest(bars, actions=actions)
