# A panel put together by instrument: the ids are read as times, and the dates as instruments.
import pandas as pd

from weir import Price, Ratio, lag, signal


@signal
def daily_return(close: Price) -> Ratio:
    return close / lag(close, 1) - 1


days = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
panel = pd.concat({10107: pd.DataFrame({"close": [370.9, 370.6, 367.9]}, index=days),
                   14593: pd.DataFrame({"close": [185.6, 184.2, 181.9]}, index=days)})
daily_return.backtest(panel)  # panel.swaplevel().sort_index() is (time, instrument)
