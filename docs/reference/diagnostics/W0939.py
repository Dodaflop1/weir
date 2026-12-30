# Two instruments in one table, with the instrument's name as an ordinary column.
import pandas as pd

from weir import Price, rolling_mean, signal


@signal
def average(close: Price) -> Price:
    return rolling_mean(close, 2)


table = pd.DataFrame({"timestamp": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"]),
                      "instrument": ["AAPL", "MSFT", "AAPL", "MSFT"],
                      "close": [185.6, 370.9, 184.2, 370.6]})
average.backtest(table)  # table.set_index(["timestamp", "instrument"]) runs each on its own
