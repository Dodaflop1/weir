# Daily bars stamped at midnight: no row is inside the 09:30-16:00 session, so none is its close.
import numpy as np
import pandas as pd

from weir import Calendar, Price, Time, session_close, signal, where

ny = Calendar.session("America/New_York", "09:30", "16:00", start="2024-01-01", end="2024-12-31")


@signal
def close_only(t: Time, close: Price) -> Price:
    return where(session_close(t, bar="1D", calendar=ny), close, np.nan)


days = pd.date_range("2024-01-02", periods=10, freq="B", tz="America/New_York")
close_only.backtest(t=days, close=100.0 + np.arange(10.0))
