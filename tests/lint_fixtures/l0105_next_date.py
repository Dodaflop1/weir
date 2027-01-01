"""L0105: the next row's date. Read by tests/test_lint.py, never run."""
import pandas as pd
import polars as pl

df = pd.read_csv("bars.csv")
date = df["t"].dt.date

last_bar = date.shift(-1) != date  # expect: L0105
last_bar = df["t"].dt.date.shift(-1) != df["t"].dt.date  # expect: L0105
last_bar = df["t"].dt.normalize().shift(-1) != df["t"].dt.normalize()  # expect: L0105
last_bar = df["t"].dt.day.shift(-1) != df["t"].dt.day  # expect: L0105
last_bar = df["date"].shift(-1) != df["date"]  # expect: L0105
last_bar = df["trade_date"].shift(-1) != df["trade_date"]  # expect: L0105
last_bar = df["session"].shift(periods=-1) != df["session"]  # expect: L0105
last_bar = df.index.to_series().shift(-1).isna()  # expect: L0105
last_bar = pl.col("timestamp").shift(-1).over("ticker")  # expect: L0105

first_bar = date.shift(1) != date  # expect: none
first_bar = df["date"].shift() != df["date"]  # expect: none
df.index = df.index.shift(-1, freq="D")  # expect: none
df["next"] = df["date"].shift(-1, freq="D")  # expect: L0105
dates = df.index
moved = dates.shift(-1)  # expect: none
moved = pd.date_range("2024-01-01", periods=9).shift(-1)  # expect: none
last_bar = dates.to_series().shift(-1).isna()  # expect: L0105
signal = df["day_close"].shift(-1)  # expect: L0101
