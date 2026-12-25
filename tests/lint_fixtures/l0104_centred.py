"""L0104: centred windows. Read by tests/test_lint.py, never run."""
import pandas as pd
import polars as pl

df = pd.read_csv("bars.csv")

m = df["x"].rolling(21, center=True).mean()  # expect: L0104
m = df["x"].rolling(window=21, min_periods=1, center=True).mean()  # expect: L0104
m = df.groupby("ticker")["x"].rolling(21, center=True).std()  # expect: L0104
m = pl.col("x").rolling_mean(window_size=21, center=True)  # expect: L0104
m = pl.col("x").rolling_quantile(0.5, window_size=21, center=True)  # expect: L0104

m = df["x"].rolling(21).mean()  # expect: none
m = df["x"].rolling(21, center=False).mean()  # expect: none
m = pl.col("x").rolling_mean(window_size=21, center=False)  # expect: none
title = "smoothed".center(40)  # expect: none
