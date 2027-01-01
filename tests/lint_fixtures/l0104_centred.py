"""L0104: centred windows. Read by tests/test_lint.py, never run."""
import pandas as pd
import polars as pl

df = pd.read_csv("bars.csv")

m = df["x"].rolling(21, center=True).mean()  # expect: L0104 note
m = df["x"].rolling(window=21, min_periods=1, center=True).mean()  # expect: L0104 note
m = df.groupby("ticker")["x"].rolling(21, center=True).std()  # expect: L0104 note
m = pl.col("x").rolling_mean(window_size=21, center=True)  # expect: L0104 note
m = pl.col("x").rolling_quantile(0.5, window_size=21, center=True)  # expect: L0104 note

m = df["x"].rolling(21).mean()  # expect: none
m = df["x"].rolling(21, center=False).mean()  # expect: none
m = pl.col("x").rolling_mean(window_size=21, center=False)  # expect: none
m = df["x"].rolling(5, center=True).max().shift(-2)  # expect: L0104 note L0101
m = df["x"].rolling(5, center=True).max().shift(2)  # expect: none
m = df["x"].rolling(5, center=True).max().shift(1)  # expect: L0104 note
m = df["x"].rolling(window, center=True).max().shift(1)  # expect: L0104 note
m = df["x"].rolling(2 * k + 1, center=True).max().shift(k)  # expect: none
m = pd.Series(precisions).rolling(5, center=True).mean()  # expect: none
title = "smoothed".center(40)  # expect: none
