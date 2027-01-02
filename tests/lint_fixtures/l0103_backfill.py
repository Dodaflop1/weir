"""L0103: gaps filled from after them. Read by tests/test_lint.py, never run."""
import pandas as pd
import polars as pl
import torch.nn.functional as F
from scipy import interpolate

df = pd.read_csv("bars.csv")

df = df.bfill()  # expect: L0103 note
df = df.backfill()  # expect: L0103 note
df = df.ffill().bfill()  # expect: L0103 note
df["x"] = df["x"].fillna(method="bfill")  # expect: L0103 note
df["x"] = df["x"].fillna(method="backfill")  # expect: L0103 note
df = df.reindex(df.index, method="bfill")  # expect: L0103 note
df = df.reindex(df.index, method="nearest")  # expect: L0103 note
df = df.asfreq("D", method="backfill")  # expect: L0103 note
df = df.asfreq("D", "bfill")  # expect: L0103 note
df = df.resample("D").bfill()  # expect: L0103 note
df["x"] = df["x"].interpolate()  # expect: L0103 note
df["x"] = df["x"].interpolate(method="linear")  # expect: L0103 note
df["x"] = df["x"].interpolate("time")  # expect: L0103 note
p = pl.col("x").fill_null(strategy="backward")  # expect: L0103 note
p = pl.col("x").interpolate()  # expect: L0103 note

df = df.ffill()  # expect: none
df["x"] = df["x"].fillna(0.0)  # expect: none
df["x"] = df["x"].fillna(method="ffill")  # expect: none
df = df.reindex(df.index, method="ffill")  # expect: none
df = df.bfill(axis=1)  # expect: none
df["x"] = df["x"].interpolate(method="pad")  # expect: none
df["x"] = df["x"].interpolate(method="ffill")  # expect: none
base = df["x"].bfill().iloc[0]  # expect: none
last = df["x"].bfill().iloc[5]  # expect: L0103 note
full = df["x"].dropna().bfill()  # expect: none
full = df["x"].dropna()
full = full.interpolate()  # expect: none
part = df.dropna(how="all").bfill()  # expect: L0103 note
part = df.dropna(thresh=3).bfill()  # expect: L0103 note
part = df.dropna(subset=["x"])
part = part.bfill()  # expect: L0103 note
how = "pad"
df["x"] = df["x"].interpolate(method=how)  # expect: none
p = pl.col("x").fill_null(strategy="forward")  # expect: none
image = F.interpolate(df, scale_factor=2)  # expect: none
curve = interpolate.interp1d(df["x"], df["y"])  # expect: none
