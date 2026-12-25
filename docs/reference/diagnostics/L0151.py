# Each day's close lands on that day's first row, at 00:00.
import pandas as pd

df = pd.read_csv("hourly.csv", index_col="t", parse_dates=["t"])
daily = df["close"].resample("D").last()
df["day_close"] = daily.reindex(df.index, method="ffill")
