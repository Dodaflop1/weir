"""L0151: a resampled value joined back at its bin's label. Read by tests/test_lint.py, never run."""
import pandas as pd
from pandas import DataFrame

df = pd.read_csv("bars.csv")
other = pd.read_csv("other.csv")
daily = df["close"].resample("D").last()

# --- joined back
a = df["close"].resample("D").last().reindex(df.index, method="ffill")  # expect: L0151 note
a = daily.reindex(df.index).ffill()  # expect: L0151 note
a = daily.pct_change().reindex(df.index).ffill()  # expect: L0151 note
a = daily.rolling(20).mean().reindex(df.index, method="ffill")  # expect: L0151 note
a = df.join(daily, rsuffix="_day")  # expect: L0151 note
a = df.merge(daily, left_index=True, right_index=True, how="left")  # expect: L0151 note
a = pd.merge(df, daily, left_index=True, right_index=True)  # expect: L0151 note
a = pd.merge_asof(df, daily, left_index=True, right_index=True)  # expect: L0151 note
a = daily.asfreq("h", method="ffill")  # expect: L0151 note
a = daily.resample("h").ffill()  # expect: L0151 note
df["day_close"] = daily  # expect: L0151 note
df["month"] = df["close"].resample("ME").last()  # expect: L0151 note
other["day_close"] = daily  # expect: L0151 note
other["day_close"] = other["day_close"].ffill()
a = other[["x"]].join(daily).ffill()  # expect: L0151 note
bars = df.resample("h")
a = bars["close"].max().reindex(df.index)  # expect: L0151 note
rows = df.index
a = daily.reindex(rows, method="ffill")  # expect: L0151 note
a = df["close"].resample("D", label="right", closed="right").last().reindex(df.index)  # expect: L0151 note
a = df["close"].resample("D").last().shift(-1).reindex(df.index)  # expect: L0101 L0151 note

# --- after the bin has closed
a = daily.shift(1).reindex(df.index, method="ffill")  # expect: none
a = daily.shift().reindex(df.index, method="ffill")  # expect: none
known = daily.shift(1)
a = df.join(known, rsuffix="_day")  # expect: none
a = df["close"].resample("D", label="right", closed="left").last().reindex(df.index)  # expect: none
a = df["close"].resample("4h", label="right").last().reindex(df.index)  # expect: none

a = df["open"].resample("D").first().reindex(df.index, method="ffill")  # expect: none
a = bars["open"].first().reindex(df.index)  # expect: none

# --- never joined onto finer rows
a = daily.ffill()  # expect: none
a = df["close"].resample("D").last().dropna()  # expect: none
a = daily.reindex(pd.date_range("2020-01-01", "2021-01-01"))  # expect: none
volume = df["volume"].resample("D").sum()
a = pd.merge(daily, volume, left_index=True, right_index=True)  # expect: none
a = daily.to_frame().join(volume)  # expect: none
days = df.resample("D").agg({"close": "last"})
days["volume"] = df["volume"].resample("D").sum()  # expect: none
table = pd.DataFrame()
table["volume"] = df["volume"].resample("D").sum()  # expect: none
yearly = ((1 + df["ret"]).resample("YE").prod() - 1).reset_index()
yearly["percent"] = yearly["ret"] * 100  # expect: none
daily_bars = pd.read_csv("daily.csv")
a = df["close"].resample("D").last().reindex(daily_bars.index).ffill()  # expect: none
named = DataFrame(df["volume"].resample("D").sum())
named["close"] = df["close"].resample("D").last().ffill()  # expect: none
rule = dict(rule="D", label="right", closed="left")
a = df["close"].resample(**rule).last().reindex(df.index)  # expect: none
parts = {}
parts["volume"] = df["volume"].resample("D").sum()  # expect: none
a = df["close"].resample("h").ffill()  # expect: none
a = df.join(other)  # expect: none
monthly = pd.read_csv("macro.csv")
a = df["close"].resample("ME").last().reindex(monthly.index)  # expect: none
monthly["close"] = df["close"].resample("ME").last()  # expect: none
a = df.resample("W").last().stack().to_frame("x").join(other)  # expect: none
moved = df["close"].resample("D").last()
moved.index = moved.index + pd.Timedelta("1D")
a = moved.reindex(df.index, method="ffill")  # expect: none
