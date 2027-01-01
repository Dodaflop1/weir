# The last bar of a day, found by looking at the next bar.
import pandas as pd

df = pd.read_csv("bars.csv", parse_dates=["t"])
date = df["t"].dt.date
df["last_bar"] = date.shift(-1) != date
