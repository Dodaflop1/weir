# Each bar gets the first news after it.
import pandas as pd

bars = pd.read_csv("bars.csv", parse_dates=["t"])
news = pd.read_csv("news.csv", parse_dates=["t"])
joined = pd.merge_asof(bars, news, on="t", direction="forward")
