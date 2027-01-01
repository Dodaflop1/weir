# A gap in the closes is filled with the next close.
import pandas as pd

df = pd.read_csv("bars.csv")
df["close"] = df["close"].bfill()
