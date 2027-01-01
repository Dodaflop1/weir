# Half of the 21 rows lie after the row the average is put on.
import pandas as pd

df = pd.read_csv("bars.csv")
df["trend"] = df["close"].rolling(21, center=True).mean()
