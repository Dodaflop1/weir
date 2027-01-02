# Every row is scaled by a mean and a deviation that include the rows after it.
import pandas as pd

df = pd.read_csv("bars.csv")
df["ret"] = df["close"].pct_change()
df["z"] = (df["ret"] - df["ret"].mean()) / df["ret"].std()
