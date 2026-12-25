# The next close, compared with today's open: a rule that no one could trade.
import pandas as pd

df = pd.read_csv("bars.csv")
df["momentum"] = df["close"].pct_change(5)
df["signal"] = df["close"].shift(-1) > df["open"]
