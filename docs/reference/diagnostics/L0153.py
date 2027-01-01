# The scaler has seen the test rows' highs and lows.
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv("bars.csv")
scaled = MinMaxScaler().fit_transform(df[["close", "volume"]])
train, test = scaled[:1000], scaled[1000:]
