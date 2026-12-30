"""L0102: full-sample statistics. Read by tests/test_lint.py, never run."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
from scipy import stats
from scipy.stats import zscore
from sklearn import preprocessing
from sklearn.preprocessing import minmax_scale, scale
from weir import zscore as weir_zscore

df = pd.read_csv("bars.csv")
x = df["ret"]

# --- scaled by the whole sample
z = (x - x.mean()) / x.std()  # expect: L0102 note
z = (x - np.mean(x)) / np.std(x)  # expect: L0102 note
z = (df["ret"] - df.ret.mean()) / df["ret"].std()  # expect: L0102 note
z = (x - x.median()) / x.std()  # expect: L0102 note
z = (df - df.mean()) / df.std()  # expect: L0102 note
z = (df - df.mean(axis=0)) / df.std(axis=0)  # expect: L0102 note
z = (x.values - x.values.mean()) / (x.values.std() + 1e-9)  # expect: L0102 note
z = x.sub(x.mean()).div(x.std())  # expect: L0102 note
z = x.sub(x.mean()) / x.std()  # expect: L0102 note
z = (x - x.min()) / (x.max() - x.min())  # expect: L0102 note
z = (pl.col("ret") - pl.col("ret").mean()) / pl.col("ret").std()  # expect: L0102 note
z = (pl.col("ret") - pl.col("ret").mean().over("ticker")) / pl.col("ret").std().over("ticker")  # expect: L0102 note
z = stats.zscore(x)  # expect: L0102 note
z = zscore(x)  # expect: L0102 note
z = scale(x)  # expect: L0102 note
z = preprocessing.minmax_scale(df[["ret"]])  # expect: L0102 note
z = df.apply(minmax_scale)  # expect: L0102 note
z = df.apply(zscore)  # expect: L0102 note

# --- per instrument: still that instrument's future
z = df.groupby("ticker")["ret"].transform(lambda x: (x - x.mean()) / x.std())  # expect: L0102 note
z = df.groupby("ticker")["ret"].transform(zscore)  # expect: L0102 note
z = df.groupby(level="ticker")["ret"].transform(lambda x: x.fillna(x.mean()))  # expect: L0102 note
z = df.groupby("day_of_week")["ret"].transform(lambda x: (x - x.mean()) / x.std())  # expect: L0102 note

# --- filled with it, compared with it
df["ret"] = df["ret"].fillna(df["ret"].mean())  # expect: L0102 note
df = df.fillna(df.median())  # expect: L0102 note
df["ret"].fillna(value=df["ret"].mean(), inplace=True)  # expect: L0102 note
high = df["vol"] > df["vol"].quantile(0.9)  # expect: L0102 note
high = df["vol"] > df["vol"].mean() + 2 * df["vol"].std()  # expect: L0102 note
high = df["vol"].mean() < df["vol"]  # expect: L0102 note
high = np.abs(x - x.mean()) > 3 * x.std()  # expect: L0102 note
high = df["vol"] > np.percentile(df["vol"], 95)  # expect: L0102 note


def standardise(series):
    return (series - series.mean()) / series.std()  # expect: L0102 note


z = standardise(df["ret"])

# --- across instruments at one time
z = df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1), axis=0)  # expect: none
z = df.groupby("date")["ret"].transform(lambda x: (x - x.mean()) / x.std())  # expect: none
z = df.groupby(level="date")["ret"].transform(lambda x: (x - x.mean()) / x.std())  # expect: none
z = df.groupby(["date", "sector"])["ret"].transform(lambda x: (x - x.mean()) / x.std())  # expect: none
z = df.groupby(pd.Grouper(freq="D"))["ret"].transform(lambda x: (x - x.mean()) / x.std())  # expect: none
z = df.groupby(df["t"].dt.date)["ret"].transform(lambda x: (x - x.mean()) / x.std())  # expect: none
z = df.groupby(df.index.date)["ret"].transform(lambda x: (x - x.mean()) / x.std())  # expect: none
z = df.groupby("trade_date")["ret"].transform(zscore)  # expect: none
z = df.apply(lambda row: (row - row.mean()) / row.std(), axis=1)  # expect: none
z = stats.zscore(df, axis=1)  # expect: none
z = (pl.col("ret") - pl.col("ret").mean().over("date")) / pl.col("ret").std().over("date")  # expect: none
z = ((pl.col("ret") - pl.col("ret").mean()) / pl.col("ret").std()).over("date")  # expect: none
wide = df.set_index("date")
z = wide.groupby(wide.index)["ret"].transform(lambda x: (x - x.mean()) / x.std())  # expect: none
for date, row in df.iterrows():
    z = (row - row.mean()) / row.std()  # expect: none
for date, group in df.groupby("date"):
    z = (group["ret"] - group["ret"].mean()) / group["ret"].std()  # expect: none

# --- a window that ends at the row
z = (x - x.rolling(20).mean()) / x.rolling(20).std()  # expect: none
z = (x - x.expanding().mean()) / x.expanding().std()  # expect: none
z = (x - x.ewm(span=20).mean()) / x.ewm(span=20).std()  # expect: none
high = x > x.rolling(20).max()  # expect: none
roll = x.rolling(20)
high = x > roll.mean() + 2 * roll.std()  # expect: none
z = x.rolling(20).apply(lambda w: (w - w.mean()).iloc[-1] / w.std())  # expect: none
z = x.rolling(20).apply(lambda w: ((w - w.mean()) / w.std())[-1])  # expect: none


def last_zscore(window):
    return ((window - window.mean()) / window.std())[-1]  # expect: none


z = x.rolling(20).apply(last_zscore)
for i in range(20, len(x)):
    part = x[i - 20:i]
    z = (part - part.mean()) / part.std()  # expect: none
z = weir_zscore(x, 20)  # expect: none

# --- the training rows
X_train = df[:1000]
z = (X_train - X_train.mean()) / X_train.std()  # expect: none
X_train = X_train.fillna(X_train.mean())  # expect: none
X_test = (df[1000:] - X_train.mean()) / X_train.std()  # expect: none

# --- shown, not used
print((x - x.mean()) / x.std())  # expect: none
print(f"{(x > x.mean()).sum()} days above the mean")  # expect: none
assert ((x - x.mean()) / x.std()).abs().max() < 10  # expect: none
plt.plot((x - x.mean()) / x.std())  # expect: none
sns.histplot((x - x.mean()) / x.std())  # expect: none
((x - x.mean()) / x.std()).plot()  # expect: none

# --- not a history, or not every row
best = df[df["score"] == df["score"].max()]  # expect: none
gap = x.mean() > x.median()  # expect: none
last = x.iloc[-1] > x.mean()  # expect: none
rewards = (rewards - rewards.mean()) / rewards.std()  # expect: none
rand = (rand - rand.mean()) / rand.std()  # expect: none
z = df.groupby(["sector", "eom"]).transform(lambda x: x.fillna(x.median()))  # expect: none
minutes = (df["m"] - df["m"].min()) / 60  # expect: none
people = pd.read_csv("patients.csv")
people["age"] = people["age"].fillna(people["age"].mean())  # expect: none
z = (people["height"] - people["height"].mean()) / people["height"].std()  # expect: none
z = zscore(people["height"])  # expect: none
share = x / x.sum()  # expect: none
