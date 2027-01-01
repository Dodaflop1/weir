"""L0153: fitted on data that includes the test period. Read by tests/test_lint.py, never run."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler, minmax_scale

df = pd.read_csv("bars.csv")
X, y = df[["a", "b"]], df["ret"]
n = int(len(df) * 0.8)

# --- (a) the output is split later
scaled = StandardScaler().fit_transform(X)  # expect: L0153 note
X_train, X_test = scaled[:n], scaled[n:]

scaler = MinMaxScaler()
values = scaler.fit_transform(df[["close"]].values)  # expect: L0153 note
values = pd.DataFrame(values, index=df.index).astype("float32")
X_tr, X_te, y_tr, y_te = train_test_split(values, y, shuffle=False)

scaler2 = StandardScaler()
scaler2.fit(X)  # expect: L0153 note
Z = scaler2.transform(X)
train = Z[:n]

fitted = StandardScaler().fit(X)
Z = PCA(2).fit(X).transform(X)  # expect: L0153 note
test = Z[n:, :]

imputed = pd.DataFrame(SimpleImputer().fit_transform(X), index=df.index)  # expect: L0153 note
train_x, test_x = imputed.loc[:"2018"], imputed.loc["2019":]

by_year = pd.DataFrame(minmax_scale(X), index=df.index)  # expect: L0153 note
test_y = by_year["2019"]

df[["a"]] = StandardScaler().fit_transform(df[["a"]])  # expect: L0153 note
train_df = df[df["date"] < "2019"]
test_df = df[df["date"] >= "2019"]


def windows(data, length):
    out = []
    for i in range(length, len(data)):
        out.append(data[i - length:i])
    return np.array(out)


prices = pd.read_csv("prices.csv")
scaled_prices = MinMaxScaler().fit_transform(prices)  # expect: L0153 note
samples = windows(scaled_prices, 60)
train_samples = samples[:n]


def split(data):
    train = data[:n]
    test = data[n:]
    return train, test


volumes = pd.read_csv("volumes.csv")
split(MinMaxScaler().fit_transform(volumes))  # expect: L0153 note

# --- (b) fitted on every row, used on the test rows
frame = pd.read_csv("frame.csv")
frame_test = frame[n:]
model = LinearRegression()
model.fit(frame[["a"]], frame["ret"])  # expect: L0153 note
model.predict(frame_test[["a"]])

named = pd.read_csv("named.csv")
fitted_before = MinMaxScaler().fit(named)  # expect: L0153 note
named_scaled = fitted_before.transform(named)
train_named = named_scaled[:n]

# --- the training rows only
clean = pd.read_csv("clean.csv")
clean_train, clean_test = clean[:n], clean[n:]
s = StandardScaler()
a = s.fit_transform(clean_train)  # expect: none
b = s.transform(clean_test)  # expect: none
c = StandardScaler().fit_transform(clean[:n])  # expect: none
d = StandardScaler().fit_transform(clean.iloc[:n])  # expect: none
first, second, y1, y2 = train_test_split(clean, y)
s2 = StandardScaler()
s2.fit(first)  # expect: none
second_test = s2.transform(second)
m = LinearRegression()
m.fit(first, y1)  # expect: none
m.predict(second_test)
seq = windows(clean_train, 60)
m2 = LinearRegression()
m2.fit(seq, y1)  # expect: none
m2.predict(windows(clean_test, 60))
X_trainval = np.vstack([clean[:n], clean[n:n + 100]])
both = np.vstack([clean_train, clean_valid])
m3 = LinearRegression()
m3.fit(X_trainval, y1)  # expect: none
m3.predict(clean_test)
m4 = LinearRegression()
m4.fit(both, y1)  # expect: none
m4.predict(clean_test)
every = np.vstack([clean_train, clean_test])
m5 = LinearRegression()
m5.fit(every, y)  # expect: L0153 note
m5.predict(clean_test)


def scale_rows(rows):
    return StandardScaler().fit_transform(rows)  # expect: none


part = scale_rows(clean_train)

# --- no split, or nothing learned from a value
whole = pd.read_csv("whole.csv")
m6 = LinearRegression()
m6.fit(whole[["a"]], whole["ret"][train_index])  # expect: none
m6.predict(whole[["a"]][test_index])
e = StandardScaler().fit_transform(whole)  # expect: none
f = LabelEncoder().fit_transform(whole["ticker"])  # expect: none
train_f = f[:n]
g = LinearRegression()
g.fit(whole[["a"]], whole["ret"])  # expect: none
g.predict(whole[["a"]])
held_out_test = pd.read_csv("test.csv")
g.predict(held_out_test)
