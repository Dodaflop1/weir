"""L0101: negative shifts. Read by tests/test_lint.py, never run. Each marked line says what the linter must find."""
import numpy as np
import pandas as pd
import polars as pl
import scipy.ndimage as ndi
from scipy import ndimage

df = pd.read_csv("bars.csv")
h = 5

# --- lookahead
df["signal"] = df["close"].shift(-1)  # expect: L0101
df["signal"] = df["close"].shift(periods=-1)  # expect: L0101
df["signal"] = df["close"].shift(-h)  # expect: L0101
df["signal"] = df["close"].shift(-(h + 1))  # expect: L0101
df["signal"] = df["close"].shift(-1 * h)  # expect: L0101
df["signal"] = df["close"].diff(-1)  # expect: L0101
df["signal"] = df["close"].pct_change(-h)  # expect: L0101
df["signal"] = df["close"].pct_change(periods=-5)  # expect: L0101
df["exit"] = np.where(df["high"].shift(-1) <= df["high"], 1, 0)  # expect: L0101
df["signal"] = df.groupby("ticker")["close"].shift(-1)  # expect: L0101
pdf = pl.DataFrame().with_columns(pl.col("close").shift(-1).alias("signal"))  # expect: L0101
pdf = pl.DataFrame().with_columns(signal=pl.col("close").shift(n=-1))  # expect: L0101
df["leader"] = df["close"].shift(-1)  # expect: L0101
df["surprise"] = df["close"].shift(-1) / df["open"]  # expect: L0101
df["signal"] = df["close"].shift(-1, freq="D")  # expect: L0101

df["signal"] = df["close"].shift(1).shift(-3)  # expect: L0101
df["signal"] = df["close"].shift(-h).shift(1)  # expect: L0101
df["signal"] = df["close"].shift(lag).shift(-20)  # expect: L0101
df["signal"] = df["close"].shift(-20).shift(lag)  # expect: L0101
df["signal"] = df["close"].shift(lag).shift(-h)  # expect: L0101
df["signal"] = df["close"][::-1].cumsum()[::-1].shift(-1)  # expect: L0101
futures = pd.read_csv("futures.csv")
futures["signal"] = futures["close"].shift(-1) > futures["open"]  # expect: L0101
fut = pd.read_csv("nq.csv")
fut["signal"] = fut["close"].shift(-1) > fut["open"]  # expect: L0101
fut["target"] = fut["close"].shift(-1)  # expect: L0101 note
target_position = np.sign(df["close"].shift(-1) - df["open"])  # expect: L0101
df["target_weight"] = df["close"].shift(-1) > df["close"]  # expect: L0101
again = df.sort_values("date", ascending=False)
again = again.sort_values("date")
df["signal"] = again["close"].shift(-1)  # expect: L0101
again.sort_values("date", ascending=False, inplace=True)
again.sort_values("date", inplace=True)
df["signal"] = again["close"].shift(-1)  # expect: L0101
tickers_down = df.sort_values(["ticker", "date"], ascending=[False, True])
df["signal"] = tickers_down["close"].shift(-1)  # expect: L0101
df["signal"] = df["size"] * df["ret"].shift(-1)  # expect: L0101
df["pnl"] = df["signal"] * df["close"].shift(-1)  # expect: L0101
df["strategy_signal"] = 1 * df["ret"].shift(-1)  # expect: L0101
df["strategy_signal"] = df["signal"] * df["ret"].shift(-1)  # expect: L0101
df["performance_feature"] = df["ret"].shift(-1) * df["volume"]  # expect: L0101
df["performance_feature"] = df["ret"].shift(-1) * df["position"]  # expect: L0101
df["pnl"] = df["ret"].shift(-1) * df["volume"]  # expect: L0101

# --- this row's position times the next return
df["pnl"] = np.sign(df["position"]) * df["ret"].shift(-1)  # expect: L0101 note
df["pnl"] = df["signal"] * df["ret"].shift(-1)  # expect: L0101 note
df["strategy_return"] = df["ret"].shift(-1) * df["signal"]  # expect: L0101 note

# --- a forward return, by its shape
r = df["close"].shift(-5) / df["close"] - 1  # expect: L0101 note
r = (df["close"].shift(-h) - df["close"]) / df["close"]  # expect: L0101 note
r = df.close.shift(-5) / df["close"] - 1  # expect: L0101 note
r = np.log(df["close"].shift(-5) / df["close"])  # expect: L0101 note
r = df["close"].pct_change(5).shift(-5)  # expect: L0101 note
r = df["close"].diff().shift(-1)  # expect: L0101 note
r = df.groupby("ticker")["close"].shift(-5) / df["close"] - 1  # expect: L0101 note
r = pl.col("close").shift(-5).over("ticker") / pl.col("close") - 1  # expect: L0101 note
r = df["open"].shift(-6) / df["open"].shift(-1) - 1  # expect: L0101 note L0101 note

# --- a label, by its name
df["fwd_ret"] = df["ret"].shift(-1)  # expect: L0101 note
df["target"] = (df["close"].shift(-1) > df["close"]).astype(int)  # expect: L0101 note
df[f"target_{h}d"] = df["ret"].shift(-h)  # expect: L0101 note
df.loc[:, "label"] = df["ret"].shift(-1)  # expect: L0101 note
y = df["ret"].shift(-1)  # expect: L0101 note
X, y = df[["ret"]], df["ret"].shift(-1)  # expect: L0101 note
future_close = df["close"].shift(-1)  # expect: L0101 note
df = df.assign(outcome=lambda d: d["close"].shift(-1))  # expect: L0101 note
pdf = pdf.with_columns(pl.col("ret").shift(-1).alias("fwd"))  # expect: L0101 note
labels = pd.DataFrame({"next_close": df["close"].shift(-1)})  # expect: L0101 note
x, y = df["close"].shift(-1), df["ret"]  # expect: L0101

# --- nothing to say
df["lag"] = df["close"].shift(1)  # expect: none
df["lag"] = df["close"].shift(h)  # expect: none
df["lag"] = df["close"].shift(-(-1))  # expect: none
df["lag"] = df["close"].shift(-0)  # expect: none
df["next_column"] = df.shift(-1, axis=1)["close"]  # expect: none
df["next_column"] = df.shift(-1, axis="columns")["close"]  # expect: none
newest_first = df.sort_index(ascending=False)
df["lag"] = newest_first["close"].shift(-1)  # expect: none
df["lag"] = df["close"][::-1].shift(-1)  # expect: none
df["same"] = df["close"].shift(-1).shift(1)  # expect: none
df["lag"] = df["close"].shift(2).shift(-1)  # expect: none
df["same"] = df["close"].shift(-h).shift(h)  # expect: none
df["lag"] = df["close"].shift(h).shift(-1)  # expect: none
df["lag"] = df["close"].shift(-1).shift(h)  # expect: none
df["change"] = df["close"].diff(-1).shift(1)  # expect: none
down = pd.read_csv("down.csv")
down.sort_values("date", ascending=False, inplace=True)
df["lag"] = down["close"].shift(-1)  # expect: none
by_ticker = df.sort_values(["ticker", "date"], ascending=[True, False])
df["lag"] = by_ticker["close"].shift(-1)  # expect: none
image = ndi.shift(df.values, -1)  # expect: none
image = ndimage.shift(df.values, -1)  # expect: none
d = np.diff(df["close"], -1)  # expect: none
