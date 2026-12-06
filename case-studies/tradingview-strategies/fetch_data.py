"""Download the price data used by strategies.py into ./data (about 20 MB).

    pip install yfinance pandas exchange_calendars
    python fetch_data.py

Sources:
  - Binance public data archive (data.binance.vision): BTC/USDT 15-minute klines,
    for the study's window and for 2023-2025 (the window of design 0018's prototype)
  - Yahoo Finance via yfinance: SPY, NQ=F and TQQQ hourly, NQ=F 5-minute
Yahoo only serves ~730 days of hourly and ~60 days of 5-minute data, so a later
run covers a later window and will not reproduce results.txt exactly.
"""

import io
import os
import urllib.request
import zipfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
ZIPS = os.path.join(HERE, "dl_binance")

# The windows used for results.txt; change to refresh.
BINANCE = {"BTCUSDT_15m": pd.period_range("2024-12", "2026-10", freq="M"),
           "BTCUSDT_15m_2023_2025": pd.period_range("2023-01", "2025-12", freq="M")}
YAHOO = {"SPY_1h": ("SPY", "729d", "1h"), "NQ_5m": ("NQ=F", "59d", "5m"),
         "NQ_1h": ("NQ=F", "729d", "1h"), "TQQQ_1h": ("TQQQ", "729d", "1h")}


def binance(name, months):
    os.makedirs(ZIPS, exist_ok=True)
    paths = []
    for m in months:
        path = os.path.join(ZIPS, f"BTCUSDT-15m-{m}.zip")
        if not os.path.exists(path):
            url = f"https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/15m/BTCUSDT-15m-{m}.zip"
            urllib.request.urlretrieve(url, path)
        paths.append(path)
    frames = []
    for z in paths:
        with zipfile.ZipFile(z) as zf:
            raw = zf.read(zf.namelist()[0])
        df = pd.read_csv(io.BytesIO(raw), header=None, usecols=range(6),
                         names=["t", "open", "high", "low", "close", "volume"])
        df = df[pd.to_numeric(df["t"], errors="coerce").notna()].astype(float)
        unit = "us" if df["t"].iloc[0] > 1e14 else "ms"   # Binance moved to microseconds in 2025
        df.index = pd.to_datetime(df.pop("t").astype("int64"), unit=unit, utc=True)
        frames.append(df)
    out = pd.concat(frames).sort_index()
    out = out[~out.index.duplicated()]
    out.to_csv(os.path.join(DATA, f"{name}.csv"))
    print(f"{name}: {len(out):,} bars {out.index[0]:%Y-%m-%d} -> {out.index[-1]:%Y-%m-%d}")


def yahoo():
    import yfinance as yf
    for name, (sym, period, iv) in YAHOO.items():
        raw = yf.download(sym, period=period, interval=iv, auto_adjust=False, progress=False, prepost=False)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw.columns = [c.lower() for c in raw.columns]
        raw = raw[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])
        raw.to_csv(os.path.join(DATA, f"{name}.csv"))
        print(f"{name}: {len(raw):,} bars {raw.index[0]:%Y-%m-%d} -> {raw.index[-1]:%Y-%m-%d}")


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    for name, months in BINANCE.items():
        binance(name, months)
    yahoo()
