"""Intraday bars of US small caps from Yahoo Finance, for the bull-flag study.

    python fetch_data.py            # universe, 5-minute bars, then 1-minute bars of the candidate gappers
    python fetch_data.py --resume   # skip symbols already downloaded

No account or API key. Three steps, everything cached under ./data (git-ignored):

1. **Universe.** Yahoo's equity screener (query2.finance.yahoo.com/v1/finance/screener), for every
   stock listed on Nasdaq (NMS, NGM, NCM), NYSE (NYQ) or NYSE American (ASE) whose price today is
   between UNIVERSE_PRICE[0] and UNIVERSE_PRICE[1]: wider than the study's $2-$20, because a stock
   that is $1 or $40 today may have been in the range during the window. Preferred shares, units,
   warrants and rights (symbols that are not 1-5 capital letters, or 5-letter Nasdaq symbols ending
   in U, W or R) are dropped. The screener needs a "crumb", which Yahoo gives only with a cookie it
   sets at fc.yahoo.com: that is the one host besides query1/query2 this script reads.
   **The universe is today's list.** Stocks delisted since the window began are missing (see the README).
2. **5-minute bars** for every universe stock: Yahoo's chart API
   (query1.finance.yahoo.com/v8/finance/chart), range=60d, pre- and post-market included. That
   covers about the last 60 trading days.
3. **1-minute bars** for the candidates only: stocks with at least one day in the 1-minute window
   (the last 30 calendar days, which is all Yahoo serves) on which a 5-minute bar's high reached
   CANDIDATE_GAIN above the previous regular-session close, in the study's entry window (09:30 to
   15:30), while the stock traded in or near the price range. That is a superset of every stock-day the study's causal filter can pass on 1-minute
   bars (the filter needs a close at least 10% up, and a 1-minute close is never above its 5-minute
   bar's high). Yahoo serves 1-minute bars 7 days per request, so 5 requests per stock.

Outputs: data/universe.csv, data/bars_5m.pkl, data/bars_1m.pkl (long frames indexed by
(timestamp UTC, symbol): open, high, low, close, volume), data/splits.csv, data/meta.json, and
data/daily_splits.pkl (daily volumes of the stocks that split, for study.py's check that Yahoo's
intraday volumes are not split-adjusted).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
UNIVERSE_PRICE = (0.5, 50.0)   # today's price band for the screener (the study trades $2-$20)
EXCHANGES = ("NMS", "NGM", "NCM", "NYQ", "ASE")
CANDIDATE_GAIN = 0.10          # 5-minute high at least 10% over the previous close: 1-minute candidates
CANDIDATE_PRICE = (1.0, 25.0)  # ... with the bar inside this band (a superset of $2-$20)
CANDIDATE_RVOL = 4.0           # ... and regular-session volume reaching 4x the 10-session baseline by some 5-minute
RVOL_DAYS = 10                 #     bar's end, against the baseline at that bar's start (the study needs 5x)
PAUSE = 0.35                   # seconds between requests
UA = {"User-Agent": "Mozilla/5.0"}
Q1, Q2 = "https://query1.finance.yahoo.com", "https://query2.finance.yahoo.com"
TZ = "America/New_York"


def session() -> requests.Session:
    s = requests.Session()
    s.headers.update(UA)
    return s


def _get(s: requests.Session, url: str, tries: int = 6, **kw) -> requests.Response:
    """GET with backoff on 429 and network errors. A 4xx other than 429 is returned as it is."""
    for k in range(tries):
        try:
            r = s.get(url, timeout=30, **kw)
            if r.status_code != 429 and r.status_code < 500:
                return r
        except requests.RequestException:
            pass
        time.sleep(min(60, 2 * 2 ** k))
    raise RuntimeError(f"giving up on {url}")


# --- 1. Universe ------------------------------------------------------------------------------------------------
def keep_symbol(sym: str, exchange: str) -> bool:
    """Common stock symbols only: 1-5 capital letters, and no Nasdaq unit (U), warrant (W) or right (R)."""
    if not re.fullmatch(r"[A-Z]{1,5}", sym):
        return False
    return not (len(sym) == 5 and exchange in ("NMS", "NGM", "NCM") and sym[-1] in "UWR")


def universe(s: requests.Session, fields=(), price=UNIVERSE_PRICE) -> pd.DataFrame:
    """The screener's listings priced inside `price` today (`fields`: extra quote fields to keep, such as the
    day's high for shadow.py)."""
    s.get("https://fc.yahoo.com", timeout=30)               # sets the cookie the crumb needs (answers 404)
    crumb = _get(s, f"{Q2}/v1/test/getcrumb").text.strip()
    query = {"operator": "AND", "operands": [
        {"operator": "eq", "operands": ["region", "us"]},
        {"operator": "or", "operands": [{"operator": "eq", "operands": ["exchange", e]} for e in EXCHANGES]},
        {"operator": "btwn", "operands": ["intradayprice", *price]}]}
    rows, offset, total = [], 0, None
    while total is None or offset < total:
        body = {"size": 250, "offset": offset, "sortField": "ticker", "sortType": "ASC", "quoteType": "EQUITY",
                "query": query}
        r = None
        for k in range(6):
            try:
                r = s.post(f"{Q2}/v1/finance/screener", params={"crumb": crumb, "formatted": "false",
                                                                "lang": "en-US", "region": "US"}, json=body, timeout=30)
                if r.status_code == 200:
                    break
            except requests.RequestException:      # a timeout or a dropped connection: try again
                if k == 5:
                    raise
            time.sleep(2 * 2 ** k)
        r.raise_for_status()
        res = r.json()["finance"]["result"][0]
        total = res["total"]
        if not res["quotes"]:
            break
        for q in res["quotes"]:
            rows.append({k: q.get(k) for k in ("symbol", "exchange", "shortName", "regularMarketPrice", "marketCap",
                                              "sharesOutstanding", "averageDailyVolume3Month", "typeDisp",
                                              *fields)})
        offset += len(res["quotes"])
        time.sleep(PAUSE)
    u = pd.DataFrame(rows).drop_duplicates("symbol")
    print(f"screener: {len(u)} listings ({total} reported)")
    listed = len(u)
    u = u[[keep_symbol(sy, ex) for sy, ex in zip(u["symbol"], u["exchange"])]].sort_values("symbol")
    u = u.reset_index(drop=True)
    u.attrs.update(total=int(total or 0), listed=listed)     # shadow.py checks the screener wasn't cut short
    return u


# --- 2./3. Bars ---------------------------------------------------------------------------------------------------
def chart(s: requests.Session, sym: str, interval: str, **params) -> tuple[pd.DataFrame, list]:
    """One chart request: bars (UTC timestamps) and the splits Yahoo reports in that span."""
    r = _get(s, f"{Q1}/v8/finance/chart/{sym}", params={"interval": interval, "includePrePost": "true",
                                                       "events": "split", **params})
    if r.status_code != 200:
        return pd.DataFrame(), []
    res = (r.json().get("chart") or {}).get("result") or []
    if not res or "timestamp" not in res[0]:
        return pd.DataFrame(), []
    q = res[0]["indicators"]["quote"][0]
    df = pd.DataFrame({k: q.get(k) for k in ("open", "high", "low", "close", "volume")},
                      index=pd.to_datetime(res[0]["timestamp"], unit="s", utc=True)).astype(float)
    df.index.name = "timestamp"
    splits = [(sym, pd.to_datetime(v["date"], unit="s", utc=True), v.get("splitRatio"))
              for v in (res[0].get("events") or {}).get("splits", {}).values()]
    return df.dropna(subset=["open", "high", "low", "close"]), splits


def bars_5m(s, sym):
    return chart(s, sym, "5m", range="60d")


def bars_1m(s, sym, now: int):
    """The last 30 days of 1-minute bars, 7 days per request."""
    parts, splits = [], []
    start = now - 30 * 86400 + 3600                          # a margin inside Yahoo's 30-day limit
    for p1 in range(start, now, 7 * 86400):
        df, sp = chart(s, sym, "1m", period1=p1, period2=min(now, p1 + 7 * 86400))
        parts.append(df)
        splits += sp
        time.sleep(PAUSE)
    df = pd.concat(parts) if parts else pd.DataFrame()
    return (df[~df.index.duplicated()].sort_index() if len(df) else df), splits


def regular_closes(df: pd.DataFrame) -> pd.Series:
    """Each New York day's regular-session close: the close of the last bar starting before 16:00."""
    t = df.index.tz_convert(TZ)
    mod = t.hour * 60 + t.minute
    reg = df[(mod >= 570) & (mod < 960)]
    return reg["close"].groupby(t[(mod >= 570) & (mod < 960)].date).last()


def candidate_days(df5: pd.DataFrame, first_day: dt.date) -> list:
    """Days on or after first_day that can pass the study's stock filter on 1-minute bars. Both halves are
    necessary there, so each is tested here on its own, loosely:

    - price: a regular-session 5-minute bar starting from 09:30 to 15:30 (the entry window) whose high reached
      CANDIDATE_GAIN over the previous regular close, inside CANDIDATE_PRICE;
    - volume: the day's regular-session volume to some 5-minute bar's end reached CANDIDATE_RVOL times the
      previous RVOL_DAYS sessions' average to the same time (the study gives a 1-minute bar the baseline at
      the end of the 5-minute slot it ends in, and its volume so far is at most the slot's)."""
    if df5.empty:
        return []
    t = df5.index.tz_convert(TZ)
    mod = np.asarray(t.hour * 60 + t.minute)
    day = pd.Series(t.date, index=df5.index)
    closes = regular_closes(df5)
    days = sorted(set(day))
    prev = {d: closes.get(days[i - 1]) for i, d in enumerate(days) if i > 0}
    pc = day.map(prev).astype(float)
    hit = ((df5["high"] >= (1 + CANDIDATE_GAIN) * pc) & (df5["high"] >= CANDIDATE_PRICE[0])
           & (df5["low"] <= CANDIDATE_PRICE[1]) & (mod >= 570) & (mod < 930))
    price_days = {d for d in day[hit.fillna(False)] if d >= first_day}
    if not price_days:
        return []
    reg = (mod >= 570) & (mod < 960)
    rdays = sorted(set(np.asarray(t.date)[reg]))
    vol = np.zeros((len(rdays), 78))
    np.add.at(vol, (np.searchsorted(rdays, np.asarray(t.date)[reg]), (mod[reg] - 570) // 5),
              np.nan_to_num(df5["volume"].to_numpy()[reg]))
    cum = np.concatenate([np.zeros((len(rdays), 1)), np.cumsum(vol, axis=1)], axis=1)   # at each 5-minute boundary
    out = []
    for d in sorted(price_days):
        i = rdays.index(d) if d in rdays else -1
        if i < RVOL_DAYS:
            continue
        base = cum[i - RVOL_DAYS:i].mean(axis=0)
        # a 1-minute bar ending inside a slot has the slot's end baseline in the study, and no more volume
        if np.any((cum[i, 1:] >= CANDIDATE_RVOL * base[1:]) & (base[1:] > 0)):
            out.append(d)
    return out


def fetch(resume: bool) -> None:
    os.makedirs(os.path.join(DATA, "5m"), exist_ok=True)
    os.makedirs(os.path.join(DATA, "1m"), exist_ok=True)
    s = session()
    t0 = time.time()
    upath = os.path.join(DATA, "universe.csv")
    if resume and os.path.exists(upath):
        u = pd.read_csv(upath)
    else:
        u = universe(s)
        u.to_csv(upath, index=False)
    print(f"universe: {len(u)} common stocks priced ${UNIVERSE_PRICE[0]}-${UNIVERSE_PRICE[1]:.0f} today")
    now = int(time.time())
    empty5 = []
    for i, sym in enumerate(u["symbol"]):
        path = os.path.join(DATA, "5m", f"{sym}.pkl")
        if resume and os.path.exists(path):
            continue
        df, sp = bars_5m(s, sym)
        df.attrs["splits"] = sp
        df.to_pickle(path)
        if df.empty:
            empty5.append(sym)
        if i % 200 == 0:
            print(f"   5m: {i}/{len(u)} ({(time.time() - t0) / 60:.0f} min)", flush=True)
        time.sleep(PAUSE)
    # 1-minute candidates
    first_1m = (pd.Timestamp(now - 30 * 86400 + 3600, unit="s", tz="UTC").tz_convert(TZ) + pd.Timedelta(days=1)).date()
    cands = []
    for sym in u["symbol"]:
        df5 = pd.read_pickle(os.path.join(DATA, "5m", f"{sym}.pkl"))
        if candidate_days(df5, first_1m):
            cands.append(sym)
    print(f"1m candidates: {len(cands)} stocks with a day up {CANDIDATE_GAIN:.0%} since {first_1m}")
    for i, sym in enumerate(cands):
        path = os.path.join(DATA, "1m", f"{sym}.pkl")
        if resume and os.path.exists(path):
            continue
        df, sp = bars_1m(s, sym, now)
        df.attrs["splits"] = sp
        df.to_pickle(path)
        if i % 50 == 0:
            print(f"   1m: {i}/{len(cands)} ({(time.time() - t0) / 60:.0f} min)", flush=True)
    build(u, cands, t0, now)
    split_daily(s)


def _combine(folder: str, symbols, splits: list) -> pd.DataFrame:
    parts = []
    for sym in symbols:
        df = pd.read_pickle(os.path.join(DATA, folder, f"{sym}.pkl"))
        splits += df.attrs.get("splits", [])
        if len(df):
            parts.append(pd.DataFrame(df).assign(symbol=sym).set_index("symbol", append=True))
    out = pd.concat(parts).sort_index()
    out.attrs = {}
    return out


def split_daily(s: requests.Session) -> None:
    """Daily closes and volumes (3 months) of every stock with a split in the window, to data/daily_splits.pkl,
    for study.py's check that Yahoo's intraday volumes are not split-adjusted."""
    sp = pd.read_csv(os.path.join(DATA, "splits.csv"))
    out = {}
    for sym in sorted(set(sp["symbol"])):
        r = _get(s, f"{Q1}/v8/finance/chart/{sym}", params={"interval": "1d", "range": "3mo"})
        res = ((r.json().get("chart") or {}).get("result") or [None])[0] if r.status_code == 200 else None
        if res and "timestamp" in res:
            q = res["indicators"]["quote"][0]
            out[sym] = pd.DataFrame({"close": q["close"], "volume": q["volume"]}, dtype=float,
                                    index=pd.to_datetime(res["timestamp"], unit="s", utc=True))
        time.sleep(PAUSE)
    pd.to_pickle(out, os.path.join(DATA, "daily_splits.pkl"))
    print(f"daily bars for {len(out)} stocks with splits")


def build(u, cands, t0, now) -> None:
    splits = []
    b5 = _combine("5m", u["symbol"], splits)
    b1 = _combine("1m", cands, splits)
    b5.to_pickle(os.path.join(DATA, "bars_5m.pkl"))
    b1.to_pickle(os.path.join(DATA, "bars_1m.pkl"))
    sp = pd.DataFrame(splits, columns=["symbol", "date", "ratio"]).drop_duplicates()
    sp.to_csv(os.path.join(DATA, "splits.csv"), index=False)
    meta = {"fetched_utc": dt.datetime.fromtimestamp(now, dt.timezone.utc).isoformat(timespec="minutes"),
            "universe": int(len(u)), "with_5m": int(b5.index.get_level_values("symbol").nunique()),
            "candidates_1m": len(cands), "with_1m": int(b1.index.get_level_values("symbol").nunique()),
            "rows_5m": int(len(b5)), "rows_1m": int(len(b1)), "minutes": round((time.time() - t0) / 60, 1),
            "universe_price": list(UNIVERSE_PRICE), "exchanges": list(EXCHANGES)}
    with open(os.path.join(DATA, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--split-daily", action="store_true", help="only fetch the split stocks' daily bars")
    a = ap.parse_args()
    if a.split_daily:
        split_daily(session())
    else:
        fetch(a.resume)
    sys.exit(0)
