"""Download every Binance USDT spot pair's daily klines, delisted pairs included.

    pip install pandas numpy
    python fetch_data.py            # first run: ~30k small files, about an hour
    python fetch_data.py            # a re-run skips everything already cached

Source: Binance's public data archive (data.binance.vision), which keeps the
monthly files of pairs that have since been delisted (LUNAUSDT 2022-04 is
there). That is what makes a survivorship-free study possible.

1. List all symbols through the archive's S3 listing API (paginated with
   IsTruncated / NextMarker), keep the *USDT pairs, and drop the exclusions
   below.
2. List each kept symbol's monthly 1d files (one more S3 listing per symbol),
   so only files that exist are requested, from 2020-01 through the last
   complete month.
3. Download them with at most 4 requests at a time, retrying with backoff.
   Each file goes to a .part file and is renamed once it is complete and its
   zip opens, so an interrupted run resumes where it stopped.
4. Build ./data/panel.csv.gz (one row per pair and day) and
   ./data/universe.csv (each pair's first and last date, and whether it
   delisted), plus ./data/meta.json (download date, symbol counts).

The cache (./dl_binance) and the outputs (./data) are git-ignored.
"""

from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import io
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
CACHE = os.path.join(HERE, "dl_binance")

LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FILE_URL = "https://data.binance.vision/data/spot/monthly/klines/{sym}/{interval}/{sym}-{interval}-{month}.zip"
PREFIX = "data/spot/monthly/klines/"
FIRST_MONTH = "2020-01"
WORKERS = 4                    # at most 4 concurrent requests
REDENOMINATION = 10.0       # a price ratio across a trading halt that marks a token swap
USER_AGENT = "weir-case-study/1.0 (research; polite downloader)"

# --- The universe -------------------------------------------------------------------------------------------
# Every *USDT spot pair, except pairs whose base asset is itself a dollar or a fiat currency (their "returns"
# are FX moves or peg noise, not crypto) and Binance's leveraged tokens (*UP, *DOWN, *BULL, *BEAR), which are
# derivatives that rebalance daily.
STABLE_AND_FIAT = {
    # USD stablecoins
    "USDC", "BUSD", "TUSD", "FDUSD", "DAI", "USDP", "PAX", "USDS", "USDSB", "SUSD", "UST", "USTC", "USDD",
    "PYUSD", "USD1", "AEUR", "EURI", "XUSD", "USDE", "BFUSD", "RLUSD", "U", "VAI", "GUSD", "LUSD", "FRAX",
    # gold-backed tokens track gold, not crypto
    "PAXG", "XAUT",
    # fiat currencies
    "EUR", "GBP", "AUD", "TRY", "BRL", "RUB", "UAH", "NGN", "ZAR", "BIDR", "IDRT", "BVND", "JPY", "ARS", "PLN",
    "RON", "MXN", "COP", "CZK", "KZT",
}
LEVERAGED = re.compile(r".+(UP|DOWN|BULL|BEAR)$")
# Real coins whose names happen to end in UP/DOWN/BULL/BEAR are kept.
NOT_LEVERAGED = {"JUP", "SUP", "SYRUP", "GUP", "PUP"}


def keep(symbol: str) -> bool:
    if not symbol.endswith("USDT") or len(symbol) <= 4:
        return False
    base = symbol[:-4]
    if base in STABLE_AND_FIAT:
        return False
    if LEVERAGED.match(base) and base not in NOT_LEVERAGED:
        return False
    return True


# --- HTTP -----------------------------------------------------------------------------------------------------
def get(url: str, tries: int = 6) -> bytes:
    """GET with retries and exponential backoff (1, 2, 4, 8, 16 s plus jitter). A 404 is not retried."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404 or k == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            if k == tries - 1:
                raise
        time.sleep(2 ** k + random.random())
    raise AssertionError("unreachable")


def s3_list(prefix: str) -> tuple[list[str], list[str]]:
    """All (common prefixes, keys) under `prefix`, following IsTruncated / NextMarker."""
    ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    prefixes, keys, marker = [], [], ""
    while True:
        q = urllib.parse.urlencode({"delimiter": "/", "prefix": prefix, "marker": marker})
        root = ET.fromstring(get(f"{LIST_URL}?{q}"))
        prefixes += [p.text for p in root.findall("s:CommonPrefixes/s:Prefix", ns)]
        keys += [c.text for c in root.findall("s:Contents/s:Key", ns)]
        if root.findtext("s:IsTruncated", namespaces=ns) != "true":
            return prefixes, keys
        marker = root.findtext("s:NextMarker", namespaces=ns) or (keys or prefixes)[-1]


def last_complete_month(today: dt.date) -> str:
    first = today.replace(day=1)
    return (first - dt.timedelta(days=1)).strftime("%Y-%m")


# --- Listing and downloading ----------------------------------------------------------------------------------
def list_files(symbols: list[str], last_month: str) -> dict[str, list[str]]:
    """{symbol: [months]} of the 1d monthly files that exist in [FIRST_MONTH, last_month]. Cached in
    ./dl_binance/listing.json so a re-run makes no listing requests (delete it to refresh)."""
    path = os.path.join(CACHE, "listing.json")
    cached = json.load(open(path)) if os.path.exists(path) else {}
    if cached.get("last_month") == last_month:
        return cached["files"]
    pat = re.compile(r"-1d-(\d{4}-\d{2})\.zip$")

    def months(sym):
        _, keys = s3_list(f"{PREFIX}{sym}/1d/")
        ms = sorted({m.group(1) for k in keys if (m := pat.search(k))})
        return sym, [m for m in ms if FIRST_MONTH <= m <= last_month]

    files = {}
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        for i, (sym, ms) in enumerate(ex.map(months, symbols), 1):
            if ms:
                files[sym] = ms
            if i % 100 == 0:
                print(f"   listed {i}/{len(symbols)} symbols", flush=True)
    json.dump({"last_month": last_month, "files": files}, open(path, "w"))
    return files


def cache_path(sym: str, month: str, interval: str = "1d") -> str:
    return os.path.join(CACHE, sym, f"{sym}-{interval}-{month}.zip")


def download(sym: str, month: str, interval: str = "1d") -> str:
    """'cached', 'downloaded' or 'missing'. Writes to a .part file and renames it once the zip opens.
    `interval` is the kline interval ('1d' here; the intraday study fetches '15m' through this too)."""
    path = cache_path(sym, month, interval)
    if os.path.exists(path):
        return "cached"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        raw = get(urllib.parse.quote(FILE_URL.format(sym=sym, month=month, interval=interval), safe=":/"))  # some symbols are not ASCII
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return "missing"
        raise
    zipfile.ZipFile(io.BytesIO(raw)).testzip()     # raises on a truncated download
    with open(path + ".part", "wb") as f:
        f.write(raw)
    os.replace(path + ".part", path)
    return "downloaded"


# --- Parsing --------------------------------------------------------------------------------------------------
KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades"]


def read_month(path: str, normalize: bool = True) -> pd.DataFrame:
    """One monthly kline file. `date` is each bar's open time, normalized to midnight for daily bars;
    intraday bars pass normalize=False and keep the time."""
    with zipfile.ZipFile(path) as zf:
        raw = zf.read(zf.namelist()[0])
    df = pd.read_csv(io.BytesIO(raw), header=None, usecols=range(9), names=KLINE_COLS)
    df = df[pd.to_numeric(df["open_time"], errors="coerce").notna()]   # some files have a header row
    t = df["open_time"].astype("int64").to_numpy()
    # Binance switched kline timestamps from milliseconds to microseconds in 2025, for some files only, so the
    # unit is decided per value: a microsecond timestamp for 2017+ is > 1e15, a millisecond one is < 1e13.
    us = np.where(t > 10 ** 14, t, t * 1000)
    date = pd.to_datetime(us, unit="us", utc=True)
    out = pd.DataFrame({"date": date.normalize() if normalize else date})
    for c in ["open", "high", "low", "close", "volume", "quote_volume"]:
        out[c] = df[c].astype(float).to_numpy()
    return out


def build(files: dict[str, list[str]], last_month: str, gap_days: int) -> None:
    frames = []
    for sym in sorted(files):
        parts = [read_month(cache_path(sym, m)) for m in files[sym] if os.path.exists(cache_path(sym, m))]
        if not parts:
            continue
        df = pd.concat(parts).drop_duplicates("date").sort_values("date")
        df.insert(0, "symbol", sym)
        frames.append(df)
    panel = pd.concat(frames, ignore_index=True)
    panel = panel[panel["close"] > 0]
    panel = split_segments(panel, gap_days)
    end = pd.Period(last_month, "M").end_time.normalize().tz_localize("UTC")
    uni = universe_table(panel, last_month)
    os.makedirs(DATA, exist_ok=True)
    panel.to_csv(os.path.join(DATA, "panel.csv.gz"), index=False, float_format="%.10g")
    uni.to_csv(os.path.join(DATA, "universe.csv"), index=False)
    meta = {
        "downloaded": dt.date.today().isoformat(), "first_month": FIRST_MONTH, "last_month": last_month,
        "archive_end": str(end.date()), "symbols": int(panel["symbol"].nunique()),
        "instruments": int(uni.shape[0]), "delisted": int(uni["delisted"].sum()),
        "monthly_files": int(sum(len(v) for v in files.values())), "rows": int(len(panel)),
        "gap_days_for_new_instrument": gap_days, "redenomination_ratio": REDENOMINATION,
    }
    json.dump(meta, open(os.path.join(DATA, "meta.json"), "w"), indent=1)
    print(json.dumps(meta, indent=1))


def split_segments(panel: pd.DataFrame, gap_days: int) -> pd.DataFrame:
    """Split a symbol into separate instruments where its prices stop being one coin's:

    - **Reuse:** data stops for more than `gap_days` and then resumes. LUNAUSDT is Terra's LUNA until
      May 2022 and the relaunched LUNA 2.0 after it; joined, the jump from $0.00005 to $5 is a "return".
    - **Redenomination:** trading halts for 2+ days and the price comes back more than REDENOMINATION
      times higher or lower (a token swap: COCOS 1:1000 and DREP 1:100 up, SUN, QUICK and BNX down). The
      largest move across a halt that is not a swap is BTCST's -87%, and LUNA's -99.97% day had no halt.

    Each later segment gets a '#2', '#3' suffix. The earlier one then ends ("delists") at its last close,
    which for a swap is also what a holder kept: tokens are exchanged at the swap ratio."""
    out = []
    for sym, g in panel.groupby("symbol", sort=True):
        gap = g["date"].diff()
        jump = np.abs(np.log(g["close"] / g["close"].shift())) > np.log(REDENOMINATION)
        new = (gap > pd.Timedelta(days=gap_days)) | ((gap >= pd.Timedelta(days=2)) & jump)
        seg = new.cumsum().to_numpy()
        name = np.where(seg == 0, sym, np.char.add(f"{sym}#", (seg + 1).astype(str)))
        out.append(g.assign(instrument=name))
    return pd.concat(out, ignore_index=True)


def universe_table(panel: pd.DataFrame, last_month: str) -> pd.DataFrame:
    """Each instrument's first and last date. Delisted = its data ends before the archive's last month."""
    g = panel.groupby("instrument")
    uni = pd.DataFrame({"symbol": g["symbol"].first(), "first": g["date"].min(), "last": g["date"].max(),
                        "days": g.size()}).reset_index()
    archive_last = pd.Period(last_month, "M")
    uni["delisted"] = uni["last"].dt.tz_localize(None).dt.to_period("M") < archive_last
    uni["first"] = uni["first"].dt.date
    uni["last"] = uni["last"].dt.date
    return uni


def main() -> None:
    last_month = last_complete_month(dt.date.today())
    os.makedirs(CACHE, exist_ok=True)
    print(f"1. listing symbols (archive, through {last_month})", flush=True)
    prefixes, _ = s3_list(PREFIX)
    all_syms = sorted(p[len(PREFIX):].rstrip("/") for p in prefixes)
    usdt = [s for s in all_syms if s.endswith("USDT")]
    kept = [s for s in usdt if keep(s)]
    print(f"   {len(all_syms)} spot symbols, {len(usdt)} *USDT, {len(kept)} kept after exclusions", flush=True)
    print("2. listing each symbol's daily files", flush=True)
    files = list_files(kept, last_month)
    # the archive's last month: if it hasn't published `last_month` for anyone yet, use the latest it has
    have = max(m for ms in files.values() for m in ms)
    if have < last_month:
        print(f"   the archive has nothing for {last_month} yet; its last month is {have}")
        last_month = have
    jobs = [(s, m) for s, ms in files.items() for m in ms if m <= last_month]
    todo = [(s, m) for s, m in jobs if not os.path.exists(cache_path(s, m))]
    print(f"3. {len(jobs)} monthly files for {len(files)} symbols; {len(jobs) - len(todo)} cached, "
          f"{len(todo)} to download", flush=True)
    counts = {"cached": len(jobs) - len(todo), "downloaded": 0, "missing": 0}
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(download, s, m): (s, m) for s, m in todo}
        for i, f in enumerate(cf.as_completed(futs), 1):
            counts[f.result()] += 1
            if i % 1000 == 0:
                print(f"   {i}/{len(todo)}", flush=True)
    print(f"   {counts}", flush=True)
    print("4. building the panel", flush=True)
    build({s: [m for m in ms if m <= last_month] for s, ms in files.items()}, last_month,
          gap_days=int(os.environ.get("GAP_DAYS", 7)))


if __name__ == "__main__":
    sys.exit(main())
