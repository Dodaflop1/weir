"""15-minute klines for the largest Binance coins, chosen month by month.

    python ../crypto-momentum/fetch_data.py   # first: the daily panel of every USDT pair (the ranking's input)
    python fetch_data.py                      # then: membership, and the 15-minute files of every member

1. **Membership (causal).** From the momentum study's daily panel (every
   Binance USDT spot pair, delisted ones included, stablecoins, fiat, gold
   and leveraged tokens excluded), each calendar month's members are the
   TOP_N instruments with the highest quote volume summed over the
   *previous* calendar month. That month is complete before the new one
   starts, so membership is known at its first bar.
2. **Segments.** Each instrument that was ever a member gets 15-minute bars
   over its membership episodes (runs of consecutive member months), each
   with WARMUP_DAYS of warm-up before it and TAIL_MONTHS after it (exits
   always run, so a position opened late in a member month can still close).
   Episodes whose spans overlap are merged. Bars are cut to the instrument's
   own life in the daily panel, so a reused symbol (LUNA, then LUNA 2.0) or a
   token swap stays split the way the daily panel splits it.
3. **Download.** The monthly 15m files that cover those segments, through
   the momentum study's downloader (same archive, retries, .part files and
   cache: ../crypto-momentum/dl_binance, git-ignored).
4. **Build** ./data/panel_15m.pkl (one row per instrument and 15-minute bar,
   with `member` and `seg_exit` columns), ./data/membership.csv,
   ./data/coins.csv and ./data/meta.json (git-ignored).
"""

from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
INTERVAL = "15m"
TOP_N = 20              # members per month
WARMUP_DAYS = 60        # bars before each membership episode, for the indicators
TAIL_MONTHS = 1         # bars after it, so open positions can exit on their own rules
FIRST_MEMBER_MONTH = "2020-02"   # the daily panel starts in 2020-01, the first month with a full previous month


def _load(name: str, path: str):
    """Import a module by path (both case studies have a fetch_data.py)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


daily = _load("crypto_momentum_fetch_data", os.path.join(HERE, "..", "crypto-momentum", "fetch_data.py"))


# --- Membership -----------------------------------------------------------------------------------------------
def membership(panel: pd.DataFrame, top_n: int = TOP_N, first: str = FIRST_MEMBER_MONTH,
               last: str | None = None) -> pd.DataFrame:
    """(month, rank, instrument, prev_quote_volume): each month's top_n instruments by quote volume summed over
    the previous calendar month. `panel` is the daily panel with `date`, `instrument`, `quote_volume`.
    Only the previous month's rows are read, so a month's members are known when it starts."""
    month = panel["date"].dt.tz_localize(None).dt.to_period("M")
    vol = panel.groupby([month.rename("month"), panel["instrument"]])["quote_volume"].sum()
    months = pd.period_range(first, last or str(month.max()), freq="M")
    rows = []
    for m in months:
        prev = m - 1
        if prev not in vol.index.get_level_values(0):
            continue
        v = vol.xs(prev, level="month").sort_values(ascending=False, kind="stable")
        for r, (inst, q) in enumerate(v.head(top_n).items(), 1):
            rows.append({"month": str(m), "rank": r, "instrument": inst, "prev_quote_volume": float(q)})
    return pd.DataFrame(rows)


def segments(member_months: list[str], first: pd.Timestamp, last: pd.Timestamp,
             warmup_days: int = WARMUP_DAYS, tail_months: int = TAIL_MONTHS) -> list[tuple]:
    """[(start, end)) spans of bars for one instrument: each run of consecutive member months, with warm-up
    before and a tail after, merged where they overlap and cut to the instrument's life [first, last day]."""
    ms = sorted(pd.Period(m, "M") for m in member_months)
    runs, cur = [], [ms[0], ms[0]]
    for m in ms[1:]:
        if m == cur[1] + 1:
            cur[1] = m
        else:
            runs.append(cur)
            cur = [m, m]
    runs.append(cur)
    life_end = last + pd.Timedelta(days=1)
    spans = []
    for a, b in runs:
        s = max(a.start_time.tz_localize("UTC") - pd.Timedelta(days=warmup_days), first)
        e = min((b + tail_months + 1).start_time.tz_localize("UTC"), life_end)
        if spans and s <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], e))
        else:
            spans.append((s, e))
    return spans


def months_of(spans: list[tuple]) -> list[str]:
    out = set()
    for s, e in spans:
        out.update(str(p) for p in pd.period_range(s.tz_localize(None).to_period("M"),
                                                   (e - pd.Timedelta(minutes=1)).tz_localize(None).to_period("M"),
                                                   freq="M"))
    return sorted(out)


# --- The 15-minute panel ----------------------------------------------------------------------------------------
def instrument_bars(frames: list[pd.DataFrame], spans: list[tuple], member_months: set) -> pd.DataFrame:
    """One instrument's 15-minute bars inside its spans, with `member` (1.0 in a member month) and `seg_exit`
    (1.0 on the next-to-last bar of every span but the last: a market exit there fills at the span's last
    bar, so no position is carried across a gap in the data)."""
    df = pd.concat(frames).drop_duplicates("date").sort_values("date")
    df = df[df["close"] > 0]
    keep, seg_exit = np.zeros(len(df), bool), np.zeros(len(df))
    t = df["date"]
    for k, (s, e) in enumerate(spans):
        inside = ((t >= s) & (t < e)).to_numpy()
        keep |= inside
        idx = np.flatnonzero(inside)
        if k < len(spans) - 1 and len(idx) >= 2:
            seg_exit[idx[-2]] = 1.0
    df = df.assign(seg_exit=seg_exit)[keep]
    month = df["date"].dt.tz_localize(None).dt.to_period("M").astype(str)
    return df.assign(member=month.isin(member_months).astype(float).to_numpy())


def main() -> None:
    t0 = time.time()
    meta_daily = json.load(open(os.path.join(daily.DATA, "meta.json")))
    print("1. membership from the daily panel", flush=True)
    panel = pd.read_csv(os.path.join(daily.DATA, "panel.csv.gz"), parse_dates=["date"],
                        usecols=["date", "symbol", "instrument", "quote_volume"])
    panel["date"] = pd.to_datetime(panel["date"], utc=True)
    uni = pd.read_csv(os.path.join(daily.DATA, "universe.csv"), parse_dates=["first", "last"]).set_index("instrument")
    last_month = meta_daily["last_month"]
    mem = membership(panel, last=last_month)
    os.makedirs(DATA, exist_ok=True)
    mem.to_csv(os.path.join(DATA, "membership.csv"), index=False)
    by_inst = mem.groupby("instrument")["month"].apply(list)
    print(f"   {mem['month'].nunique()} months, {len(by_inst)} distinct instruments ever members", flush=True)

    plan = {}
    for inst, ms in by_inst.items():
        first = uni.loc[inst, "first"].tz_localize("UTC")
        last = uni.loc[inst, "last"].tz_localize("UTC")
        spans = segments(ms, first, last)
        plan[inst] = {"symbol": uni.loc[inst, "symbol"], "spans": spans, "months": months_of(spans),
                      "member": set(ms)}
    jobs = sorted({(p["symbol"], m) for p in plan.values() for m in p["months"]})
    todo = [j for j in jobs if not os.path.exists(daily.cache_path(*j, INTERVAL))]
    print(f"2. {len(jobs)} monthly {INTERVAL} files; {len(jobs) - len(todo)} cached, {len(todo)} to download",
          flush=True)
    t1 = time.time()
    counts = {"cached": len(jobs) - len(todo), "downloaded": 0, "missing": 0}
    with cf.ThreadPoolExecutor(daily.WORKERS) as ex:
        futs = {ex.submit(daily.download, s, m, INTERVAL): (s, m) for s, m in todo}
        for i, f in enumerate(cf.as_completed(futs), 1):
            counts[f.result()] += 1
            if i % 200 == 0:
                print(f"   {i}/{len(todo)}", flush=True)
    dl_secs = time.time() - t1
    size = sum(os.path.getsize(daily.cache_path(s, m, INTERVAL)) for s, m in jobs
               if os.path.exists(daily.cache_path(s, m, INTERVAL)))
    print(f"   {counts}; {size / 1e6:.0f} MB of zips; download {dl_secs / 60:.1f} min", flush=True)

    print("3. building the 15-minute panel", flush=True)
    frames = []
    for inst, p in sorted(plan.items()):
        parts = [daily.read_month(daily.cache_path(p["symbol"], m, INTERVAL), normalize=False)
                 for m in p["months"] if os.path.exists(daily.cache_path(p["symbol"], m, INTERVAL))]
        if not parts:
            continue
        df = instrument_bars(parts, p["spans"], p["member"])
        df.insert(1, "instrument", inst)
        frames.append(df)
    long = pd.concat(frames, ignore_index=True).set_index(["date", "instrument"]).sort_index()
    long.to_pickle(os.path.join(DATA, "panel_15m.pkl"))

    coins = pd.DataFrame([{"instrument": inst, "symbol": p["symbol"], "member_months": len(p["member"]),
                           "first_member": min(p["member"]), "last_member": max(p["member"]),
                           "segments": len(p["spans"]), "daily_first": uni.loc[inst, "first"].date(),
                           "daily_last": uni.loc[inst, "last"].date(), "delisted": bool(uni.loc[inst, "delisted"])}
                          for inst, p in sorted(plan.items())])
    coins.to_csv(os.path.join(DATA, "coins.csv"), index=False)
    meta = {"built": dt.date.today().isoformat(), "daily_panel_downloaded": meta_daily["downloaded"],
            "interval": INTERVAL, "top_n": TOP_N, "warmup_days": WARMUP_DAYS, "tail_months": TAIL_MONTHS,
            "first_member_month": FIRST_MEMBER_MONTH, "last_month": last_month,
            "member_months": int(mem["month"].nunique()), "instruments": int(len(plan)),
            "delisted": int(coins["delisted"].sum()), "files": len(jobs), "files_missing": counts["missing"],
            "zip_mb": round(size / 1e6, 1), "download_minutes": round(dl_secs / 60, 1),
            "rows": int(len(long)), "total_minutes": round((time.time() - t0) / 60, 1)}
    json.dump(meta, open(os.path.join(DATA, "meta.json"), "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    sys.exit(main())
