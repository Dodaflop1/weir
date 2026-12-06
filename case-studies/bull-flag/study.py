"""Ross Cameron's bull flag on small-cap gappers: Yahoo intraday bars, 1-minute and 5-minute.

    python fetch_data.py   # universe, 5-minute and 1-minute bars (git-ignored, about 75 minutes)
    python study.py        # prints the report and writes results.txt

The pattern is in pattern.py, rule by rule as the video states it. This file:

- **Stock-days.** A stock-day (one stock, one New York day, 04:00 to 16:00) is eligible when the
  stock filter passes on at least one bar of the entry window. The filter is causal at each bar:
  price $2-$20, at least 10% above the previous regular-session close, and relative volume at
  least 5x (today's regular-session volume so far over the average of the previous 10 sessions'
  volume to the same time of day, at 5-minute steps). Yahoo reports no pre-market volume for these stocks, so the
  entry window starts at 09:30.
- **One sleeve per stock-day.** Every eligible stock-day is an instrument of one Weir panel
  strategy, `@strategy(sleeves=n)` with $10,000 per sleeve. Each stock-day trades on its own
  bars, entries need the pattern and the filter at the breakout candle's close, and anything open
  is closed at the stock-day's last bar before 16:00 (Weir's delisting close, `_delist`). The
  stock-days are stacked on one shared intraday clock (each keeps its own wall-clock times; the
  date is dropped), so the whole study is one backtest. Sleeves never interact, so this is the
  same as running each day separately, and a test checks that.
- **The account** adds each stock-day's P&L to its real date: equity = K + cumulative P&L, with
  K = $10,000 x the most eligible stock-days on any one day, so every stock-day could be funded.
- **Entry.** The video's entry is a buy-stop at the previous candle's high. Weir has market and
  resting limit entries, not stop entries, so a setup at a candle's close enters at the next
  candle's open (later and usually higher). Stop: the flag's low. Target: the high of the day
  before the breakout candle. Both are fixed at the setup (`frozen`). The setup is skipped when
  the breakout candle closed at or above the target or at or below the stop (no room).
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "..", "python")):
    if p not in sys.path:
        sys.path.insert(0, p)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import pattern as P  # noqa: E402
from weir import (Bool, Costs, Orders, Price, Ratio, Time, Volume, cumsum, fillna, minute_of_day,  # noqa: E402
                  percent_of_equity, signal, strategy, where)
from weir.research import stats  # noqa: E402

DATA = os.path.join(HERE, "data")
TZ = "America/New_York"

# --- The stocks (Ross Cameron's published criteria; float and news are not available) ---------------------
PRICE_MIN, PRICE_MAX = 2.0, 20.0
GAIN_MIN = 0.10          # at least 10% above the previous regular-session close
RVOL_MIN = 5.0           # relative volume at least 5x
RVOL_DAYS = 10           # ... against the average of the previous 10 sessions, to the same time of day
OPEN, CLOSE = 570, 960   # 09:30 and 16:00, minutes after midnight New York time
DAY_START = 240          # 04:00: pre-market bars feed the pattern and the high of day
ENTRY_FROM, ENTRY_UNTIL = OPEN, 930   # entries from 09:30 until 15:30; positions close at the last bar before 16:00

# --- The account ---------------------------------------------------------------------------------------------
SLEEVE = 10_000.0
COSTS = {"none": Costs(), "1c/share": Costs(commission_per_unit=0.01), "0.2%": Costs(commission_pct=0.2)}
VARIANTS = {"pattern": (False, False), "+9 EMA": (True, False), "+no doji": (False, True),
            "+9 EMA +no doji": (True, True)}
TIMEFRAMES = {"1m": 1, "5m": 5}
RUNS = 300               # random-entry control runs per (timeframe, variant)
SEED = 67
WORKERS = 4
PERIODS = 252            # trading days a year
STACK_DATE = "2026-01-05"   # the shared clock's date (a date without a DST change)


# =============================================================================
# The stock filter and the strategy
# =============================================================================
def stock_filter(t, close, volume, prev_close, base_vol) -> dict:
    """Causal at each bar: price, gain from the previous close, and relative volume so far today."""
    mod = minute_of_day(t, TZ)
    regular = (mod >= float(OPEN)) & (mod < float(CLOSE))
    rvol = cumsum(where(regular, volume, 0.0)) / base_vol
    window = (mod >= float(ENTRY_FROM)) & (mod < float(ENTRY_UNTIL))
    ok = (window & (close >= PRICE_MIN) & (close <= PRICE_MAX) & (close / prev_close - 1.0 >= GAIN_MIN)
          & (rvol >= RVOL_MIN))
    return {"ok": fillna(ok, False), "rvol": rvol, "window": window}


def _orders(t, open, high, low, close, volume, prev_close, base_vol, need_ema, no_doji):
    b = P.bull_flag(open, high, low, close, volume, need_ema=need_ema, no_doji=no_doji)
    f = stock_filter(t, close, volume, prev_close, base_vol)
    target = P.high_of_day_before(high)
    room = fillna((close < target) & (close > b["stop"]), False)
    setup = fillna(b["setup"], False)
    return b, f, target, room, setup


def make_strategy(n: int, variant: str = "pattern", costs: str = "none"):
    need_ema, no_doji = VARIANTS[variant]

    @strategy(size=percent_of_equity(100), costs=COSTS[costs], capital=SLEEVE * n, sleeves=n)
    def bull_flag(t: Time, open: Price, high: Price, low: Price, close: Price, volume: Volume, prev_close: Price,
                  base_vol: Volume) -> Orders:
        b, f, target, room, setup = _orders(t, open, high, low, close, volume, prev_close, base_vol,
                                            need_ema, no_doji)
        return Orders(entry=where(setup & f["ok"] & room, 1.0, 0.0), stop=b["stop"], target=target, frozen=True)

    return bull_flag


def make_funnel():
    """The pattern's rules one after another (pattern.FUNNEL), and the stock filter, per bar."""
    outs = {f"r{i}": Bool for i in range(len(P.FUNNEL))}
    outs["ok"] = Bool

    @signal
    def bull_flag_funnel(t: Time, open: Price, high: Price, low: Price, close: Price, volume: Volume,
                         prev_close: Price, base_vol: Volume) -> outs:
        f = P.funnel(open, high, low, close, volume)
        o = {f"r{i}": f[name] for i, name in enumerate(P.FUNNEL)}
        o["ok"] = stock_filter(t, close, volume, prev_close, base_vol)["ok"]
        return o

    return bull_flag_funnel


def funnel_counts(long: pd.DataFrame) -> list:
    """(rule, bars passing it and every rule before it, of those with the stock filter passing too)."""
    f = make_funnel().backtest(long[INPUTS]).fillna(0).astype(bool)
    out = [(name, int(f[f"r{i}"].sum()), int((f[f"r{i}"] & f["ok"]).sum())) for i, name in enumerate(P.FUNNEL)]
    setup = make_scanner().backtest(long[INPUTS])["setup"].fillna(0).astype(bool)
    return out + [("room for the stop and target", int(setup.sum()), int(setup.sum()))]


def make_scanner(variant: str = "pattern"):
    """The same rules as a signal: where the filter passes, where a setup is, and where a random entry may go."""
    need_ema, no_doji = VARIANTS[variant]

    @signal
    def bull_flag_scan(t: Time, open: Price, high: Price, low: Price, close: Price, volume: Volume,
                       prev_close: Price, base_vol: Volume) -> {"ok": Bool, "setup": Bool, "eligible": Bool,
                                                                 "rvol": Ratio, "stop": Price, "target": Price,
                                                                 "k": Ratio}:
        b, f, target, room, setup = _orders(t, open, high, low, close, volume, prev_close, base_vol,
                                            need_ema, no_doji)
        return {"ok": f["ok"], "setup": setup & f["ok"] & room, "eligible": f["ok"] & room, "rvol": f["rvol"],
                "stop": b["stop"], "target": target, "k": b["k"]}

    return bull_flag_scan


# =============================================================================
# Data
# =============================================================================
def ny(index_utc) -> tuple:
    t = index_utc.tz_convert(TZ)
    return t, np.asarray(t.hour * 60 + t.minute), np.asarray(t.date)


class Sessions:
    """Per stock, from its 5-minute bars: each New York session's regular close and its cumulative
    regular-session volume at every 5-minute boundary from 09:30 to 16:00 (79 points)."""

    SLOTS = (CLOSE - OPEN) // 5

    def __init__(self, b5: pd.DataFrame):
        self.days, self.close, self.cum = {}, {}, {}
        for sym, df in b5.groupby(level="symbol", sort=False):
            df = df.droplevel("symbol")
            _, mod, day = ny(df.index)
            reg = (mod >= OPEN) & (mod < CLOSE)
            if not reg.any():
                continue
            r = df[reg]
            rday, slot = day[reg], (mod[reg] - OPEN) // 5
            days = np.array(sorted(set(rday)))
            row = np.searchsorted(days, rday)
            vol = np.zeros((len(days), self.SLOTS))
            np.add.at(vol, (row, slot), np.nan_to_num(r["volume"].to_numpy()))
            self.days[sym] = days
            self.cum[sym] = np.concatenate([np.zeros((len(days), 1)), np.cumsum(vol, axis=1)], axis=1)
            self.close[sym] = pd.Series(r["close"].to_numpy(), index=rday).groupby(level=0).last().reindex(days).to_numpy()

    def prev_close(self, sym, day) -> float:
        days = self.days.get(sym)
        if days is None:
            return math.nan
        i = np.searchsorted(days, day)
        return float(self.close[sym][i - 1]) if i > 0 else math.nan

    def baseline(self, sym, day):
        """The average cumulative volume curve of the RVOL_DAYS sessions before `day` (None without enough)."""
        days = self.days.get(sym)
        if days is None:
            return None
        i = np.searchsorted(days, day)
        if i < RVOL_DAYS:
            return None
        return self.cum[sym][i - RVOL_DAYS:i].mean(axis=0)

    @staticmethod
    def at(curve, end_minute):
        """The baseline for each bar: at the end of the 5-minute slot the bar ends in, so a 1-minute bar is never
        measured against less volume than the baseline had by its end (the opening minutes would otherwise look
        busy on any day); NaN outside the regular session."""
        x = np.ceil((np.asarray(end_minute, dtype=float) - OPEN) / 5.0)
        ok = (x > 0) & (x <= len(curve) - 1)
        return np.where(ok, curve[np.clip(x, 0, len(curve) - 1).astype(int)], np.nan)


def stock_days(bars: pd.DataFrame, minutes: int, ses: Sessions, first_day=None) -> pd.DataFrame:
    """Every candidate stock-day of a timeframe, stacked on the shared clock: a long frame indexed by
    (timestamp, instrument), instrument = "SYMBOL YYYY-MM-DD". A candidate has a regular-session bar in the
    entry window at $2-$20 and 10% up (the price half of the filter; relative volume is left to Weir), the
    previous close, and RVOL_DAYS earlier sessions for the volume baseline."""
    frames = []
    base_t = pd.Timestamp(STACK_DATE)
    for sym, df in bars.groupby(level="symbol", sort=True):
        df = df.droplevel("symbol")
        _, mod, day = ny(df.index)
        keep = (mod >= DAY_START) & (mod < CLOSE)
        if first_day is not None:
            keep &= day >= first_day
        df, mod, day = df[keep], mod[keep], day[keep]
        for d in sorted(set(day)):
            m = day == d
            pc = ses.prev_close(sym, d)
            if not np.isfinite(pc):
                continue
            c = df["close"].to_numpy()[m]
            w = (mod[m] >= ENTRY_FROM) & (mod[m] < ENTRY_UNTIL)
            if not np.any(w & (c >= PRICE_MIN) & (c <= PRICE_MAX) & (c / pc - 1 >= GAIN_MIN)):
                continue
            curve = ses.baseline(sym, d)
            if curve is None:
                continue
            sub = df[m]
            ts = (base_t + pd.to_timedelta(mod[m], unit="min")).tz_localize(TZ).tz_convert("UTC")
            frames.append(pd.DataFrame({
                "open": sub["open"].to_numpy(), "high": sub["high"].to_numpy(), "low": sub["low"].to_numpy(),
                "close": c, "volume": np.nan_to_num(sub["volume"].to_numpy()), "prev_close": pc,
                "base_vol": Sessions.at(curve, mod[m] + minutes), "real_time": sub.index,
                "instrument": f"{sym} {d}"}, index=pd.DatetimeIndex(ts, name="timestamp")))
    long = pd.concat(frames).set_index("instrument", append=True).sort_index()
    return long


def delist_flags(long: pd.DataFrame) -> np.ndarray:
    """1.0 on each stock-day's last row: Weir closes the position there at the close."""
    inst = long.index.get_level_values("instrument")
    pos = np.arange(len(long))
    last = pd.Series(pos, index=inst).groupby(level=0).max().to_numpy()
    out = np.zeros(len(long))
    out[last] = 1.0
    return out


INPUTS = ["open", "high", "low", "close", "volume", "prev_close", "base_vol"]


def eligible_panel(cands: pd.DataFrame, engine="auto") -> tuple[pd.DataFrame, pd.DataFrame]:
    """The candidates whose stock filter (with relative volume) passes on at least one bar: Weir decides."""
    scan = make_scanner().backtest(cands[INPUTS], engine=engine)
    ok = scan["ok"].fillna(0).astype(bool).groupby(level="instrument").any()
    keep = ok.index[ok]
    long = cands[cands.index.get_level_values("instrument").isin(keep)]
    return long, scan


# =============================================================================
# Running and measuring
# =============================================================================
def backtest(long: pd.DataFrame, variant: str, costs: str, engine: str = "auto", entries=None):
    n = long.index.get_level_values("instrument").nunique()
    strat = make_strategy(n, variant, costs)
    cols = {strat.DELIST_INPUT: delist_flags(long)}
    if entries is not None:
        strat = strat.with_entries()
        cols[strat.ENTRY_INPUT] = entries
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = strat.backtest(long[INPUTS], engine=engine, **cols)
    backtest.warnings.update(str(w.message)[:200] for w in caught if str(w.message)[:1] == "W")
    return res


backtest.warnings = set()


def day_of(instruments) -> pd.Series:
    return pd.Series([pd.Timestamp(i.split(" ")[1]) for i in instruments], index=list(instruments))


def account(res, long: pd.DataFrame, all_days) -> dict:
    """Each stock-day's P&L (its sleeve's last equity less $10,000), added to its real date."""
    eq = res.bars["equity"]
    last = eq.groupby(level="instrument").last() - SLEEVE
    per_day = last.groupby(day_of(last.index)).sum().reindex(all_days, fill_value=0.0)
    n_day = day_of(last.index).value_counts()
    K = SLEEVE * int(n_day.max())
    equity = K + per_day.cumsum()
    return {"equity": equity, "K": K, "pnl": float(last.sum()), "per_day": per_day, "per_stock_day": last}


def trade_table(res, long: pd.DataFrame) -> pd.DataFrame:
    """Trades with their stop at entry, R multiple (net P&L over the money at risk) and the entry fill's
    distance from the buy-stop the video uses (the previous candle's high, at the signal candle)."""
    t = res.trades.copy()
    if not len(t):
        return t
    bars = res.bars
    key = pd.MultiIndex.from_arrays([t["entry_time"], t["instrument"]])
    t["stop"] = bars["stop"].reindex(key).to_numpy()
    risk = (t["entry_price"] - t["stop"]) * t["qty"].abs()
    t["R"] = np.where(risk > 0, t["pnl"] / risk, np.nan)
    t["R_gross"] = np.where(risk > 0, (t["exit_price"] - t["entry_price"]) * t["qty"].abs() / risk, np.nan)
    return t


def summarize(res, long, all_days, setups: int) -> dict:
    acct = account(res, long, all_days)
    tr = trade_table(res, long)
    s = stats(acct["equity"], tr["pnl"].to_numpy() if len(tr) else [], acct["K"], periods=PERIODS, freq=None)
    years = len(all_days) / PERIODS
    s.update(K=acct["K"], pnl=acct["pnl"], setups=setups, trades=len(tr),
             avg_R=float(np.nanmean(tr["R"])) if len(tr) else math.nan,
             med_R=float(np.nanmedian(tr["R"])) if len(tr) else math.nan,
             avg_R_gross=float(np.nanmean(tr["R_gross"])) if len(tr) else math.nan,
             no_risk=int(tr["R"].isna().sum()) if len(tr) else 0,
             win=float((tr["pnl"] > 0).mean() * 100) if len(tr) else math.nan,
             reasons=tr["reason"].value_counts().to_dict() if len(tr) else {},
             cagr=float(((1 + acct["pnl"] / acct["K"]) ** (1 / years) - 1) * 100) if years > 0 else math.nan,
             stock_days_traded=int(tr["instrument"].nunique()) if len(tr) else 0,
             pnl_ex_best=float(acct["pnl"] - tr["pnl"].max()) if len(tr) else 0.0,
             risk_pct=float(np.nanmedian((tr["entry_price"] - tr["stop"]) / tr["entry_price"] * 100)) if len(tr)
             else math.nan)
    return {"stats": s, "trades": tr, "account": acct}


# --- the random-entry control ------------------------------------------------------------------------------
_CTL: dict = {}


def control_plan(res, eligible: np.ndarray) -> list:
    """Per stock-day with entries: (rows where a random entry may go: the filter passes and there is room for
    the stop and target, never the last row; how many entries it really had)."""
    filled = res.bars["entry_price"].notna().to_numpy()
    plan = []
    for _, rows in res.bars.groupby(level="instrument", sort=False).indices.items():
        k = int(filled[rows].sum())
        if k:
            room = rows[:-1][eligible[rows[:-1]]]
            plan.append((room, min(k, len(room))))
    return plan


def _control_run(k: int) -> tuple:
    c = _CTL
    rng = np.random.default_rng([*c["seed"], k])
    entry = np.zeros(len(c["long"]))
    for room, m in c["plan"]:
        entry[rng.choice(room, size=m, replace=False)] = 1.0
    r = backtest(c["long"], c["variant"], c["costs"], entries=entry)
    acct = account(r, c["long"], c["days"])
    s = stats(acct["equity"], [], acct["K"], periods=PERIODS, freq=None)
    tr = trade_table(r, c["long"])
    return s["sharpe"], float(np.nanmean(tr["R"])) if len(tr) else math.nan, float(acct["pnl"])


def random_entry_control(res, long, days, eligible, variant, costs, own: dict, runs=RUNS, workers=WORKERS):
    assert res.bars.index.equals(long.index)   # the eligible flags are in the long frame's row order
    plan = control_plan(res, eligible)
    _CTL.update(long=long, days=days, plan=plan, variant=variant, costs=costs, seed=[SEED, len(long), list(VARIANTS).index(variant)])
    if workers > 1 and "fork" in mp.get_all_start_methods():
        with mp.get_context("fork").Pool(workers) as pool:
            out = np.array(pool.map(_control_run, range(runs), chunksize=4))
    else:
        out = np.array([_control_run(k) for k in range(runs)])
    _CTL.clear()
    sh, rr = out[:, 0], out[:, 1]
    ok = sh[~np.isnan(sh)]
    okr = rr[~np.isnan(rr)]
    return {"runs": runs, "entries": int(sum(m for _, m in plan)),
            "sharpe_median": float(np.median(ok)), "sharpe_p5": float(np.percentile(ok, 5)),
            "sharpe_p95": float(np.percentile(ok, 95)), "beats_sharpe": float((ok < own["sharpe"]).mean() * 100),
            "R_median": float(np.median(okr)), "R_p5": float(np.percentile(okr, 5)),
            "R_p95": float(np.percentile(okr, 95)), "beats_R": float((okr < own["avg_R"]).mean() * 100)}


def same_bits(a, b) -> bool:
    return (list(a.bars.columns) == list(b.bars.columns)
            and all(np.array_equal(a.bars[c].to_numpy(dtype=float).view(np.int64),
                                   b.bars[c].to_numpy(dtype=float).view(np.int64)) for c in a.bars.columns))


def buy_stop_gap(tr: pd.DataFrame, long: pd.DataFrame) -> dict:
    """How much the missing buy-stop costs: the fill at the next open against the video's buy-stop at the
    previous candle's high (filled at the breakout candle's open if it opened above), in R of the trade."""
    if not len(tr):
        return {}
    g = long.groupby(level="instrument", sort=False)
    sig_open, prev_high = g["open"].shift(1), g["high"].shift(2)   # at each row: the candle before, and the one before that
    key = pd.MultiIndex.from_arrays([tr["entry_time"], tr["instrument"]])
    ideal = np.maximum(sig_open.reindex(key).to_numpy(), prev_high.reindex(key).to_numpy())
    risk = tr["entry_price"].to_numpy() - tr["stop"].to_numpy()
    d = (tr["entry_price"].to_numpy() - ideal) / np.where(risk > 0, risk, np.nan)
    return {"median_R": float(np.nanmedian(d)), "mean_R": float(np.nanmean(d)),
            "pct_price": float(np.nanmedian((tr["entry_price"].to_numpy() / ideal - 1) * 100))}


# =============================================================================
# Report
# =============================================================================
def fmt(s: dict) -> str:
    return (f"Sharpe {s['sharpe']:+.2f} (95% CI {s['sharpe_lo']:+.2f} to {s['sharpe_hi']:+.2f}) | P&L "
            f"${s['pnl']:+,.0f} on K=${s['K']:,.0f} ({s['return_pct']:+.1f}%) | max DD {s['max_drawdown_pct']:.1f}% | "
            f"without the best trade ${s['pnl_ex_best']:+,.0f} | trades {s['trades']:,} | win {s['win']:.0f}% | "
            f"median stop distance {s['risk_pct']:.1f}% of price | avg R {s['avg_R']:+.2f} (median {s['med_R']:+.2f}, "
            f"before costs {s['avg_R_gross']:+.2f})")


def listings(b5: pd.DataFrame) -> dict:
    """Stocks whose first 5-minute bar comes after the window's first week: listed during the window. With a
    roughly steady count of listed stocks, about as many were delisted, and those are missing here."""
    first = b5.index.get_level_values(0).to_series().groupby(b5.index.get_level_values("symbol")).min()
    start = b5.index.get_level_values(0).min()
    new = first[first > start + pd.Timedelta(days=7)]
    return {"stocks": int(len(first)), "new": int(len(new)), "start": start, "names": sorted(new.index)}


def load(tf: str):
    b = pd.read_pickle(os.path.join(DATA, f"bars_{tf}.pkl"))
    return b


def main() -> None:
    import io

    class Tee(io.TextIOBase):
        def __init__(self, stream):
            self.stream, self.buf = stream, io.StringIO()

        def write(self, s):
            self.stream.write(s)
            self.buf.write(s)
            return len(s)

    tee = Tee(sys.stdout)
    say = lambda s="": print(s, file=tee, flush=True)  # noqa: E731
    t0 = time.time()
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    b5 = load("5m")
    ses = Sessions(b5)
    say("ROSS CAMERON'S BULL FLAG ON SMALL-CAP GAPPERS (Yahoo Finance intraday bars)")
    say(f"   data fetched {meta['fetched_utc']} UTC: universe {meta['universe']:,} stocks (Yahoo screener, Nasdaq/NYSE/"
        f"NYSE American, ${meta['universe_price'][0]}-${meta['universe_price'][1]:.0f} today); 5-minute bars for "
        f"{meta['with_5m']:,}, 1-minute bars for {meta['with_1m']:,} candidates")
    say(f"   stock filter at each bar: ${PRICE_MIN:.0f}-${PRICE_MAX:.0f}, >= {GAIN_MIN:.0%} over the previous close, "
        f"relative volume >= {RVOL_MIN:.0f}x (vs the previous {RVOL_DAYS} sessions to the same time); entries "
        f"{ENTRY_FROM // 60:02d}:{ENTRY_FROM % 60:02d}-{ENTRY_UNTIL // 60:02d}:{ENTRY_UNTIL % 60:02d} New York, flat "
        f"at the last bar before 16:00; ${SLEEVE:,.0f} per stock-day, 100% of the sleeve per trade")
    li = listings(b5)
    say(f"   survivorship: {li['new']} of {li['stocks']:,} stocks with 5-minute bars began trading after "
        f"{li['start'] + pd.Timedelta(days=7):%Y-%m-%d} (listed during the window); about as many were probably "
        f"delisted in it, and those are missing (today's universe)")
    out = {"listings": li}
    first_1m = None
    for tf, minutes in TIMEFRAMES.items():
        bars = b5 if tf == "5m" else load("1m")
        if tf == "1m":
            # the first 1-minute day can be cut short by Yahoo's 30-day limit
            _, _, d = ny(bars.index.get_level_values(0))
            first_1m = sorted(set(d))[1]
        cands = stock_days(bars, minutes, ses, first_day=first_1m if tf == "1m" else None)
        long, _ = eligible_panel(cands)
        inst = long.index.get_level_values("instrument")
        days_tf = sorted({pd.Timestamp(x) for x in ny(bars.index.get_level_values(0))[2]})
        if tf == "1m":
            days_tf = [d for d in days_tf if d.date() >= first_1m]
        else:   # days with RVOL_DAYS earlier sessions in the data
            days_tf = days_tf[RVOL_DAYS:]
        all_days = pd.DatetimeIndex(days_tf)
        sd = day_of(inst.unique())
        say(f"\n=== {tf} bars: {all_days[0]:%Y-%m-%d} to {all_days[-1]:%Y-%m-%d}, {len(all_days)} trading days ===")
        say(f"   candidate stock-days (price and gain pass on some bar): {cands.index.get_level_values('instrument').nunique():,}; "
            f"eligible (relative volume too): {len(sd):,} stock-days of {sd.index.str.split(' ').str[0].nunique():,} "
            f"stocks; per day median {sd.value_counts().median():.0f}, most {sd.value_counts().max()}; "
            f"{len(long):,} bars")
        fun = funnel_counts(long)
        say("   the video's rules one after another (any flag length; bars of the eligible stock-days / and with "
            "the stock filter passing at that bar):")
        say("      " + " -> ".join(f"{name} {a:,}/{b:,}" for name, a, b in fun))
        out[tf] = {"funnel": fun, "days": all_days, "stock_days": len(sd), "stocks": int(sd.index.str.split(" ").str[0].nunique()),
                   "rows": len(long)}
        for variant in VARIANTS:
            scan = make_scanner(variant).backtest(long[INPUTS])
            setups = int(scan["setup"].fillna(0).sum())
            eligible = scan["eligible"].fillna(0).to_numpy().astype(bool)
            out[tf][variant] = {}
            for c in COSTS:
                t1 = time.time()
                res = backtest(long, variant, c)
                s = summarize(res, long, all_days, setups)
                out[tf][variant][c] = s["stats"]
                say(f"   {variant:<16} costs {c:<9} setups {setups:,}: {fmt(s['stats'])}  [{time.time() - t1:.0f} s]")
                if c == "none":
                    gap = buy_stop_gap(s["trades"], long)
                    out[tf][variant]["gap"] = gap
                    if gap:
                        say(f"      entry at the next open vs the video's buy-stop: median {gap['median_R']:+.2f} R "
                            f"(mean {gap['mean_R']:+.2f} R), median {gap['pct_price']:+.2f}% of price; exits: "
                            f"{s['stats']['reasons']}")
                    t1 = time.time()
                    ctl = random_entry_control(res, long, all_days, eligible, variant, c, s["stats"])
                    out[tf][variant]["control"] = ctl
                    say(f"      random-entry control ({ctl['runs']} runs, {ctl['entries']:,} entries each at random "
                        f"eligible bars of the same stock-days): Sharpe median {ctl['sharpe_median']:+.2f} (middle 90% "
                        f"{ctl['sharpe_p5']:+.2f} to {ctl['sharpe_p95']:+.2f}), beaten by {ctl['beats_sharpe']:.0f}%; "
                        f"avg R median {ctl['R_median']:+.2f} ({ctl['R_p5']:+.2f} to {ctl['R_p95']:+.2f}), beaten by "
                        f"{ctl['beats_R']:.0f}%  [{(time.time() - t1) / 60:.1f} min]")
                    if variant == "pattern":
                        t1 = time.time()
                        py = backtest(long, variant, c, engine="python")
                        same = same_bits(py, res)
                        out[tf]["python_rust"] = same
                        say(f"      engine=\"python\" == Rust on every broker and account column of all {len(long):,} "
                            f"rows, bit for bit: {same}  [python {time.time() - t1:.0f} s]")
                        out[tf]["trades"] = s["trades"]
                        out[tf]["per_day"] = s["account"]["per_day"]
    w = sorted(backtest.warnings)
    say("\nWeir runtime warnings: " + ("; ".join(w) if w else "none"))
    say("\nHEADLINE (no costs / 1c per share / 0.2% per side)")
    say(f"   {'timeframe':<10}{'variant':<17}{'setups':>7}{'trades':>8}{'win':>6}{'avg R':>7}   "
        f"{'Sharpe, no costs (95% CI)':<28}{'1c/sh':>7}{'0.2%':>7}{'beats random':>14}")
    for tf in TIMEFRAMES:
        for v in VARIANTS:
            s0, s1, s2 = (out[tf][v][c] for c in COSTS)
            say(f"   {tf:<10}{v:<17}{s0['setups']:>7,}{s0['trades']:>8,}{s0['win']:>5.0f}%{s0['avg_R']:>+7.2f}   "
                f"{s0['sharpe']:+.2f} ({s0['sharpe_lo']:+.2f} to {s0['sharpe_hi']:+.2f}){'':<6}{s1['sharpe']:>+7.2f}"
                f"{s2['sharpe']:>+7.2f}{out[tf][v]['control']['beats_sharpe']:>13.0f}%")
    say(f"\n(total run time {(time.time() - t0) / 60:.0f} min)")
    with open(os.path.join(HERE, "results.txt"), "w", encoding="utf-8") as f:
        f.write(tee.buf.getvalue())
    pd.to_pickle(out, os.path.join(DATA, "results.pkl"))


if __name__ == "__main__":
    main()
