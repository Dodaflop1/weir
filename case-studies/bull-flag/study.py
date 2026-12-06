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
- **Prices that traded.** Yahoo's intraday prices are adjusted for later splits and its volumes are not, so
  each stock-day's prices are multiplied back by its splits and the volume baseline is put in that day's
  shares (`Splits`); otherwise a $0.10 stock that later reverse-split 1-for-60 would pass the $2-$20 filter.
- **One sleeve per stock-day.** Every eligible stock-day is an instrument of one Weir panel
  strategy, `@strategy(sleeves=n)` with $10,000 per sleeve. Each stock-day trades on its own
  bars, entries need the pattern and the filter at the breakout candle's close, and anything open
  is closed at the stock-day's last bar before 16:00 (Weir's delisting close, `_delist`). The
  stock-days are stacked on one shared intraday clock (each keeps its own wall-clock times; the
  date is dropped), so the whole study is one backtest. Sleeves never interact, so this is the
  same as running each day separately, and a test checks that.
- **The account** adds each stock-day's P&L to its real date: equity = K + cumulative P&L, starting at K
  the day before the first trading day, with K = $10,000 x the most eligible stock-days on any one day, so
  every stock-day could be funded. The Sharpe gets Lo's interval and a bootstrap over days.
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
# (9 EMA filter, no-doji filter, high of day from regular hours only)
VARIANTS = {"pattern": (False, False, False), "+9 EMA": (True, False, False), "+no doji": (False, True, False),
            "+9 EMA +no doji": (True, True, False), "regular-hours target": (False, False, True)}
TIMEFRAMES = {"1m": 1, "5m": 5}
RUNS = 300               # random-entry control runs per (timeframe, variant)
SEED = 67
WORKERS = 4
PERIODS = 252            # trading days a year
BOOT = 10_000            # bootstrap draws over days, for a second Sharpe interval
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
    return {"ok": fillna(ok, False), "rvol": rvol, "window": window, "regular": regular}


def _orders(t, open, high, low, close, volume, prev_close, base_vol, ctl_stop, variant):
    """The pattern, the filter, the target, the stop, and `room`: the signal candle closed under the target and
    above the stop. The stop is the flag's low on a setup; elsewhere (random entries of the control) it is
    `ctl_stop` below the close, a distance drawn from the real trades."""
    need_ema, no_doji, regular_hod = VARIANTS[variant]
    b = P.bull_flag(open, high, low, close, volume, need_ema=need_ema, no_doji=no_doji)
    f = stock_filter(t, close, volume, prev_close, base_vol)
    target = P.high_of_day_before(high, f["regular"] if regular_hod else None)
    setup = fillna(b["setup"], False)
    stop = where(setup, b["flag_low"], close * (1.0 - ctl_stop))
    room = fillna((close < target) & (close > stop), False)
    return b, f, target, stop, room, setup


def make_strategy(n: int, variant: str = "pattern", costs: str = "none"):
    @strategy(size=percent_of_equity(100), costs=COSTS[costs], capital=SLEEVE * n, sleeves=n)
    def bull_flag(t: Time, open: Price, high: Price, low: Price, close: Price, volume: Volume, prev_close: Price,
                  base_vol: Volume, ctl_stop: Ratio) -> Orders:
        b, f, target, stop, room, setup = _orders(t, open, high, low, close, volume, prev_close, base_vol,
                                                  ctl_stop, variant)
        return Orders(entry=where(setup & f["ok"] & room, 1.0, 0.0), stop=stop, target=target, frozen=True)

    return bull_flag


def make_funnel():
    """The pattern's rules one after another (pattern.FUNNEL), and the stock filter, per bar."""
    outs = {f"r{i}": Bool for i in range(len(P.FUNNEL))}
    outs["ok"] = Bool

    @signal
    def bull_flag_funnel(t: Time, open: Price, high: Price, low: Price, close: Price, volume: Volume,
                         prev_close: Price, base_vol: Volume, ctl_stop: Ratio) -> outs:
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
    """The same rules as a signal: where the filter passes, where a setup is, and where a random entry may go
    (the filter passes and the close is under the target; its stop is drawn below the close)."""
    @signal
    def bull_flag_scan(t: Time, open: Price, high: Price, low: Price, close: Price, volume: Volume,
                       prev_close: Price, base_vol: Volume, ctl_stop: Ratio) -> {
            "ok": Bool, "setup": Bool, "eligible": Bool, "rvol": Ratio, "stop": Price, "target": Price, "k": Ratio}:
        b, f, target, stop, room, setup = _orders(t, open, high, low, close, volume, prev_close, base_vol,
                                                  ctl_stop, variant)
        return {"ok": f["ok"], "setup": setup & f["ok"] & room, "eligible": f["ok"] & fillna(close < target, False),
                "rvol": f["rvol"], "stop": stop, "target": target, "k": b["k"]}

    return bull_flag_scan


# =============================================================================
# Data
# =============================================================================
def ny(index_utc) -> tuple:
    t = index_utc.tz_convert(TZ)
    return t, np.asarray(t.hour * 60 + t.minute), np.asarray(t.date)


class Splits:
    """Yahoo's intraday prices are split-adjusted to today's shares; its volumes are not (they are the shares
    that traded that day). `factor(sym, day)` turns an adjusted price into the price that traded on `day`: the
    product of new/old shares over the splits that took effect after `day` (1/20 before a 1-for-20 reverse
    split). A day's raw volume is in that day's shares; times factor(day) / factor(d) it is in day d's."""

    def __init__(self, splits: pd.DataFrame | None = None):
        self.by = {}
        if splits is not None and len(splits):
            # the New York day the split takes effect: Yahoo stamps it at the open (13:30 or 14:30 UTC); a stamp
            # at or after 16:00 New York (midnight UTC, say) means the next day
            d = (pd.to_datetime(splits["date"], utc=True).dt.tz_convert(TZ) + pd.Timedelta(hours=8)).dt.date
            num_den = splits["ratio"].str.split(":", expand=True).astype(float)
            for sym, day, num, den in zip(splits["symbol"], d, num_den[0], num_den[1]):
                if (day, num / den) not in self.by.setdefault(sym, []):
                    self.by[sym].append((day, num / den))

    @classmethod
    def load(cls, path: str) -> "Splits":
        return cls(pd.read_csv(path)) if os.path.exists(path) else cls()

    def factor(self, sym, day) -> float:
        f = 1.0
        for d, r in self.by.get(sym, ()):
            if day < d:
                f *= r
        return f

    def count(self) -> tuple:
        return sum(len(v) for v in self.by.values()), len(self.by)

    def ratio_text(self, r: float) -> str:
        return f"1-for-{1 / r:.0f}" if r < 1 else f"{r:.0f}-for-1"


def volume_check(b5: pd.DataFrame, splits: Splits, daily: dict, k: int = 5) -> dict:
    """Are Yahoo's intraday volumes adjusted for splits? Compare them with its daily bars over the k sessions
    before each split. Yahoo's daily bars are sometimes adjusted for a recent split and sometimes not yet, but
    always prices and volumes together, so the product (5-minute volume / daily volume) x (5-minute close /
    daily close) cancels whatever they did. Intraday prices are adjusted (they are continuous across ex-dates);
    if intraday volumes are raw shares, the product times the day's price factor (Splits.factor) is 1, and if
    they are adjusted it is that factor (0.05 for a 1-for-20 split)."""
    out, rows = [], []
    for sym, events in splits.by.items():
        if sym not in daily or sym not in b5.index.get_level_values("symbol"):
            continue
        x = b5.xs(sym, level="symbol")
        _, mod, day = ny(x.index)
        reg = (mod >= OPEN) & (mod < CLOSE)
        g = pd.DataFrame({"v": x["volume"].to_numpy()[reg], "c": x["close"].to_numpy()[reg]}, index=day[reg])
        m5 = g.groupby(level=0).agg(v=("v", "sum"), c=("c", "last"))
        dd = daily[sym]
        dd = pd.DataFrame(dd.to_numpy(), columns=dd.columns, index=dd.index.tz_convert(TZ).date)
        both = m5.join(dd, rsuffix="_d", how="inner").dropna()
        both = both[(both["volume"] > 0) & (both["v"] > 0)]
        for d, r in events:
            pre = both[both.index < d].tail(k)
            if len(pre) < k:
                continue
            f = np.array([splits.factor(sym, t) for t in pre.index])
            stat = float(np.median(pre["v"] / pre["volume"] * pre["c"] / pre["close"] * f))
            out.append(stat)
            rows.append((sym, d, r, stat))
    out = np.array(out)
    volume_check.rows = rows
    return {"n": len(out), "median": float(np.median(out)), "raw_pct": float(((out > 0.5) & (out < 2)).mean() * 100)}


class Sessions:
    """Per stock, from its 5-minute bars: each New York session's regular close and its cumulative
    regular-session volume at every 5-minute boundary from 09:30 to 16:00 (79 points)."""

    SLOTS = (CLOSE - OPEN) // 5

    def __init__(self, b5: pd.DataFrame, splits: Splits | None = None):
        self.splits = splits or Splits()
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
        """The previous session's regular close, split-adjusted to today's shares (as a scanner shows it), in
        the prices that traded on `day`."""
        days = self.days.get(sym)
        if days is None:
            return math.nan
        i = np.searchsorted(days, day)
        return float(self.close[sym][i - 1]) * self.splits.factor(sym, day) if i > 0 else math.nan

    def baseline(self, sym, day):
        """The average cumulative volume curve of the RVOL_DAYS sessions before `day`, in `day`'s shares (None
        without enough sessions)."""
        days = self.days.get(sym)
        if days is None:
            return None
        i = np.searchsorted(days, day)
        if i < RVOL_DAYS:
            return None
        fd = self.splits.factor(sym, day)
        scale = np.array([self.splits.factor(sym, d) / fd for d in days[i - RVOL_DAYS:i]])
        return (self.cum[sym][i - RVOL_DAYS:i] * scale[:, None]).mean(axis=0)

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
    previous close, and RVOL_DAYS earlier sessions for the volume baseline. Prices are the ones that traded
    that day (Yahoo's split adjustment undone, see Splits)."""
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
            f = ses.splits.factor(sym, d)
            c = df["close"].to_numpy()[m] * f
            w = (mod[m] >= ENTRY_FROM) & (mod[m] < ENTRY_UNTIL)
            if not np.any(w & (c >= PRICE_MIN) & (c <= PRICE_MAX) & (c / pc - 1 >= GAIN_MIN)):
                continue
            curve = ses.baseline(sym, d)
            if curve is None:
                continue
            sub = df[m]
            ts = (base_t + pd.to_timedelta(mod[m], unit="min")).tz_localize(TZ).tz_convert("UTC")
            frames.append(pd.DataFrame({
                "open": sub["open"].to_numpy() * f, "high": sub["high"].to_numpy() * f,
                "low": sub["low"].to_numpy() * f, "close": c, "volume": np.nan_to_num(sub["volume"].to_numpy()),
                "prev_close": pc, "base_vol": Sessions.at(curve, mod[m] + minutes), "ctl_stop": math.nan,
                "split_factor": f, "real_time": sub.index,
                "instrument": f"{sym} {d}"}, index=pd.DatetimeIndex(ts, name="timestamp")))
    if not frames:
        return pd.DataFrame(columns=INPUTS + ["split_factor", "real_time"],
                            index=pd.MultiIndex.from_arrays([pd.DatetimeIndex([], tz="UTC"), []],
                                                            names=["timestamp", "instrument"]))
    return pd.concat(frames).set_index("instrument", append=True).sort_index()


def delist_flags(long: pd.DataFrame) -> np.ndarray:
    """1.0 on each stock-day's last row: Weir closes the position there at the close."""
    inst = long.index.get_level_values("instrument")
    pos = np.arange(len(long))
    last = pd.Series(pos, index=inst).groupby(level=0).max().to_numpy()
    out = np.zeros(len(long))
    out[last] = 1.0
    return out


INPUTS = ["open", "high", "low", "close", "volume", "prev_close", "base_vol", "ctl_stop"]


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
def backtest(long: pd.DataFrame, variant: str, costs: str, engine: str = "auto", entries=None, ctl_stop=None):
    """The strategy over the stacked stock-days; with `entries` (and `ctl_stop`, each random entry's stop
    distance), the random-entry probe."""
    n = long.index.get_level_values("instrument").nunique()
    strat = make_strategy(n, variant, costs)
    cols = {strat.DELIST_INPUT: delist_flags(long)}
    data = long[INPUTS]
    if entries is not None:
        strat = strat.with_entries()
        cols[strat.ENTRY_INPUT] = entries
        if ctl_stop is not None:
            data = data.assign(ctl_stop=ctl_stop)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = strat.backtest(data, engine=engine, **cols)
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
    # the account starts at K the day before the first trading day, so the first day's P&L is a return too
    start = pd.Series([float(K)], index=[pd.DatetimeIndex(all_days)[0] - pd.Timedelta(days=1)])
    equity = pd.concat([start, K + per_day.cumsum()])
    return {"equity": equity, "K": K, "pnl": float(last.sum()), "per_day": per_day, "per_stock_day": last}


def boot_sharpe(equity: pd.Series, draws: int = BOOT, seed: int = SEED) -> tuple:
    """A 95% interval for the annualised Sharpe by resampling days with replacement (percentile bootstrap)."""
    r = equity.pct_change().dropna().to_numpy()
    rng = np.random.default_rng(seed)
    x = r[rng.integers(0, len(r), size=(draws, len(r)))]
    sd = x.std(axis=1, ddof=1)
    sr = np.where(sd > 0, x.mean(axis=1) / np.where(sd > 0, sd, 1.0), np.nan) * math.sqrt(PERIODS)
    lo, hi = np.nanpercentile(sr, [2.5, 97.5])
    return float(lo), float(hi)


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
    s["boot_lo"], s["boot_hi"] = boot_sharpe(acct["equity"])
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
    """Per stock-day with entries: (rows where a random entry may go: the filter passes and the close is under
    the target, never the last row; how many entries it really had)."""
    filled = res.bars["entry_price"].notna().to_numpy()
    plan = []
    for _, rows in res.bars.groupby(level="instrument", sort=False).indices.items():
        k = int(filled[rows].sum())
        if k:
            room = rows[:-1][eligible[rows[:-1]]]
            plan.append((room, min(k, len(room))))
    return plan


def stop_distances(tr: pd.DataFrame, long: pd.DataFrame) -> np.ndarray:
    """Each real trade's stop distance below its signal candle's close, as a fraction of that close."""
    close = long.groupby(level="instrument", sort=False)["close"].shift(1)     # at the entry row: the signal close
    sig = close.reindex(pd.MultiIndex.from_arrays([tr["entry_time"], tr["instrument"]])).to_numpy()
    return (sig - tr["stop"].to_numpy()) / sig


def control_entries(plan: list, dists: np.ndarray, n: int, rng) -> tuple:
    """One run's random entries (+1 at the chosen rows) and their stop distances (drawn from the real trades')."""
    entry, ctl = np.zeros(n), np.full(n, np.nan)
    for room, m in plan:
        rows = rng.choice(room, size=m, replace=False)
        entry[rows] = 1.0
        ctl[rows] = rng.choice(dists, size=m)
    return entry, ctl


def _control_run(k: int) -> tuple:
    c = _CTL
    rng = np.random.default_rng([*c["seed"], k])
    entry, ctl = control_entries(c["plan"], c["dists"], len(c["long"]), rng)
    r = backtest(c["long"], c["variant"], c["costs"], entries=entry, ctl_stop=ctl)
    acct = account(r, c["long"], c["days"])
    s = stats(acct["equity"], [], acct["K"], periods=PERIODS, freq=None)
    tr = trade_table(r, c["long"])
    return s["sharpe"], float(np.nanmean(tr["R"])) if len(tr) else math.nan, float(acct["pnl"])


def random_entry_control(res, long, days, eligible, variant, costs, own: dict, tr: pd.DataFrame, runs=RUNS,
                         workers=WORKERS):
    assert res.bars.index.equals(long.index)   # the eligible flags are in the long frame's row order
    plan = control_plan(res, eligible)
    dists = stop_distances(tr, long)
    dists = dists[np.isfinite(dists) & (dists > 0)]
    _CTL.update(long=long, days=days, plan=plan, dists=dists, variant=variant, costs=costs,
                seed=[SEED, len(long), list(VARIANTS).index(variant)])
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
    return (f"Sharpe {s['sharpe']:+.2f} (95% CI {s['sharpe_lo']:+.2f} to {s['sharpe_hi']:+.2f}; bootstrap over days "
            f"{s['boot_lo']:+.2f} to {s['boot_hi']:+.2f}) | P&L "
            f"${s['pnl']:+,.0f} on K=${s['K']:,.0f} ({s['return_pct']:+.1f}%) | max DD {s['max_drawdown_pct']:.1f}% | "
            f"without the best trade ${s['pnl_ex_best']:+,.0f} | trades {s['trades']:,} | win {s['win']:.0f}% | "
            f"median stop distance {s['risk_pct']:.1f}% of price | avg R {s['avg_R']:+.2f} (median {s['med_R']:+.2f}, "
            f"before costs {s['avg_R_gross']:+.2f})")


def drop_vs(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Trades in `a` that `b` doesn't have (same stock-day and entry bar)."""
    kb = set(zip(b["instrument"], b["entry_time"]))
    return a[[k not in kb for k in zip(a["instrument"], a["entry_time"])]]


def details(tr: pd.DataFrame, s: dict, long: pd.DataFrame, say) -> None:
    """The per-trade numbers the README quotes, for the pattern with no costs."""
    best = tr.loc[tr["pnl"].idxmax()]
    rest = tr.drop(index=best.name)
    risk_c = (tr["entry_price"] - tr["stop"]) * 100
    say(f"      best trade {best['instrument']}: entry ${best['entry_price']:.2f}, stop ${best['stop']:.2f}, exit "
        f"${best['exit_price']:.2f} ({best['reason']}), P&L ${best['pnl']:+,.0f}, {best['R']:+.1f} R; without it P&L "
        f"${s['pnl'] - best['pnl']:+,.0f}, avg R {rest['R'].mean():+.2f}, win {(rest['pnl'] > 0).mean() * 100:.0f}%")
    x = long.xs(best["instrument"], level="instrument")
    regm = np.array([OPEN <= t.hour * 60 + t.minute < CLOSE for t in x.index.tz_convert(TZ)])
    f = float(x["split_factor"].iloc[0])
    sym, day = best["instrument"].split(" ")
    say(f"      its stock-day: previous close ${x['prev_close'].iloc[0]:.2f}, regular session ${x['low'][regm].min():.2f} "
        f"to ${x['high'][regm].max():.2f}; split factor {f:g}" + (
            f" (Yahoo shows ${x['low'][regm].min() / f:,.0f} to ${x['high'][regm].max() / f:,.0f}; splits after "
            f"{day}: " + ", ".join(f"{d} {details.splits.ratio_text(r)}" for d, r in details.splits.by.get(sym, ())
                                   if str(d) > day) + ")" if f != 1.0 else ""))
    pre = x[[t.hour * 60 + t.minute < OPEN for t in x.index.tz_convert(TZ)]]
    if len(pre):
        top = pre["high"].idxmax()
        say(f"      its stock-day's pre-market high: ${pre['high'].max():.2f} at {top.tz_convert(TZ):%H:%M} on a bar with "
            f"volume {pre.loc[top, 'volume']:.0f}; pre-market bars {len(pre)}, all with volume 0: "
            f"{bool((pre['volume'] == 0).all())}")
    say(f"      reached the target: {int((tr['reason'] == 'target').sum())} of {len(tr)}; median entry price "
        f"${tr['entry_price'].median():.2f}; median stop {risk_c.median():.1f} cents ({s['risk_pct']:.1f}% of price) "
        f"under the entry; trades worse than -3 R: " + ", ".join(f"{r['instrument']} {r['R']:+.1f} R"
                                                                   for _, r in tr[tr["R"] < -3].iterrows()))
    say(f"      1 cent a share each way on the median trade: {2 / risk_c.median():.2f} R")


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
    splits = Splits.load(os.path.join(DATA, "splits.csv"))
    ses = Sessions(b5, splits)
    details.splits = splits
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
    n_sp, n_sp_stocks = splits.count()
    largest = min((r, sym, d) for sym, v in splits.by.items() for d, r in v)
    say(f"   splits: Yahoo reports {n_sp} in the data's window, in {n_sp_stocks} stocks, the largest "
        f"{splits.ratio_text(largest[0])} ({largest[1]} on {largest[2]}); prices are un-adjusted to what traded each day")
    twice = {k: v for k, v in splits.by.items() if len(v) > 1}
    say(f"   stocks with more than one split: {len(twice)}: " + "; ".join(
        f"{k} " + ", ".join(f"{d} {splits.ratio_text(r)}" for d, r in sorted(v)) for k, v in sorted(twice.items())))
    for sym, v in sorted(twice.items()):
        ds = sorted(d for d, _ in v)
        for a, b in zip(ds, ds[1:]):
            if (b - a).days <= 3:   # splits on neighbouring days: show what undoing both gives
                x = b5.xs(sym, level="symbol")
                _, mod, day = ny(x.index)
                reg = (mod >= OPEN) & (mod < CLOSE)
                c = pd.Series(x["close"].to_numpy()[reg], index=day[reg]).groupby(level=0).last()
                around = c[(c.index < b)].tail(2)
                say(f"   {sym}: splits on {a} and {b}; Yahoo's prices before {a} are {1 / splits.factor(sym, around.index[0]):.0f}x "
                    f"what traded; undoing every split gives regular-session closes " + ", ".join(
                        f"${p * splits.factor(sym, d):.2f} on {d}" for d, p in around.items()))
    dpath = os.path.join(DATA, "daily_splits.pkl")
    if os.path.exists(dpath):
        vc = volume_check(b5, splits, pd.read_pickle(dpath))
        say(f"   are Yahoo's intraday volumes split-adjusted? Before each of {vc['n']} splits, (5-minute volume / daily "
            f"volume) x (5-minute close / daily close) x the day's price factor has median {vc['median']:.2f}: 1 if "
            f"intraday volumes are raw shares, the price factor if adjusted; within 0.5-2 for {vc['raw_pct']:.0f}% of "
            f"splits. So they are raw, and the volume baseline is converted to each day's shares")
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
        # what un-adjusting the splits changes: the same run on Yahoo's split-adjusted prices
        adj = Sessions(b5)
        long_adj, _ = eligible_panel(stock_days(bars, minutes, adj, first_day=first_1m if tf == "1m" else None))
        su = set(make_scanner().backtest(long[INPUTS]).pipe(lambda x: x.index[x["setup"].fillna(0).astype(bool)]))
        sa = set(make_scanner().backtest(long_adj[INPUTS]).pipe(lambda x: x.index[x["setup"].fillna(0).astype(bool)]))
        ia, iu = set(long_adj.index.get_level_values("instrument")), set(long.index.get_level_values("instrument"))
        split_days = int((long.groupby(level="instrument")["split_factor"].first() != 1.0).sum())
        split_line = (f"   splits: {split_days} eligible stock-days come before a split of their stock. Against Yahoo's "
                      f"adjusted prices and unconverted volumes: {len(ia - iu)} stock-days and {len(sa - su)} setups "
                      f"drop out, {len(iu - ia)} stock-days and {len(su - sa)} setups come in")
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
        say(split_line)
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
                    ctl = random_entry_control(res, long, all_days, eligible, variant, c, s["stats"], s["trades"])
                    out[tf][variant]["control"] = ctl
                    say(f"      random-entry control ({ctl['runs']} runs, {ctl['entries']:,} entries each at random "
                        f"eligible bars of the same stock-days, stops at the real trades' distances): Sharpe median {ctl['sharpe_median']:+.2f} (middle 90% "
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
                        details(s["trades"], s["stats"], long, say)
                    if variant != "pattern":
                        dropped = drop_vs(out[tf]["trades"], s["trades"])
                        say(f"      trades of the pattern this variant doesn't take: {len(dropped)}, their R: "
                            + ", ".join(f"{r:+.1f}" for r in sorted(dropped["R"].dropna())) + f"; new trades: "
                            f"{len(drop_vs(s['trades'], out[tf]['trades']))}")
    w = sorted(backtest.warnings)
    say("\nWeir runtime warnings: " + ("; ".join(w) if w else "none"))
    say("\nHEADLINE (no costs / 1c per share / 0.2% per side)")
    say(f"   {'timeframe':<10}{'variant':<22}{'setups':>7}{'win':>6}{'avg R':>7}{'P&L':>9}   "
        f"{'Sharpe, no costs (Lo 95% CI; bootstrap)':<44}{'1c/sh':>7}{'0.2%':>7}{'beats random':>14}")
    for tf in TIMEFRAMES:
        for v in VARIANTS:
            s0, s1, s2 = (out[tf][v][c] for c in COSTS)
            ci = (f"{s0['sharpe']:+.2f} ({s0['sharpe_lo']:+.2f} to {s0['sharpe_hi']:+.2f}; {s0['boot_lo']:+.2f} to "
                  f"{s0['boot_hi']:+.2f})")
            say(f"   {tf:<10}{v:<22}{s0['setups']:>7,}{s0['win']:>5.0f}%{s0['avg_R']:>+7.2f}{s0['pnl']:>+9,.0f}   "
                f"{ci:<44}{s1['sharpe']:>+7.2f}{s2['sharpe']:>+7.2f}{out[tf][v]['control']['beats_sharpe']:>13.0f}%")
    say(f"\n(total run time {(time.time() - t0) / 60:.0f} min)")
    with open(os.path.join(HERE, "results.txt"), "w", encoding="utf-8") as f:
        f.write(tee.buf.getvalue())
    pd.to_pickle(out, os.path.join(DATA, "results.pkl"))


if __name__ == "__main__":
    main()
