"""Do the audited TradingView strategies work on every Binance coin, delisted ones included?

    python ../crypto-momentum/fetch_data.py   # the data, shared with the momentum study (git-ignored)
    python study.py                           # prints the report and writes results.txt

The TradingView case study (../tradingview-strategies) audited five popular
strategies, each on one market. This one runs the ones that aren't tied to an
index or an ETF on every Binance USDT spot pair from 2020 to 2026, including
the coins that were delisted, as Weir panel strategies (design 0004, phase 5):

- Each coin trades the strategy in its own sleeve of the account, with its
  own broker. `@strategy(sleeves=n)`, n = the number of instruments, and
  `capital = n * $10,000`, so every sleeve is the scripts' own $10,000
  account. The account is the sum of the sleeves.
- A coin may only be entered while it is liquid: 30-day mean quote volume
  above $1M and at least 60 days of history (the momentum study's causal
  filter). Exits always run.
- A coin that delists is closed at its last close.

The strategies, with their published default settings, on daily bars:

1. **ATR Trend + MA** (lahonglam). Long and short, 10% of equity per trade,
   stop and target at the 70th percentiles of past trends' excursions, the
   script's 0.04% commission. The script's 2-point slippage is in BTC price
   units ($2 on a $60,000 coin, about 0.003%) and has no meaning on a coin
   priced at $0.001, so it is left out.
2. **UT Bot** (QuantNomad) and 3. **EWO/RSI Exhaustion** (Pridarasx). Both
   are published as stop-and-reverse strategies (always in the market, long
   or short). Each runs twice on the panel: as published (an opposite signal
   reverses; design 0016 made `when_in_position="reverse"` legal with
   sleeves), and as its long-only spot version (a buy signal goes long, a
   sell signal goes flat), the only version Binance spot can trade. Sizing as
   published: UT Bot 100% of equity, EWO a fixed $10,000 per entry. Costs as
   published: none.

Every strategy is also run with Binance's 0.1% taker fee per side.

Momentum Sequence (sized in NQ futures contracts) and TASC 1% a Week (a New
York session calendar on TQQQ) are specific to an index future and an ETF,
and are left out.

Like strategies.py, whose signals this file imports and whose order rules it
restates for the panel, this file is MPL-2.0 (https://mozilla.org/MPL/2.0/).
"""

from __future__ import annotations

import importlib.util
import io
import json
import math
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TV = os.path.join(HERE, "..", "tradingview-strategies")
for p in (TV, os.path.join(HERE, "..", "..", "python")):
    if p not in sys.path:
        sys.path.insert(0, p)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _load(name: str, path: str):
    """Import a module by path: crypto-momentum's fetch_data.py shares its file name with the TradingView
    study's, so it can't simply be put on sys.path next to it."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


momentum_data = _load("crypto_momentum_fetch_data", os.path.join(HERE, "..", "crypto-momentum", "fetch_data.py"))

from strategies import atr_trend, ewo_signal, trend_targets  # noqa: E402
from ut_bot import ut_bot  # noqa: E402
from weir import (Costs, Notional, Orders, Price, Ratio, Volume, WeirWarning, from_entry, isnan, lag,  # noqa: E402
                  notional, percent_of_equity, rolling_mean, strategy, where)
from weir.research import random_entry_control, stats  # noqa: E402

# --- Parameters (all documented in the README) ---------------------------------------------------------------
SLEEVE = 10_000.0           # each coin's sleeve: the scripts' own $10,000 account
MIN_QUOTE_VOLUME = 1e6      # liquid: 30-day mean daily quote volume above $1M ...
VOLUME_DAYS = 30
MIN_HISTORY = 60            # ... and at least 60 days of history
BINANCE_FEE_PCT = 0.1       # Binance spot taker fee, per side
RUNS = 300                  # random-entry control runs per strategy (each is a full panel backtest)
SEED = 39
PERIODS, FREQ = 365, "D"    # crypto trades every day
BTC = "BTCUSDT"
# the columns of `res.bars` that the broker writes, compared one by one in `sleeves_match_per_coin`
BROKER_COLUMNS = ["position", "avg_price", "cash", "equity", "entry_price", "exit_price", "exit_reason", "trade_pnl",
                  "next_entry", "next_exit", "stop", "target", "entry_qty", "entry_limit", "on_close", "exit2_price",
                  "exit2_reason", "exit2_pnl", "entry_req", "exit_qty", "exit2_qty", "impact", "liq_price",
                  "maintenance", "margin_capped", "margin_clamped", "forgiven", "funding", "borrow", "carry",
                  "borrow_refused", "entry_stop", "entry_bars_left", "stop_limit_refused"]


def liquid(close, quote_volume):
    """Causal universe filter: what a trader knows at today's close. lag(close, 59) exists only from an
    instrument's 60th bar, since each instrument steps on its own bars."""
    return (rolling_mean(quote_volume, VOLUME_DAYS) > MIN_QUOTE_VOLUME) & ~isnan(lag(close, MIN_HISTORY - 1))


def _account(n):
    """`sleeves=n` with a $10,000 sleeve each; n=None is the single-instrument strategy with $10,000."""
    return {"capital": SLEEVE * (n or 1), "sleeves": n}


# =============================================================================
# The strategies. `n` = sleeves (None: one instrument, no sleeves)
# =============================================================================
def atr_trend_panel(n, comm_pct=0.04):
    """ATR Trend + MA as published (strategies.atr_trend_strategy), entries gated on `liquid`."""
    @strategy(size=percent_of_equity(10), costs=Costs(commission_pct=comm_pct), **_account(n))
    def atr_trend_trades(open: Price, high: Price, low: Price, close: Price, quote_volume: Notional,
                         tp_pct: Ratio, sl_pct: Ratio) -> Orders:
        trend = atr_trend(high, low, close)
        flip = (trend != lag(trend, 1)) & (abs(trend) == 1.0)
        return Orders(entry=where(flip & liquid(close, quote_volume), trend, 0.0), when_in_position="ignore",
                      stop=from_entry(-sl_pct / 100.0), target=from_entry(tp_pct / 100.0))

    return atr_trend_trades


def ut_bot_panel(n, comm_pct=0.0):
    """UT Bot, long-only: a buy goes long at the next open, a sell goes flat. 100% of the sleeve's equity."""
    @strategy(size=percent_of_equity(100), costs=Costs(commission_pct=comm_pct), **_account(n))
    def ut_bot_long(open: Price, high: Price, low: Price, close: Price, quote_volume: Notional) -> Orders:
        sig = ut_bot(high, low, close)
        return Orders(entry=where((sig > 0.0) & liquid(close, quote_volume), 1.0, 0.0), exit=sig < 0.0)

    return ut_bot_long


def ewo_panel(n, comm_pct=0.0):
    """EWO/RSI Exhaustion, long-only: a buy goes long, a sell goes flat. A fixed $10,000 per entry."""
    @strategy(size=notional(SLEEVE), costs=Costs(commission_pct=comm_pct), **_account(n))
    def ewo_long(open: Price, high: Price, low: Price, close: Price, volume: Volume,
                 quote_volume: Notional) -> Orders:
        sig = ewo_signal(high, low, close, volume)
        return Orders(entry=where((sig > 0.0) & liquid(close, quote_volume), 1.0, 0.0), exit=sig < 0.0)

    return ewo_long


def buy_and_hold_panel(n, comm_pct=BINANCE_FEE_PCT):
    """Buy each coin with its whole sleeve the first day it is liquid; hold it to the end or its delisting."""
    @strategy(size=percent_of_equity(100), costs=Costs(commission_pct=comm_pct), **_account(n))
    def buy_and_hold(open: Price, high: Price, low: Price, close: Price, quote_volume: Notional) -> Orders:
        return Orders(entry=where(liquid(close, quote_volume), 1.0, 0.0))

    return buy_and_hold


# The reversing originals, as published (design 0016, phase 3). An opposite signal reverses; while the coin
# is illiquid it only closes the position (exits always run). Both scripts' signals alternate (a buy is never
# followed by another buy), so a signal while illiquid is always an exit. With sleeves, a coin that delists
# on a bar where it reverses has two exits on that bar: the reversal at the open and the delisting close at
# the close. engine="auto" runs these on the Python engine until the Rust engine supports two exits per bar
# (LUC-55), and on Rust from then on, with no change here.
def ut_bot_reversing_panel(n, comm_pct=0.0):
    """UT Bot as published: stop-and-reverse, 100% of the sleeve's equity."""
    @strategy(size=percent_of_equity(100), costs=Costs(commission_pct=comm_pct), **_account(n))
    def ut_bot_reversing(open: Price, high: Price, low: Price, close: Price, quote_volume: Notional) -> Orders:
        sig = ut_bot(high, low, close)
        ok = liquid(close, quote_volume)
        return Orders(entry=where(ok, sig, 0.0), exit=(sig != 0.0) & ~ok, when_in_position="reverse")

    return ut_bot_reversing


def ewo_reversing_panel(n, comm_pct=0.0):
    """EWO/RSI Exhaustion as published: stop-and-reverse, a fixed $10,000 per entry."""
    @strategy(size=notional(SLEEVE), costs=Costs(commission_pct=comm_pct), **_account(n))
    def ewo_reversing(open: Price, high: Price, low: Price, close: Price, volume: Volume,
                      quote_volume: Notional) -> Orders:
        sig = ewo_signal(high, low, close, volume)
        ok = liquid(close, quote_volume)
        return Orders(entry=where(ok, sig, 0.0), exit=(sig != 0.0) & ~ok, when_in_position="reverse")

    return ewo_reversing


STRATEGIES = {
    "atr": {"short": "ATR TREND + MA",
            "title": "ATR TREND + MA (long and short, as published; 10% of the sleeve per trade)",
            "build": atr_trend_panel, "costs": (0.04, BINANCE_FEE_PCT), "audit": "the script's 0.04% commission"},
    "ut_rev": {"short": "UT BOT, REVERSING",
               "title": "UT BOT, reversing as published (long and short; 100% of the sleeve per trade)",
               "build": ut_bot_reversing_panel, "costs": (0.0, BINANCE_FEE_PCT), "audit": "no costs, as published"},
    "ut": {"short": "UT BOT, LONG-ONLY",
           "title": "UT BOT, long-only spot version (100% of the sleeve per trade)",
           "build": ut_bot_panel, "costs": (0.0, BINANCE_FEE_PCT), "audit": "no costs, as published"},
    "ewo_rev": {"short": "EWO/RSI, REVERSING",
                "title": "EWO/RSI EXHAUSTION, reversing as published (long and short; $10,000 per entry)",
                "build": ewo_reversing_panel, "costs": (0.0, BINANCE_FEE_PCT), "audit": "no costs, as published"},
    "ewo": {"short": "EWO/RSI, LONG-ONLY",
            "title": "EWO/RSI EXHAUSTION, long-only spot version ($10,000 per entry)",
            "build": ewo_panel, "costs": (0.0, BINANCE_FEE_PCT), "audit": "no costs, as published"},
}
# the reversing originals and their long-only spot versions
REVERSING = {"ut_rev": "ut", "ewo_rev": "ewo"}


# =============================================================================
# Data
# =============================================================================
def load_panel(data_dir: str | None = None) -> pd.DataFrame:
    """The momentum study's panel: one row per (date, instrument), every Binance USDT pair, delisted included."""
    df = pd.read_csv(os.path.join(data_dir or momentum_data.DATA, "panel.csv.gz"), parse_dates=["date"])
    df["date"] = pd.to_datetime(df["date"], utc=True)
    cols = ["open", "high", "low", "close", "volume", "quote_volume"]
    return df.set_index(["date", "instrument"]).sort_index()[cols]


def add_atr_levels(long: pd.DataFrame) -> pd.DataFrame:
    """ATR Trend's take-profit / stop-loss percentages per coin (strategies.trend_targets, the one part of
    the script Weir can't express: arrays of past trends). Each coin's come from its own bars only."""
    tp, sl = np.full(len(long), np.nan), np.full(len(long), np.nan)
    for _, pos in long.groupby(level="instrument", sort=False).indices.items():
        sub = long.iloc[pos]
        tp[pos], sl[pos] = trend_targets(sub)
    return long.assign(tp_pct=tp, sl_pct=sl)


def survivors_only(long: pd.DataFrame) -> pd.DataFrame:
    """Only the instruments still trading on the panel's last day: the coin list an exchange shows today."""
    inst = long.index.get_level_values("instrument")
    t = long.index.get_level_values(0)
    last = pd.Series(t, index=inst).groupby(level=0).max()
    return long[inst.isin(last.index[last == t.max()])]


def instruments(long: pd.DataFrame) -> list:
    return list(long.index.get_level_values("instrument").unique())


# =============================================================================
# Running and measuring
# =============================================================================
def backtest(strat, long, engine="auto"):
    """(result, Weir runtime warnings, engine used, seconds)."""
    t0 = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = strat.backtest(long, engine=engine)
    used = "rust" if any("rust" in k for k in getattr(strat, "_programs", {})) else "python"
    if engine == "python":
        used = "python"
    msgs = [str(w.message) for w in caught if str(w.message)[:1] == "W"]
    return res, msgs, used, time.time() - t0


def coin_table(res) -> pd.DataFrame:
    """Per instrument: entries, Sharpe of its sleeve (daily, annualised, over its own life), total return, and
    whether the sleeve was ruined (its equity reached zero or below: a short with no stop can take it there,
    since the broker has no margin call). A ruined sleeve's Sharpe counts only up to the ruin (weir.research.stats,
    W0910, reported here as the `ruined` column instead of a warning per coin); its return is its true final
    equity, -100% or worse."""
    bars = res.bars
    inst = bars.index.get_level_values("instrument")
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        for name, pos in pd.Series(np.arange(len(bars))).groupby(inst.to_numpy()).indices.items():
            b = bars.iloc[pos]
            eq = pd.Series(b["equity"].to_numpy(), index=b.index.get_level_values(0))
            entries = int(b["entry_price"].notna().sum())
            st = stats(eq, [], res.sleeve, periods=PERIODS, freq=FREQ) if entries else {"sharpe": math.nan,
                                                                                       "ruined": None}
            last = eq.dropna()
            rows.append({"instrument": name, "entries": entries, "sharpe": st["sharpe"],
                         "ret": (last.iloc[-1] / res.sleeve - 1) * 100 if len(last) else math.nan,
                         "ruined": st["ruined"] is not None, "final": last.iloc[-1] if len(last) else math.nan})
    return pd.DataFrame(rows).set_index("instrument")


def healthy(c: pd.DataFrame) -> pd.DataFrame:
    """The coins whose sleeve was never ruined: the ones whose Sharpe ratio covers the coin's whole life."""
    return c[~c["ruined"]]


def exposure(res, long, bars_per_year: float = PERIODS) -> dict:
    """Average exposure (sum of |position| x close over account equity, per bar) and the annualised return
    on the capital actually deployed: the account's total P&L over the sum of each bar's opening exposure,
    times the bars in a year (365 daily bars here; the intraday study passes its own)."""
    gross = (res.bars["position"].abs() * long["close"].reindex(res.bars.index)).groupby(level=0).sum()
    eq = res.equity
    gross = gross.reindex(eq.index)
    pnl = eq.diff()
    deployed = gross.shift(1)
    ok = pnl.notna() & deployed.notna()
    rodc = pnl[ok].sum() / deployed[ok].sum() * bars_per_year * 100 if deployed[ok].sum() > 0 else math.nan
    return {"exposure": float((gross / eq).mean() * 100), "max_exposure": float((gross / eq).max() * 100),
            "rodc": float(rodc)}


def delistings(res) -> dict:
    """Positions that were open when their coin delisted (closed at the last close, exit reason 'close')."""
    t = res.trades
    d = t[t["reason"] == "close"] if len(t) else t
    pnl = d["pnl"].to_numpy(dtype=float) if len(d) else np.zeros(0)
    side = d["side"].to_numpy() if len(d) else np.zeros(0)
    return {"n": len(d), "pnl": float(pnl.sum()), "mean_pct": float(np.mean(pnl) / res.sleeve * 100) if len(pnl) else math.nan,
            "worst_pct": float(pnl.min() / res.sleeve * 100) if len(pnl) else math.nan,
            "losers": int((pnl < 0).sum()), "long": int((side > 0).sum()),
            "pnl_long": float(pnl[side > 0].sum()), "pnl_short": float(pnl[side < 0].sum())}


def by_side(res) -> dict:
    """Every closed trade's P&L (delisting closes included), by side: {1: (count, P&L), -1: (count, P&L)}."""
    t = res.trades
    out = {}
    for side in (1, -1):
        p = t.loc[t["side"] == side, "pnl"].to_numpy(dtype=float) if len(t) else np.zeros(0)
        out[side] = (len(p), float(p.sum()))
    return out


def biggest_trades(res, k: int = 3) -> tuple:
    """The k largest winning and losing closed trades: (winners, losers), each a list of dicts."""
    t = res.trades
    if not len(t):
        return [], []
    cols = ["instrument", "side", "entry_time", "exit_time", "reason", "pnl"]
    srt = t.sort_values("pnl", kind="stable")
    win, lose = srt[srt["pnl"] > 0], srt[srt["pnl"] < 0]
    return (win.tail(k)[cols].iloc[::-1].to_dict("records"), lose.head(k)[cols].to_dict("records"))


def without_delisting_shorts(res, long) -> dict:
    """The account had its shorts closed at a delisting made nothing (exited at their entry price): its final
    equity minus those trades' P&L, as a return and a return a year. Those closes fill at a dying coin's thin
    last close, on a position the liquidity gate can't close while the coin is illiquid, and a lender would
    usually have recalled the borrow long before; this is the account without them."""
    d = delistings(res)
    eq = res.equity.dropna()
    final = eq.iloc[-1] - d["pnl_short"]
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    return {"pnl_short": d["pnl_short"], "return_pct": (final / res.capital - 1) * 100,
            "cagr": ((final / res.capital) ** (1 / years) - 1) * 100 if final > 0 else -100.0}


def account(res, long, bars_per_year: float = PERIODS) -> dict:
    s = res.stats(periods=PERIODS, freq=FREQ)
    eq = res.equity.dropna()
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    s["cagr"] = ((eq.iloc[-1] / res.capital) ** (1 / years) - 1) * 100 if eq.iloc[-1] > 0 else -100.0
    s["years"] = years
    s.update(exposure(res, long, bars_per_year))
    return s


def summarize(res, long) -> dict:
    return {"account": account(res, long), "coins": coin_table(res), "delist": delistings(res), "sides": by_side(res),
            "biggest": biggest_trades(res), "no_delist_shorts": without_delisting_shorts(res, long)}


def dist(x: pd.Series) -> dict:
    x = x.dropna()
    if not len(x):
        return {"n": 0, "median": math.nan, "q1": math.nan, "q3": math.nan, "pos": math.nan}
    return {"n": len(x), "median": float(x.median()), "q1": float(x.quantile(0.25)), "q3": float(x.quantile(0.75)),
            "pos": float((x > 0).mean() * 100)}


def btc_buy_and_hold(long) -> dict:
    btc = long.xs(BTC, level="instrument")["close"]
    return stats(btc / btc.iloc[0] * SLEEVE, [], SLEEVE, periods=PERIODS, freq=FREQ)


def btc_sleeve_matches(build, comm_pct, long, res) -> bool:
    """The panel's BTC sleeve == the strategy run alone on BTC's daily bars with capital / n, bit for bit."""
    alone = build(None, comm_pct).backtest(long.xs(BTC, level="instrument"))
    sleeve = res[BTC].bars
    cols = list(alone.bars.columns)
    return (list(sleeve.columns) == cols and np.array_equal(sleeve.index.to_numpy(), alone.bars.index.to_numpy())
            and all(np.array_equal(sleeve[c].to_numpy(dtype=float), alone.bars[c].to_numpy(dtype=float), equal_nan=True)
                    for c in cols))


def same_bits(a, b) -> bool:
    return (list(a.bars.columns) == list(b.bars.columns)
            and all(np.array_equal(a.bars[c].to_numpy(dtype=float), b.bars[c].to_numpy(dtype=float), equal_nan=True)
                    for c in a.bars.columns))


def per_coin_runs(build, long, comm_pct=0.0):
    """(name, the coin's bars, result): the strategy run on each coin alone, without sleeves, with $10,000.
    A position still open at a delisting stays open (a plain frame has no delisting) and is valued at the
    coin's last close."""
    strat = build(None, comm_pct)
    for name, pos in long.groupby(level="instrument", sort=False).indices.items():
        sub = long.iloc[pos].droplevel("instrument")
        yield name, sub, strat.backtest(sub)


def originals_per_coin(build, long, comm_pct=0.0) -> pd.DataFrame:
    """Per coin, the strategy run on that coin alone (`per_coin_runs`): entries, Sharpe and total return."""
    rows = []
    for name, _, r in per_coin_runs(build, long, comm_pct):
        entries = int(r.bars["entry_price"].notna().sum())
        eq = r.equity.dropna()
        rows.append({"instrument": name, "entries": entries,
                     "sharpe": r.stats(periods=PERIODS, freq=FREQ)["sharpe"] if entries else math.nan,
                     "ret": (eq.iloc[-1] / SLEEVE - 1) * 100 if len(eq) else math.nan})
    return pd.DataFrame(rows).set_index("instrument")


def sleeves_match_per_coin(build, long, res) -> dict:
    """Design 0016, §7's cross-check, for a panel result `res` of `build` with a $10,000 sleeve and no costs:
    each sleeve equals the strategy run on its coin alone (`per_coin_runs`), bit for bit, equity included.
    A delisting close at the last close with no costs books exactly the amount the per-coin run marks there,
    so only two things may differ, both on a delisted coin's last bar:

    - the broker's columns on that bar, where the panel books the close (position, cash, the exit slot);
    - the trade list: the per-coin run's trade still open at the end is, on the panel, a closed `close` trade
      at the coin's last close and bar, with the same entry. Every other trade is the same.

    Returns the number of coins checked, the coins that differ in any other way (`bad`), and the number of
    open trades that became `close` trades (`closed`), of which `two_exits` on a bar that also reversed."""
    end = long.index.get_level_values(0).max()
    cols = BROKER_COLUMNS
    out = {"coins": 0, "closed": 0, "two_exits": 0, "bad": []}
    for name, sub, alone in per_coin_runs(build, long, 0.0):
        mine = res[name]
        out["coins"] += 1
        gone = sub.index[-1] < end
        a, b = mine.bars[cols].to_numpy(dtype=float), alone.bars[cols].to_numpy(dtype=float)
        keep = len(a) - int(gone)
        ok = (mine.bars.index.equals(alone.bars.index) and a.shape == b.shape
              and np.array_equal(a[:keep], b[:keep], equal_nan=True)
              and np.array_equal(mine.equity.to_numpy(dtype=float), alone.equity.to_numpy(dtype=float),
                                 equal_nan=True))
        got, want = mine.trades, alone.trades
        if ok and gone and alone.open_trade is not None:
            last, o = got.iloc[-1], alone.open_trade
            ok = (mine.open_trade is None and last["reason"] == "close" and last["exit_bar"] == len(sub) - 1
                  and last["exit_price"] == sub["close"].iloc[-1] and last["entry_bar"] == o["entry_bar"]
                  and last["side"] == o["side"] and last["qty"] == o["qty"] and last["entry_price"] == o["entry_price"])
            got = got.iloc[:-1].reset_index(drop=True)
            out["closed"] += 1
            out["two_exits"] += int(mine.bars["exit2_reason"].iloc[-1] == 5.0)
        elif ok and (mine.open_trade is None) != (alone.open_trade is None):
            ok = False
        # an empty trade table has no time columns: two empty ones are the same list
        if not (ok and ((len(got) == 0 and len(want) == 0) or got.equals(want))):
            out["bad"].append(name)
    return out


# =============================================================================
# Report
# =============================================================================
def fmt_account(a: dict) -> str:
    return (f"Sharpe {a['sharpe']:+.2f} (95% CI {a['sharpe_lo']:+.2f} to {a['sharpe_hi']:+.2f}) | return "
            f"{a['return_pct']:+.1f}% ({a['cagr']:+.1f}%/yr) | max DD {a['max_drawdown_pct']:.1f}% | "
            f"{a['trades']:,} trades | halves {a['halves'][0]:+.2f} / {a['halves'][1]:+.2f}")


def fmt_exposure(a: dict) -> str:
    return (f"exposure: average {a['exposure']:.1f}% of equity (max {a['max_exposure']:.1f}%); "
            f"return on capital deployed {a['rodc']:+.1f}%/yr")


def fmt_coins(c: pd.DataFrame, total: int) -> list:
    traded = c[c["entries"] > 0]
    ok = healthy(traded)
    s, r = dist(ok["sharpe"]), dist(traded["ret"])
    out = [f"coins that traded: {len(traded)} of {total}"]
    ruined = traded[traded["ruined"]]
    if len(ruined):
        below = traded[traded["final"] < 0]
        worst = traded["final"].idxmin()
        out.append(f"sleeves ruined (equity reached zero or below at some bar): {len(ruined)}; below zero at the end: "
                   f"{len(below)}, the worst {worst} at ${traded.loc[worst, 'final']:+,.0f}")
    over = f" over the {len(ok)} sleeves never ruined" if len(ruined) else ""
    out += [f"per-coin Sharpe{over}:  median {s['median']:+.2f} (quartiles {s['q1']:+.2f} to {s['q3']:+.2f}), "
            f"{s['pos']:.0f}% positive",
            f"per-coin return:  median {r['median']:+.1f}% (quartiles {r['q1']:+.1f}% to {r['q3']:+.1f}%), "
            f"{r['pos']:.0f}% positive" + ("; every coin that traded, ruined ones at their true loss" if len(ruined)
                                           else "")]
    return out


def fmt_trade(t: dict) -> str:
    side = "long" if t["side"] > 0 else "short"
    return (f"{t['instrument']} {side} {t['entry_time']:%Y-%m-%d} to {t['exit_time']:%Y-%m-%d} ({t['reason']}) "
            f"${t['pnl']:+,.0f}")


def fmt_pnl_detail(summ: dict) -> list:
    """The account's P&L, its closed trades by side, the largest single trades, and the account without its
    shorts closed at a delisting (when it had any)."""
    a, sides, (win, lose) = summ["account"], summ["sides"], summ["biggest"]
    d, nd = summ["delist"], summ["no_delist_shorts"]
    pnl = a["return_pct"] / 100 * summ["res"].capital
    out = [f"account P&L ${pnl:+,.0f}; closed trades by side: {sides[1][0]:,} long ${sides[1][1]:+,.0f}, "
           f"{sides[-1][0]:,} short ${sides[-1][1]:+,.0f}"]
    if win:
        out.append("largest winning trades: " + "; ".join(fmt_trade(t) for t in win))
    if lose:
        out.append("largest losing trades: " + "; ".join(fmt_trade(t) for t in lose))
    n_short = d["n"] - d["long"]
    if n_short:
        share = f", {d['pnl_short'] / pnl * 100:.0f}% of the account's P&L" if pnl > 0 else ""
        out.append(f"positions open at a delisting by side: {d['long']} long ${d['pnl_long']:+,.0f}, {n_short} short "
                   f"${d['pnl_short']:+,.0f}{share}; without those shorts' P&L the account returns "
                   f"{nd['return_pct']:+.1f}% ({nd['cagr']:+.1f}%/yr)")
    return out


def fmt_delist(d: dict) -> str:
    if not d["n"]:
        return "positions open at a delisting: none"
    return (f"positions open at a delisting: {d['n']} ({d['long']} long), closed at the last close; P&L "
            f"${d['pnl']:+,.0f} in all, {d['mean_pct']:+.1f}% of a sleeve on average, worst {d['worst_pct']:+.1f}%, "
            f"{d['losers']} losers")


class Tee(io.TextIOBase):
    """Print to the terminal and keep a copy for results.txt."""

    def __init__(self, stream):
        self.stream, self.buf = stream, io.StringIO()

    def write(self, s):
        self.stream.write(s)
        self.buf.write(s)
        return len(s)

    def flush(self):
        self.stream.flush()


def run_universe(long: pd.DataFrame, label: str, *, control: bool = True, runs: int = RUNS, say=print) -> dict:
    """Every strategy, its cost variants and buy-and-hold on one universe. Returns the numbers."""
    names = instruments(long)
    n = len(names)
    last = long.index.get_level_values(0).max()
    ends = pd.Series(long.index.get_level_values(0), index=long.index.get_level_values(1)).groupby(level=0).max()
    say(f"\n{label}")
    say(f"   {n} instruments ({int((ends < last).sum())} delist), {len(long):,} coin-days; sleeves={n}, "
        f"capital ${SLEEVE * n:,.0f} (${SLEEVE:,.0f} a coin)")
    out = {"n": n, "strategies": {}}
    for key, spec in STRATEGIES.items():
        say(f"   {spec['title']}")
        out["strategies"][key] = {}
        for comm in spec["costs"]:
            strat = spec["build"](n, comm)
            res, msgs, engine, secs = backtest(strat, long)
            summ = summarize(res, long)
            summ["res"], summ["engine"], summ["seconds"] = res, engine, secs
            out["strategies"][key][comm] = summ
            cost = spec["audit"] if comm == spec["costs"][0] else f"Binance taker fee, {comm:.1f}% per side"
            a = summ["account"]
            say(f"      costs: {cost}  [{engine} engine, {secs:.0f} s]")
            say(f"         account: {fmt_account(a)}")
            say(f"         {fmt_exposure(a)}")
            for line in fmt_coins(summ["coins"], n):
                say(f"         {line}")
            say(f"         {fmt_delist(summ['delist'])}")
            for line in fmt_pnl_detail(summ):
                say(f"         {line}")
            out.setdefault("warnings", set()).update(msgs)
        if control:
            comm = spec["costs"][0]
            t0 = time.time()
            ctl = random_entry_control(spec["build"](n, comm), long, runs=runs, seed=SEED, start=MIN_HISTORY,
                                       periods=PERIODS, freq=FREQ)
            out["strategies"][key]["control"] = ctl
            say(f"      random-entry control, {spec['audit']} ({runs} runs, {ctl['entries']:,} entries each, same "
                f"number and sides per coin, at random bars): Sharpe median {ctl['median']:+.2f}, middle 90% "
                f"{ctl['p5']:+.2f} to {ctl['p95']:+.2f}; the strategy beats {ctl['percentile']:.0f}% of them "
                f"[{time.time() - t0:.0f} s]")
    say("   BENCHMARKS")
    bh, msgs, engine, secs = backtest(buy_and_hold_panel(n), long)
    out.setdefault("warnings", set()).update(msgs)
    summ = summarize(bh, long)
    summ["res"] = bh
    out["buy_and_hold"] = summ
    say(f"      buy-and-hold of each coin in its own sleeve (bought the first day it is liquid, "
        f"{BINANCE_FEE_PCT:.1f}% per side)")
    say(f"         account: {fmt_account(summ['account'])}")
    say(f"         {fmt_exposure(summ['account'])}")
    for line in fmt_coins(summ["coins"], n):
        say(f"         {line}")
    say(f"         {fmt_delist(summ['delist'])}")
    if BTC in names:
        b = btc_buy_and_hold(long)
        out["btc"] = b
        say(f"      buy-and-hold BTC: Sharpe {b['sharpe']:+.2f} (95% CI {b['sharpe_lo']:+.2f} to {b['sharpe_hi']:+.2f}) "
            f"| return {b['return_pct']:+.0f}% | max DD {b['max_drawdown_pct']:.0f}% | halves {b['halves'][0]:+.2f} / "
            f"{b['halves'][1]:+.2f}")
    w = sorted(out["warnings"])
    say("   Weir runtime warnings on this universe: " + ("; ".join(m[:160] + "..." for m in w) if w else
                                                         "none (W0901, the survivor-only warning, is quiet)"))
    return out


SURVIVOR_ROWS = [("account Sharpe", lambda s: s["account"]["sharpe"], "{:+.2f}"),
                 ("account return %/yr", lambda s: s["account"]["cagr"], "{:+.1f}"),
                 ("account max DD %", lambda s: s["account"]["max_drawdown_pct"], "{:.1f}"),
                 ("return on deployed %/yr", lambda s: s["account"]["rodc"], "{:+.1f}"),
                 ("median coin Sharpe", lambda s: dist(healthy(s["coins"])["sharpe"])["median"], "{:+.2f}"),
                 ("coins with Sharpe > 0 %", lambda s: dist(healthy(s["coins"])["sharpe"])["pos"], "{:.0f}"),
                 ("sleeves ruined", lambda s: float(s["coins"]["ruined"].sum()), "{:.0f}"),
                 ("median coin return %", lambda s: dist(s["coins"].loc[s["coins"]["entries"] > 0, "ret"])["median"],
                  "{:+.1f}")]


def survivorship(full: dict, surv: dict, say=print) -> None:
    say("\nSURVIVORSHIP BIAS: full universe -> survivors only (each strategy at its published costs)")
    blocks = [(STRATEGIES[k]["short"], full["strategies"][k][STRATEGIES[k]["costs"][0]],
               surv["strategies"][k][STRATEGIES[k]["costs"][0]]) for k in STRATEGIES]
    blocks.append(("BUY-AND-HOLD EACH COIN", full["buy_and_hold"], surv["buy_and_hold"]))
    for title, a, b in blocks:
        say(f"   {title}")
        for name, get, f in SURVIVOR_ROWS:
            x, y = get(a), get(b)
            say(f"      {name:<26} {f.format(x):>8} -> {f.format(y):>8}   ({y - x:+.2f})")


def checks(long: pd.DataFrame, full: dict, say=print) -> None:
    say("\nWEIR CHECKS")
    n = full["n"]
    for key, spec in STRATEGIES.items():
        comm = spec["costs"][0]
        ok = btc_sleeve_matches(spec["build"], comm, long, full["strategies"][key][comm]["res"])
        say(f"   {spec['short']}: the panel's BTC sleeve == the strategy alone on BTC's daily bars with capital / n = "
            f"${SLEEVE:,.0f}, bit for bit: {ok}")
    for key in REVERSING:
        spec = STRATEGIES[key]
        t0 = time.time()
        m = sleeves_match_per_coin(spec["build"], long, full["strategies"][key][0.0]["res"])
        bad = f"; differ: {', '.join(m['bad'][:10])}" if m["bad"] else ""
        say(f"   {spec['short']}, no costs (design 0016, §7): each of the {m['coins']} sleeves == the strategy alone on "
            f"its coin with ${SLEEVE:,.0f}, bit for bit, equity included: {not m['bad']}{bad}. The one difference: "
            f"{m['closed']} trades still open at a delisting in the per-coin runs are closed `close` trades on the "
            f"panel, {m['two_exits']} of them on a bar that also reversed (two exits in one bar) "
            f"[{time.time() - t0:.0f} s]")
    for key in ("ut", "ut_rev"):
        spec = STRATEGIES[key]
        auto = full["strategies"][key][0.0]
        if auto["engine"] != "rust":
            say(f"   {spec['short']} panel on engine=\"python\" == engine=\"auto\": not checked, engine=\"auto\" ran "
                f"it on Python (two exits per bar run on Rust once LUC-55 lands)")
            continue
        t0 = time.time()
        py, _, _, _ = backtest(spec["build"](n, 0.0), long, engine="python")
        ok = same_bits(py, auto["res"])
        say(f"   {spec['short']} panel on engine=\"python\" == engine=\"auto\" (Rust), every broker and account "
            f"column of every row, bit for bit: {ok} [python engine {time.time() - t0:.0f} s]")


def reversing_vs_long_only(full: dict, say=print) -> None:
    say("\nC. REVERSING (as published) vs LONG-ONLY (spot), no costs")
    for rev, lo in REVERSING.items():
        a, b = full["strategies"][rev][0.0], full["strategies"][lo][0.0]
        both = healthy(a["coins"]).join(healthy(b["coins"]), rsuffix="_lo", how="inner").dropna(
            subset=["sharpe", "sharpe_lo"])
        say(f"   {STRATEGIES[rev]['short'].split(',')[0]}")
        say(f"      account Sharpe {a['account']['sharpe']:+.2f} (reversing) vs {b['account']['sharpe']:+.2f} "
            f"(long-only); return {a['account']['cagr']:+.1f}%/yr vs {b['account']['cagr']:+.1f}%/yr; sleeves "
            f"ruined {int(a['coins']['ruined'].sum())} vs {int(b['coins']['ruined'].sum())}; positions open at a delisting {a['delist']['n']} "
            f"({a['delist']['n'] - a['delist']['long']} short) vs {b['delist']['n']}")
        if len(both):
            say(f"      on the {len(both)} coins both traded with a sleeve never ruined: median coin Sharpe {both['sharpe'].median():+.2f} "
                f"(reversing) vs {both['sharpe_lo'].median():+.2f} (long-only); reversing higher on "
                f"{(both['sharpe'] > both['sharpe_lo']).mean() * 100:.0f}% of them")
        if BTC in a["coins"].index:
            def btc(c):
                row = c.loc[BTC]
                sr = "ruined" if row["ruined"] else f"Sharpe {row['sharpe']:+.2f}"
                return f"{sr}, return {row['ret']:+.0f}%"
            say(f"      BTC sleeve: reversing {btc(a['coins'])}; long-only {btc(b['coins'])}")


def main() -> None:
    tee = Tee(sys.stdout)
    say = lambda s="": print(s, file=tee, flush=True)  # noqa: E731
    t0 = time.time()
    meta = json.load(open(os.path.join(momentum_data.DATA, "meta.json")))
    long = add_atr_levels(load_panel())
    say("THE TRADINGVIEW STRATEGIES ON EVERY BINANCE COIN, DELISTED COINS INCLUDED")
    say(f"   data: the momentum study's Binance archive panel, downloaded {meta['downloaded']}, {meta['first_month']} "
        f"to {meta['last_month']}; {meta['instruments']} instruments ({meta['delisted']} delisted)")
    say(f"   daily bars (the audit used 15m BTC); liquid = 30-day mean quote volume > ${MIN_QUOTE_VOLUME / 1e6:.0f}M and "
        f">= {MIN_HISTORY} days of history; entries only while liquid, exits always; a delisting closes at the last "
        f"close; Sharpe annualised from daily equity (365 days), Lo (2002) 95% interval")
    full = run_universe(long, "A. FULL UNIVERSE (survivorship-free)", say=say)
    surv_long = survivors_only(long)
    surv = run_universe(surv_long, "B. SURVIVORS ONLY (coins still trading at the end: the biased universe)",
                        control=False, say=say)
    reversing_vs_long_only(full, say=say)
    survivorship(full, surv, say=say)
    checks(long, full, say=say)
    say(f"\n(total run time {(time.time() - t0) / 60:.0f} min)")
    with open(os.path.join(HERE, "results.txt"), "w", encoding="utf-8") as f:
        f.write(tee.buf.getvalue())


if __name__ == "__main__":
    main()
