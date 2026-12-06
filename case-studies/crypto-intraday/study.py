"""ATR Trend and UT Bot on 15-minute bars of the largest Binance coins, chosen month by month.

    python ../crypto-momentum/fetch_data.py   # the daily panel of every USDT pair (the ranking's input)
    python fetch_data.py                      # membership, and the 15-minute bars of every member
    python study.py                           # prints the report and writes results.txt

Case study 3 (../crypto-universe) ran the audited TradingView strategies on
daily bars of every Binance coin. The audit (../tradingview-strategies) ran
ATR Trend and UT Bot on 15-minute BTC bars. This runs them the audited way,
on 15-minute bars, on the largest coins:

- **The universe** each calendar month is the 20 USDT pairs with the highest
  quote volume over the previous month (fetch_data.py), from the daily panel
  that includes delisted coins. It is an input column, `member`, so the
  signal can't see the future. A coin may be entered only while it is a
  member; exits always run.
- **Sleeves.** `@strategy(sleeves=n)`, n = every coin that was ever a member,
  with `capital = n * $10,000`, so each sleeve is the scripts' own $10,000
  account. Most sleeves are idle (cash) at any time.
- **Groups.** Weir lays a panel out on a dense timestamps x instruments
  grid (240,000 x 208 here, 15% filled), which needs about 12 GB per
  backtest. So each backtest runs in 4 groups of coins, each with all
  `sleeves=n` (so every sleeve is the same $10,000 broker), and the account
  is rebuilt as the sum of every sleeve (`Account`). Sleeves never interact,
  so this is the same backtest: the tests check it against one panel run.
- **Gaps.** A coin's bars cover its membership episodes, each with 60 days
  of warm-up and a one-month tail. Where the data stops and starts again
  months later, `seg_exit` closes any position at the market first, so none
  is carried across a gap. A coin whose data ends for good before the
  panel's last bar (a delisting, or the end of its last tail) is closed at
  its last close.

The strategies, with the audit's published settings, on 15-minute bars:

1. **ATR Trend + MA** (lahonglam): long and short, 10% of equity per trade,
   stop and target at the 70th percentiles of past trends' excursions, the
   script's 0.04% commission. Its 2-point slippage is in BTC price units and
   is left out, as in case study 3.
2. **UT Bot** (QuantNomad), 100% of equity, no costs as published. On the
   panel it runs long-only (a buy goes long, a sell goes flat), because Weir
   refuses reversals with sleeves (W0405); the reversing original runs one
   coin at a time.

Both are also run with Binance's 0.1% spot taker fee per side, and without
costs, to measure the cost drag.

Like strategies.py, whose signals this file imports and whose order rules it
restates, this file is MPL-2.0 (https://mozilla.org/MPL/2.0/).
"""

from __future__ import annotations

import gc
import importlib.util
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
CS = os.path.join(HERE, "..")
for p in (os.path.join(CS, "tradingview-strategies"), os.path.join(CS, "..", "python")):
    if p not in sys.path:
        sys.path.insert(0, p)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _load(name: str, path: str):
    """Import a module by path: the case studies share file names (study.py, fetch_data.py)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cu = _load("crypto_universe_study", os.path.join(CS, "crypto-universe", "study.py"))   # case study 3
intraday = _load("crypto_intraday_fetch_data", os.path.join(HERE, "fetch_data.py"))

import strategies as tv  # noqa: E402
from strategies import atr_trend  # noqa: E402
from ut_bot import ut_bot  # noqa: E402
from weir import Costs, Orders, Price, Ratio, from_entry, lag, percent_of_equity, strategy, where  # noqa: E402
from weir.research import stats  # noqa: E402

# --- Parameters (all documented in the README) ---------------------------------------------------------------
SLEEVE = cu.SLEEVE          # each coin's sleeve: the scripts' own $10,000 account
BINANCE_FEE_PCT = 0.1       # Binance spot taker fee, per side
RUNS = 300                  # random-entry control runs per strategy (each is a full panel backtest)
SEED = 50
PERIODS, FREQ = 365, "D"    # Sharpe from daily equity, 365 days a year, as in case studies 1 and 3
BARS_PER_YEAR = 365 * 96    # 15-minute bars
BTC = "BTCUSDT"
GROUPS = 4                  # the panel runs in 4 groups of coins, each with every sleeve (memory: see Split)
WORKERS = 2             # random-entry control in two forked processes (peak ~15 GB with the account; ~35 min per 300 runs)
# The audit's BTC run: Binance BTCUSDT 15m, December 2024 to October 2026 (../tradingview-strategies/results.txt)
AUDIT_WINDOW = ("2024-12-01", "2026-11-01")
AUDIT = {"atr": {"sharpe": -1.41, "return_pct": -7.4, "trades": 257},
         "ut": {"sharpe": -1.02, "return_pct": -61.8, "trades": 8926}}
# Case study 3's account at the published costs, on daily bars of every coin (../crypto-universe/results.txt)
DAILY = {"atr": {"sharpe": 0.18, "cagr": 0.1, "rodc": 8.4, "exposure": 1.3},
         "ut": {"sharpe": 0.40, "cagr": 6.3, "rodc": 23.7, "exposure": 19.2}}


def _account(n):
    """`sleeves=n` with a $10,000 sleeve each; n=None is the single-instrument strategy with $10,000."""
    return {"capital": SLEEVE * (n or 1), "sleeves": n}


# =============================================================================
# The strategies. `n` = sleeves (None: one instrument, no sleeves)
# =============================================================================
def atr_trend_panel(n, comm_pct=0.04):
    """ATR Trend + MA as published (strategies.atr_trend_strategy), entries only while a member."""
    @strategy(size=percent_of_equity(10), costs=Costs(commission_pct=comm_pct), **_account(n))
    def atr_trend_15m(open: Price, high: Price, low: Price, close: Price, member: Ratio, seg_exit: Ratio,
                      tp_pct: Ratio, sl_pct: Ratio) -> Orders:
        trend = atr_trend(high, low, close)
        flip = (trend != lag(trend, 1)) & (abs(trend) == 1.0)
        return Orders(entry=where(flip & (member > 0.5), trend, 0.0), exit=seg_exit > 0.5,
                      when_in_position="ignore", stop=from_entry(-sl_pct / 100.0), target=from_entry(tp_pct / 100.0))

    return atr_trend_15m


def ut_bot_panel(n, comm_pct=0.0):
    """UT Bot, long-only: a buy goes long at the next open, a sell goes flat. 100% of the sleeve's equity."""
    @strategy(size=percent_of_equity(100), costs=Costs(commission_pct=comm_pct), **_account(n))
    def ut_bot_15m(open: Price, high: Price, low: Price, close: Price, member: Ratio, seg_exit: Ratio) -> Orders:
        sig = ut_bot(high, low, close)
        return Orders(entry=where((sig > 0.0) & (member > 0.5), 1.0, 0.0), exit=(sig < 0.0) | (seg_exit > 0.5))

    return ut_bot_15m


def ut_bot_original(comm_pct=0.0):
    """UT Bot as published, one coin at a time: an opposite signal reverses. Outside membership a signal only
    closes the position (exits always run; the signals alternate, so a signal then is always an exit)."""
    @strategy(size=percent_of_equity(100), costs=Costs(commission_pct=comm_pct), capital=SLEEVE)
    def ut_bot_reversing_15m(open: Price, high: Price, low: Price, close: Price, member: Ratio,
                             seg_exit: Ratio) -> Orders:
        sig = ut_bot(high, low, close)
        ok = member > 0.5
        return Orders(entry=where(ok, sig, 0.0), exit=((sig != 0.0) & ~ok) | (seg_exit > 0.5),
                      when_in_position="reverse")

    return ut_bot_reversing_15m


STRATEGIES = {
    "atr": {"title": "ATR TREND + MA (long and short, as published; 10% of the sleeve per trade)",
            "short": "ATR Trend + MA", "build": atr_trend_panel, "costs": (0.04, BINANCE_FEE_PCT, 0.0),
            "audit": "the script's 0.04% commission"},
    "ut": {"title": "UT BOT, long-only spot version (100% of the sleeve per trade)",
           "short": "UT Bot", "build": ut_bot_panel, "costs": (0.0, BINANCE_FEE_PCT),
           "audit": "no costs, as published"},
}


def cost_label(spec, comm):
    if comm == spec["costs"][0]:
        return spec["audit"]
    return f"Binance taker fee, {comm:.1f}% per side" if comm else "no costs"


# =============================================================================
# Data
# =============================================================================
def load_panel(data_dir: str | None = None) -> pd.DataFrame:
    """fetch_data.py's 15-minute panel: one row per (bar open time, instrument)."""
    long = pd.read_pickle(os.path.join(data_dir or intraday.DATA, "panel_15m.pkl"))
    return long[["open", "high", "low", "close", "volume", "quote_volume", "member", "seg_exit"]]


def member_years(long: pd.DataFrame) -> pd.Series:
    """Years each instrument was a member: member bars / bars in a year."""
    return long["member"].groupby(level="instrument").sum() / BARS_PER_YEAR


# =============================================================================
# Running a panel in groups of coins
# =============================================================================
class Split:
    """The panel cut into `groups` groups of coins (every `groups`-th name), with the whole panel's delisting
    flags: an instrument's last row, if it comes before the panel's last bar. Given explicitly, because a group's
    own last bar can come before the panel's."""

    def __init__(self, long: pd.DataFrame, groups: int = GROUPS):
        self.long = long
        inst = long.index.get_level_values("instrument")
        t = long.index.get_level_values(0)
        last = pd.Series(t, index=inst).groupby(level=0).max().reindex(inst).to_numpy()
        self.delist = ((t.to_numpy() == last) & (last < t.max())).astype(float)
        names = sorted(inst.unique())
        self.groups = [names[k::groups] for k in range(groups)]
        self.pos = [np.flatnonzero(inst.isin(g)) for g in self.groups]

    def frame(self, k: int, delist_input: str, extra: dict | None = None) -> pd.DataFrame:
        cols = {delist_input: self.delist[self.pos[k]]}
        cols.update({name: v[self.pos[k]] for name, v in (extra or {}).items()})
        return self.long.iloc[self.pos[k]].assign(**cols)


def combine_equity(parts: list, capital: float) -> pd.Series:
    """The account from the groups' accounts: each group's account counts the other groups' sleeves as cash,
    so the account is the sum of the groups' accounts less that cash, (groups - 1) x capital."""
    idx = parts[0].index
    for e in parts[1:]:
        idx = idx.union(e.index)
    total = sum(e.reindex(idx).ffill().fillna(capital) for e in parts)
    return (total - (len(parts) - 1) * capital).rename("equity")


class Account:
    """What the report reads from a PanelResult, for a panel run in groups: every sleeve's bars (in the long
    frame's row order) and trades, `res[name]`, and the account rebuilt from all the sleeves."""

    def __init__(self, parts: list, strat):
        self.parts, self.strategy = parts, strat
        self.sleeve, self.capital = strat.sleeve, strat.capital
        acct = ["account_equity", "account_cash"]
        self.bars = pd.concat([p.bars.drop(columns=acct) for p in parts]).sort_index()
        traded = [p.trades for p in parts if len(p.trades)]
        self.trades = (pd.concat(traded, ignore_index=True).sort_values(["entry_time", "instrument"], kind="stable")
                       .reset_index(drop=True) if traded else parts[0].trades)
        self.open_trades = {k: v for p in parts for k, v in p.open_trades.items()}
        self.equity = combine_equity([p.equity for p in parts], self.capital)
        self.instruments = sorted(i for p in parts for i in p.instruments)

    def __getitem__(self, name):
        for p in self.parts:
            if name in p.instruments:
                return p[name]
        raise KeyError(name)

    def stats(self, periods=PERIODS, freq=FREQ) -> dict:
        return stats(self.equity, self.trades["pnl"].to_numpy(dtype=float), self.capital, periods=periods, freq=freq)


def run(strat, split: Split, engine: str = "auto", extra: dict | None = None, equity_only: bool = False):
    """The strategy over every group. Returns an Account, or with equity_only just the account's equity.
    Weir's runtime warnings are collected in `run.warnings` (W0901 can fire on a group that has no delisting)."""
    parts, eqs = [], []
    for k in range(len(split.groups)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = strat.backtest(split.frame(k, strat.DELIST_INPUT, extra), engine=engine)
        run.warnings.update(str(w.message) for w in caught if str(w.message)[:1] == "W")
        if equity_only:
            eqs.append(r.equity)
            del r
        else:
            parts.append(r)
    return combine_equity(eqs, strat.capital) if equity_only else Account(parts, strat)


run.warnings = set()


# =============================================================================
# The random-entry control, on the groups
# =============================================================================
def control_plan(res: Account, long: pd.DataFrame) -> list:
    """Per coin: (rows of the long frame where a random entry may go, the sides of its real entries). As
    weir.research.random_entry_control does on a panel, each coin gets as many entries as it really had, with
    the same sides, at random bars of its own, never its last; here also only in its member months, where the
    strategy itself may enter."""
    assert res.bars.index.equals(long.index)
    filled = res.bars["entry_price"].notna().to_numpy()
    pos = res.bars["position"].to_numpy()
    member = long["member"].to_numpy() > 0.5
    plan = []
    for _, rows in long.groupby(level="instrument", sort=True).indices.items():
        own = rows[filled[rows]]
        if len(own):
            room = rows[:-1][member[rows[:-1]]]
            plan.append((room, np.sign(pos[own])))
    return plan


_CTL: dict = {}


def _control_run(k: int) -> float:
    c = _CTL
    rng = np.random.default_rng([c["seed"], k])
    entry = np.zeros(len(c["split"].long))
    for room, sides in c["plan"]:
        entry[rng.choice(room, size=len(sides), replace=False)] = rng.permutation(sides)
    eq = run(c["probe"], c["split"], extra={c["probe"].ENTRY_INPUT: entry}, equity_only=True)
    return stats(eq, [], c["probe"].capital, periods=PERIODS, freq=FREQ)["sharpe"]


def random_entry_control(strat, split: Split, plan: list, own_sharpe: float, runs: int = RUNS, seed: int = SEED,
                         workers: int = WORKERS) -> dict:
    """The strategy's exits, sizing and costs with random entries (`strat.with_entries()`), `runs` times; the
    account's Sharpe of each run against the strategy's. Runs are spread over `workers` forked processes, or run
    serially where the platform can't fork (Windows); each run seeds its own generator, so the result is the same."""
    _CTL.update(probe=strat.with_entries(), split=split, plan=plan, seed=seed)
    if workers > 1 and "fork" in mp.get_all_start_methods():
        with mp.get_context("fork").Pool(workers) as pool:
            sharpes = np.array(pool.map(_control_run, range(runs), chunksize=1))
    else:
        sharpes = np.array([_control_run(k) for k in range(runs)])
    _CTL.clear()
    ok = sharpes[~np.isnan(sharpes)]
    return {"sharpe": own_sharpe, "runs": sharpes, "entries": int(sum(len(s) for _, s in plan)),
            "percentile": float((ok < own_sharpe).mean() * 100), "median": float(np.median(ok)),
            "p5": float(np.percentile(ok, 5)), "p95": float(np.percentile(ok, 95))}


# =============================================================================
# Measuring
# =============================================================================
def trade_counts(res, long) -> dict:
    """Trades per coin per year of membership (entries happen only in member months)."""
    yrs = member_years(long)
    per = res.trades.groupby("instrument").size().reindex(yrs.index, fill_value=0) if len(res.trades) else yrs * 0
    rate = (per / yrs).replace([np.inf, -np.inf], np.nan)
    return {"trades": int(per.sum()), "per_member_year": float(per.sum() / yrs.sum()),
            "median_coin": float(rate.median()), "max_coin": float(rate.max()), "rate": rate}


def ends(res, long, coins: pd.DataFrame) -> dict:
    """Positions closed at an instrument's last bar ('close'), split into real delistings (the coin's daily
    data ends there too) and the end of its last tail (the data simply stops)."""
    t = res.trades
    d = t[t["reason"] == "close"] if len(t) else t
    dead = set(coins.index[coins["delisted"]])
    real = d[d["instrument"].isin(dead)] if len(d) else d
    return {"delist": len(real), "delist_pnl": float(real["pnl"].sum()) if len(real) else 0.0,
            "data_end": len(d) - len(real), "data_end_pnl": float(d["pnl"].sum() - (real["pnl"].sum() if len(real) else 0.0))
            if len(d) else 0.0}


def summarize(res, long, coins) -> dict:
    tab = cu.coin_table(res)
    tc = trade_counts(res, long)
    tab["trades_per_member_year"] = tc["rate"].reindex(tab.index)
    dead = coins.index[coins["delisted"]]
    later_dead = tab.loc[tab.index.isin(dead)]
    return {"account": cu.account(res, long, BARS_PER_YEAR), "coins": tab, "trades": tc, "ends": ends(res, long, coins),
            "dead_pnl": float(later_dead["ret"].sum() / 100 * res.sleeve), "dead_n": int((later_dead["entries"] > 0).sum())}


def btc_buy_and_hold(long) -> dict:
    """BTC held from the panel's first bar to its last, on the same 15-minute grid."""
    btc = long.xs(BTC, level="instrument")["close"]
    s = stats(btc / btc.iloc[0] * SLEEVE, [], SLEEVE, periods=PERIODS, freq=FREQ)
    years = (btc.index[-1] - btc.index[0]).days / 365.25
    s["cagr"] = ((btc.iloc[-1] / btc.iloc[0]) ** (1 / years) - 1) * 100
    s["start"], s["end"] = btc.index[0], btc.index[-1]
    return s


def originals_per_coin(long, comm_pct=0.0) -> pd.DataFrame:
    """The reversing UT Bot on each coin alone, $10,000 each."""
    strat = ut_bot_original(comm_pct)
    yrs = member_years(long)
    rows = []
    for name, pos in long.groupby(level="instrument", sort=False).indices.items():
        r = strat.backtest(long.iloc[pos].droplevel("instrument"))
        entries = int(r.bars["entry_price"].notna().sum())
        eq = r.equity.dropna()
        rows.append({"instrument": name, "entries": entries, "trades": len(r.trades),
                     "sharpe": r.stats(periods=PERIODS, freq=FREQ)["sharpe"] if entries else math.nan,
                     "ret": (eq.iloc[-1] / SLEEVE - 1) * 100 if len(eq) else math.nan,
                     "trades_per_member_year": len(r.trades) / yrs[name] if yrs[name] > 0 else math.nan})
    return pd.DataFrame(rows).set_index("instrument")


def audit_btc(long) -> dict:
    """The audit's BTC-only runs, on this panel's BTC bars over the audit's window, through the audit's own code
    (strategies.py): ATR Trend with its 0.04% commission and 2-point slippage, UT Bot reversing without costs."""
    btc = long.xs(BTC, level="instrument")
    btc = btc[(btc.index >= pd.Timestamp(AUDIT_WINDOW[0], tz="UTC")) & (btc.index < pd.Timestamp(AUDIT_WINDOW[1], tz="UTC"))]
    btc = btc[["open", "high", "low", "close", "volume"]]
    out = {}
    for key, run in (("atr", tv.run_atr_trend), ("ut", tv.run_ut_bot)):
        eq, pnl, cap = run(btc)
        out[key] = stats(eq, pnl, cap, periods=PERIODS, freq=FREQ)
    out["bars"], out["start"], out["end"] = len(btc), btc.index[0], btc.index[-1]
    return out


# =============================================================================
# Report
# =============================================================================
def fmt_trades(tc: dict) -> str:
    return (f"trades: {tc['trades']:,}; {tc['per_member_year']:,.0f} per coin per year of membership "
            f"(median coin {tc['median_coin']:,.0f}, most {tc['max_coin']:,.0f})")


def fmt_ends(e: dict) -> str:
    return (f"closed at a coin's last bar: {e['delist']} at a delisting (P&L ${e['delist_pnl']:+,.0f}), "
            f"{e['data_end']} at the end of a coin's data (P&L ${e['data_end_pnl']:+,.0f})")


def describe_universe(long, coins, mem, meta, say) -> None:
    n = len(coins)
    say(f"   {meta['member_months']} months ({meta['first_member_month']} to {meta['last_month']}), top {meta['top_n']} "
        f"by the previous month's quote volume: {n} distinct coins were ever members")
    say(f"   15-minute panel: {len(long):,} bars; {meta['files']:,} monthly files ({meta['zip_mb']:,.0f} MB zipped), "
        f"downloaded in {meta['download_minutes']:.0f} min")
    always = coins.index[coins["member_months"] == meta["member_months"]]
    say(f"   members every month: {', '.join(i.replace('USDT', '') for i in always)}")
    say(f"   member months per coin: median {coins['member_months'].median():.0f}, "
        f"{int((coins['member_months'] == 1).sum())} coins were members for one month only")
    dead = coins[coins["delisted"]].sort_values("daily_last")
    say(f"   later delisted (their Binance USDT pair stopped trading before the archive's last month): {len(dead)}")
    for inst, c in dead.iterrows():
        say(f"      {inst:<14} member {c['member_months']:>2} months ({c['first_member']} to {c['last_member']}), "
            f"last traded {c['daily_last']}")


def per_coin_table(full, coins, origs, say) -> None:
    say("\nC. PER COIN, at the published costs (Sharpe and return over the coin's bars in the panel; trades per "
        "year of membership)")
    a, u = full["atr"][STRATEGIES["atr"]["costs"][0]]["coins"], full["ut"][0.0]["coins"]
    say(f"   {'coin':<14}{'member':>7}  {'ATR Trend':^28}  {'UT Bot long-only':^28}  {'UT Bot reversing':^28}")
    say(f"   {'':<14}{'months':>7}  {'Sharpe':>8}{'return':>10}{'tr/yr':>10}  {'Sharpe':>8}{'return':>10}{'tr/yr':>10}"
        f"  {'Sharpe':>8}{'return':>10}{'tr/yr':>10}")
    for inst in coins.sort_values("member_months", ascending=False).index:
        cells = []
        for t in (a, u, origs):
            r = t.loc[inst] if inst in t.index else None
            cells.append("{:>8}{:>10}{:>10}".format(
                "" if r is None or math.isnan(r["sharpe"]) else f"{r['sharpe']:+.2f}",
                "" if r is None or math.isnan(r["ret"]) else f"{r['ret']:+.1f}%",
                "" if r is None or math.isnan(r["trades_per_member_year"]) else f"{r['trades_per_member_year']:.0f}"))
        flag = " (delisted)" if coins.loc[inst, "delisted"] else ""
        say(f"   {inst:<14}{coins.loc[inst, 'member_months']:>7}  {cells[0]}  {cells[1]}  {cells[2]}{flag}")


def main() -> None:
    tee = cu.Tee(sys.stdout)
    say = lambda s="": print(s, file=tee, flush=True)  # noqa: E731
    t0 = time.time()
    meta = json.load(open(os.path.join(intraday.DATA, "meta.json")))
    coins = pd.read_csv(os.path.join(intraday.DATA, "coins.csv")).set_index("instrument")
    mem = pd.read_csv(os.path.join(intraday.DATA, "membership.csv"))
    long = load_panel()
    t1 = time.time()
    long = cu.add_atr_levels(long)
    atr_secs = time.time() - t1
    n = len(coins)
    say("ATR TREND AND UT BOT ON 15-MINUTE BARS OF THE 20 LARGEST BINANCE COINS, CHOSEN MONTH BY MONTH")
    say(f"   data: Binance archive, daily panel downloaded {meta['daily_panel_downloaded']} (for the ranking), "
        f"15-minute klines of every member")
    describe_universe(long, coins, mem, meta, say)
    say(f"   entries only in a member month, exits always; sleeves={n}, capital ${SLEEVE * n:,.0f} (${SLEEVE:,.0f} a "
        f"coin); Sharpe annualised from daily equity (365 days), Lo (2002) 95% interval; exposure and return on "
        f"deployed capital from 15-minute bars")
    say(f"   (ATR Trend's stop/target percentiles: {atr_secs:.0f} s of Python over all bars)")

    say("\nA. THE ACCOUNT")
    split = Split(long)
    full, checks, python_check = {}, [], None
    for key, spec in STRATEGIES.items():
        say(f"   {spec['title']}")
        full[key] = {}
        for comm in spec["costs"]:
            t1 = time.time()
            res = run(spec["build"](n, comm), split)
            secs = time.time() - t1
            s = summarize(res, long, coins)
            full[key][comm] = s
            # checked now: results of 7.5M rows are too large to keep them all
            if comm in spec["costs"][:2]:
                checks.append((spec["short"], cost_label(spec, comm), cu.btc_sleeve_matches(spec["build"], comm, long, res)))
            if comm == spec["costs"][0]:
                plan = control_plan(res, long)
            if key == "ut" and comm == 0.0:
                t1 = time.time()
                py = run(ut_bot_panel(n, 0.0), split, engine="python")
                python_check = (all(cu.same_bits(a, b) for a, b in zip(py.parts, res.parts)), time.time() - t1)
                del py
            del res
            gc.collect()
            a = s["account"]
            say(f"      costs: {cost_label(spec, comm)}  [rust engine, {secs:.0f} s]")
            say(f"         account: {cu.fmt_account(a)}")
            say(f"         {cu.fmt_exposure(a)}")
            for line in cu.fmt_coins(s["coins"], n):
                say(f"         {line}")
            say(f"         {fmt_trades(s['trades'])}")
            say(f"         {fmt_ends(s['ends'])}")
            say(f"         coins later delisted that traded: {s['dead_n']}, their sleeves' P&L ${s['dead_pnl']:+,.0f}")
        gross = full[key][0.0]["account"]
        drag = ", ".join(f"{cost_label(spec, c)}: {full[key][c]['account']['cagr'] - gross['cagr']:+.1f} pts/yr, Sharpe "
                         f"{full[key][c]['account']['sharpe'] - gross['sharpe']:+.2f}" for c in spec["costs"] if c)
        say(f"      cost drag against no costs: {drag}")
        comm = spec["costs"][0]
        t1 = time.time()
        ctl = random_entry_control(spec["build"](n, comm), split, plan, full[key][comm]["account"]["sharpe"])
        full[key]["control"] = ctl
        say(f"      random-entry control, {spec['audit']} ({RUNS} runs, {ctl['entries']:,} entries each, same number "
            f"and sides per coin, at random bars of its member months): Sharpe median {ctl['median']:+.2f}, middle 90% "
            f"{ctl['p5']:+.2f} to {ctl['p95']:+.2f}; the strategy beats {ctl['percentile']:.0f}% of them "
            f"[{(time.time() - t1) / 60:.0f} min]")
    w = sorted(run.warnings)
    say("   Weir runtime warnings: " + ("; ".join(m[:200] for m in w) if w else "none"))

    say("\nB. BENCHMARK")
    b = btc_buy_and_hold(long)
    full["btc"] = b
    say(f"   buy-and-hold BTC on the same 15-minute grid ({b['start']:%Y-%m-%d} to {b['end']:%Y-%m-%d}): Sharpe "
        f"{b['sharpe']:+.2f} (95% CI {b['sharpe_lo']:+.2f} to {b['sharpe_hi']:+.2f}) | return {b['return_pct']:+.0f}% "
        f"({b['cagr']:+.1f}%/yr) | max DD {b['max_drawdown_pct']:.0f}% | halves {b['halves'][0]:+.2f} / "
        f"{b['halves'][1]:+.2f}")

    t1 = time.time()
    origs = originals_per_coin(long)
    say(f"\nD. UT BOT AS PUBLISHED (reversing), ONE COIN AT A TIME, no costs  [{time.time() - t1:.0f} s]")
    for line in cu.fmt_coins(origs, n):
        say(f"   {line}")
    say(f"   trades per coin per year of membership: median {origs['trades_per_member_year'].median():,.0f}; "
        f"all coins {origs['trades'].sum() / member_years(long).sum():,.0f}")
    lo = full["ut"][0.0]["coins"]
    both = origs.join(lo, rsuffix="_lo").dropna(subset=["sharpe", "sharpe_lo"])
    say(f"   vs the long-only version on the same coins: median Sharpe {both['sharpe'].median():+.2f} (reversing) vs "
        f"{both['sharpe_lo'].median():+.2f} (long-only), {len(both)} coins")
    say(f"   BTC alone: reversing Sharpe {origs.loc[BTC, 'sharpe']:+.2f}, return {origs.loc[BTC, 'ret']:+.0f}%, "
        f"{origs.loc[BTC, 'trades']:,} trades; long-only Sharpe {lo.loc[BTC, 'sharpe']:+.2f}, return "
        f"{lo.loc[BTC, 'ret']:+.0f}%")
    per_coin_table(full, coins, origs, say)

    say("\nE. COMPARISONS")
    au = audit_btc(long)
    say(f"   the audit's BTC-only runs, re-run with the audit's code on this panel's BTC bars over its window "
        f"({au['start']:%Y-%m-%d} to {au['end']:%Y-%m-%d}, {au['bars']:,} bars):")
    for key, label in (("atr", "ATR Trend, 0.04% + 2-point slippage"), ("ut", "UT Bot reversing, no costs")):
        s, ref = au[key], AUDIT[key]
        say(f"      {label}: Sharpe {s['sharpe']:+.2f} (95% CI {s['sharpe_lo']:+.2f} to {s['sharpe_hi']:+.2f}), return "
            f"{s['return_pct']:+.1f}%, {s['trades']:,} trades (audit: {ref['sharpe']:+.2f}, {ref['return_pct']:+.1f}%, "
            f"{ref['trades']:,})")
    say("   case study 3 (daily bars, every coin, liquidity filter) against this study (15-minute bars, top 20), "
        "at the published costs:")
    for key in STRATEGIES:
        d, a = DAILY[key], full[key][STRATEGIES[key]["costs"][0]]["account"]
        say(f"      {STRATEGIES[key]['short']:<16} Sharpe {d['sharpe']:+.2f} -> {a['sharpe']:+.2f} | return/yr "
            f"{d['cagr']:+.1f}% -> {a['cagr']:+.1f}% | exposure {d['exposure']:.1f}% -> {a['exposure']:.1f}% | "
            f"return on deployed {d['rodc']:+.1f}% -> {a['rodc']:+.1f}%/yr")

    say("\nF. WEIR CHECKS")
    for short, label, ok in checks:
        say(f"   {short} ({label}): the panel's BTC sleeve == the strategy alone on BTC's 15-minute bars with "
            f"capital / n = ${SLEEVE:,.0f}, bit for bit: {ok}")
    say(f"   UT Bot panel (no costs) on engine=\"python\" == engine=\"auto\" (Rust), every broker and account column "
        f"of all {len(long):,} rows (each of the {GROUPS} groups), bit for bit: {python_check[0]} "
        f"[python engine {python_check[1]:.0f} s]")
    say(f"\n(total run time {(time.time() - t0) / 60:.0f} min)")
    with open(os.path.join(HERE, "results.txt"), "w", encoding="utf-8") as f:
        f.write(tee.buf.getvalue())


if __name__ == "__main__":
    main()
