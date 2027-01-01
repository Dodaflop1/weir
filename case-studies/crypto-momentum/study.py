"""Does cross-sectional momentum work in crypto, on a survivorship-free universe?

    python fetch_data.py     # Binance archive -> ./data (git-ignored)
    python study.py          # writes the report to stdout (results.txt is one run)

Three steps, each with one job:

1. **The signal, in Weir** (`momentum`). On the long (timestamp, instrument) panel
   of every Binance USDT pair, delisted ones included: a causal liquidity
   filter, then the past L-day log return for L in {7, 14, 28}, ranked with
   `cs_rank(pct=True)` and put in quintiles with `cs_bucket` among the liquid
   pairs. Weir's compiler checks it for lookahead, so nothing in it can read a
   future close.

2. **Portfolios, in Weir** (`@portfolio`, design 0015). The signal's quintiles
   set target weights per instrument; Weir's portfolio broker trades one
   shared account toward them each Monday and holds the units in between.
   Two sets of rules: `PUBLISHED`, the rules the results were published
   with (fills at Monday's close, a delisted coin held at its last close
   until the next rebalance; the original pandas simulation is now the
   tests' oracle, tests/crypto_momentum_oracle.py), and `DEFAULTS`, Weir's
   own (filled at Tuesday's open, delistings closed at their last close,
   1% of equity kept in cash). LUNA's collapse is booked either way.

3. **Statistics** (`weir.research.stats`, the same Sharpe, Lo (2002) 95%
   interval, drawdown and half-sample code the TradingView case study uses),
   a 300-run random-ranking control, and the same study re-run on the pairs
   that survived to the end, to show what survivorship bias does.

4. **What each quintile earned** (`weir.factor.quantile_report`, design 0024),
   checked against the zero-cost portfolios, for momentum and for momentum with
   the market and size taken out (`cs_residual`), with and without winsorising.
"""

from __future__ import annotations

import functools
import json
import math
import multiprocessing as mp
import os
import sys
import warnings
from typing import NamedTuple

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from weir import (Bool, Category, Costs, Notional, Price, Ratio, Time, WeirWarning, Weights, cs_bucket, cs_count,  # noqa: E402
                  cs_mean, cs_rank, cs_residual, cs_sum, cs_winsorize, isnan, lag, log, portfolio, rolling_mean,
                  rolling_regression, signal, weekday, where)
from weir.factor import quantile_report  # noqa: E402
from weir.research import stats  # noqa: E402

# --- Parameters (all documented in the README) ---------------------------------------------------------------
LOOKBACKS = (7, 14, 28)     # momentum lookbacks, in days
SKIP = 1                    # skip the most recent day: separates momentum from the short-term reversal effect
MIN_QUOTE_VOLUME = 1e6      # liquid: 30-day mean daily quote volume above $1M ...
VOLUME_DAYS = 30
MIN_HISTORY = 60            # ... and at least 60 days of history (so no brand-new listings)
QUINTILE = 0.2              # top / bottom 20% by rank
QUINTILES = 5
BETA_DAYS = 60              # section D: days of the regression on the market's return
TAIL = 0.02                 # ... and the share of coins winsorised in each tail
FEE = 0.001                 # 0.1% per side on turnover (Binance spot taker fee)
MIN_PAIRS = 20              # start trading on the first Monday with at least this many liquid pairs
RUNS = 300                  # random-ranking control
SEED = 35
WORKERS = min(4, os.cpu_count() or 1)   # random control in forked processes where the platform can fork
NAN = float("nan")


# =============================================================================
# 1. The signal, in Weir
# =============================================================================
@signal
def momentum(close: Price, quote_volume: Notional) -> {"liquid": Bool, "rank7": Ratio, "rank14": Ratio,
                                                        "rank28": Ratio, "q7": Category, "q14": Category,
                                                        "q28": Category}:
    # Causal universe filter: what a trader knows at today's close. lag(close, 59) exists only from an
    # instrument's 60th row (each instrument steps on its own rows), so this is "at least 60 days of history".
    liquid = (rolling_mean(quote_volume, VOLUME_DAYS) > MIN_QUOTE_VOLUME) & ~isnan(lag(close, MIN_HISTORY - 1))
    # log return from the close L+1 days ago to yesterday's close: today's move is skipped
    mom = {n: log(lag(close, SKIP) / lag(close, SKIP + n)) for n in LOOKBACKS}
    ranks = {f"rank{n}": cs_rank(mom[n], pct=True, among=liquid) for n in LOOKBACKS}
    # The same ranks in fifths: 5 is `rank > 0.8` and 1 is `rank <= 0.2`, in a cross-section of any size
    return {"liquid": liquid, **ranks,
            **{f"q{n}": cs_bucket(mom[n], QUINTILES, among=liquid, min_count=1) for n in LOOKBACKS}}


VARIANTS = ("momentum", "momentum, winsorised", "residual momentum", "residual momentum, winsorised")


@functools.lru_cache(maxsize=None)
def factor(variant: str, n: int):
    """Section D's signals: the momentum of `n` days, or what a regression across the liquid pairs on the coin's
    beta and size leaves of it, winsorised first or not. Outputs: the score and its quintile."""
    @signal(name="residual_momentum" if "residual" in variant else "momentum_score")
    def scored(close: Price, quote_volume: Notional) -> {"score": Ratio, "q": Category, "liquid": Bool}:
        liquid = momentum(close, quote_volume)["liquid"]
        score = log(lag(close, SKIP) / lag(close, SKIP + n))
        if "winsorised" in variant:
            score = cs_winsorize(score, TAIL, among=liquid)
        if "residual" in variant:
            ret = log(close / lag(close, 1))
            beta = rolling_regression(ret, BETA_DAYS, x=cs_mean(ret)).slope
            # relative to the average coin: `log` takes a ratio, and the intercept takes up the common factor
            volume = rolling_mean(quote_volume, VOLUME_DAYS)
            score = cs_residual(score, [beta, log(volume / cs_mean(volume))], among=liquid)
        return {"score": score, "q": cs_bucket(score, QUINTILES, among=liquid, min_count=1), "liquid": liquid}

    return scored


def run_signal(long: pd.DataFrame):
    """Run `momentum` on a long panel. Returns (outputs, engine name, list of Weir runtime warnings)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = momentum.backtest(long[["close", "quote_volume"]], engine="auto")
    # Which engine ran: `engine="auto"` picks Rust where it supports the program, else the Python reference.
    keys = list(getattr(momentum, "_programs", {}))
    engine = "rust" if any("rust" in k for k in keys) else "python"
    msgs = [str(w.message) for w in caught if str(w.message)[:5] in ("W0901", "W0902")]
    return out, engine, msgs


# =============================================================================
# 2. Portfolios, in Weir (`@portfolio`, design 0015)
# =============================================================================
class Rules(NamedTuple):
    """How a portfolio trades: the `@portfolio` parameters, and whether a coin that delists while held is
    closed at its last close (`delist=True`, Weir's rule) or held at that close until the next rebalance."""
    name: str
    params: dict
    delist: bool


# The rules the published results were computed with (design 0015, §7.1): fills at the decision close, the
# fee on the turnover measured at the pre-trade equity, a coin with no row traded at its last close (prices
# forward-filled), a delisted coin held to the next Monday, the whole equity invested.
PUBLISHED = Rules("published", dict(fills="close", cost_basis="pre_trade", absent="last_close", cash_buffer=0.0),
                  delist=False)
# Weir's defaults: decided at Monday's close, filled at Tuesday's open; each fill pays the fee on its own
# notional; a coin with no bar doesn't trade; a delisting closes the position at its last close; 1% of the
# equity stays in cash at each rebalance.
DEFAULTS = Rules("Weir's defaults", {}, delist=True)
# Each default alone, on top of the published rules (design 0015, §7.2); one comes with the delisting closes.
SWITCHES = (
    Rules("next-open fills", {**PUBLISHED.params, "fills": "tradingview"}, delist=False),
    Rules("fees on the fills", {**PUBLISHED.params, "cost_basis": "solve"}, delist=False),
    # Holding absent coins alone would never sell a delisted one (it has no row to trade on again), so this
    # switch is measured with the delisting closes; its own part is the difference from "delisting closes".
    Rules("absent coins held, with delisting closes", {**PUBLISHED.params, "absent": "hold"}, delist=True),
    Rules("delisting closes", PUBLISHED.params, delist=True),
    Rules("1% cash buffer", {**PUBLISHED.params, "cash_buffer": 0.01}, delist=False),
)


def schedule(t, liquid):
    """Every Monday (UTC) with at least MIN_PAIRS liquid pairs. The published runs rebalanced on every Monday
    from the first such one; the count never fell below 20 again (the minimum was 34), and `study` prints a
    NOTE with the number of Mondays after the first that this schedule skips."""
    return (weekday(t, "UTC") == 0) & (cs_count(where(liquid, 1.0, NAN)) >= MIN_PAIRS)


def quintile_weights(kind: str, top, bottom, liquid):
    """Target weights from the conditions "in the top quintile" and "in the bottom one". 'lo': 1/n on the top
    quintile; 'ls': that minus 1/n on the bottom quintile (gross 2, net 0); 'ew': 1/n on every liquid pair.
    An empty quintile divides 0 by 0, and a NaN weight is flat: the book holds cash."""
    if kind == "ew":
        return where(liquid, 1.0, 0.0) / cs_count(where(liquid, 1.0, NAN))
    top = where(top, 1.0, 0.0)
    w = top / cs_sum(top)
    if kind == "ls":
        bottom = where(bottom, 1.0, 0.0)
        w = w - bottom / cs_sum(bottom)
    return w


def _decorator(name: str, kind: str, fee: float, params: dict):
    long_only = kind != "ls"
    # The long/short factor is the theoretical one: shorts allowed, gross 2. The others are a cash account.
    return portfolio(name=name, capital=1.0, costs=Costs(commission_pct=fee * 100), long_only=long_only,
                     max_gross=1.0 if long_only else 2.0, **params)


@functools.lru_cache(maxsize=None)
def _momentum_portfolio(kind: str, n: int | None, fee: float, params: tuple):
    @_decorator(f"{kind}{n or ''}", kind, fee, dict(params))
    def momentum_portfolio(t: Time, open: Price, close: Price, quote_volume: Notional) -> Weights:
        m = momentum(close, quote_volume)
        liquid = m["liquid"]
        top, bottom = (m[f"q{n}"] == QUINTILES, m[f"q{n}"] == 1) if n else (None, None)
        return Weights(quintile_weights(kind, top, bottom, liquid), rebalance=schedule(t, liquid))

    return momentum_portfolio


def momentum_portfolio(kind: str, n: int | None, fee: float, **params):
    """The study's portfolio as a `@portfolio`: the `momentum` signal, its quintiles (or the equal-weight
    liquid universe for kind 'ew'), the Monday schedule. Weir checks the whole of it for lookahead."""
    return _momentum_portfolio(kind, n, fee, tuple(sorted(params.items())))


@functools.lru_cache(maxsize=None)
def _ranked_portfolio(kind: str, fee: float, params: tuple):
    @_decorator(f"random_{kind}", kind, fee, dict(params))
    def ranked_portfolio(t: Time, open: Price, close: Price, rank: Ratio, liquid: Bool) -> Weights:
        return Weights(quintile_weights(kind, rank > 1 - QUINTILE, rank <= QUINTILE, liquid),
                       rebalance=schedule(t, liquid))

    return ranked_portfolio


def ranked_portfolio(kind: str, fee: float, **params):
    """The same portfolio on given ranks (an input column): the random-ranking control."""
    return _ranked_portfolio(kind, fee, tuple(sorted(params.items())))


@functools.lru_cache(maxsize=None)
def _hold_portfolio(fee: float, params: tuple):
    @_decorator("hold", "lo", fee, dict(params))
    def hold(open: Price, close: Price, buy: Bool) -> Weights:
        return Weights(1.0, rebalance=buy)

    return hold


def hold_portfolio(fee: float, **params):
    """Buy-and-hold one coin: all in at the close where `buy` is true (the first rebalance), then held."""
    return _hold_portfolio(fee, tuple(sorted(params.items())))


@functools.lru_cache(maxsize=None)
def factor_portfolio(variant: str, kind: str, n: int, fee: float):
    """Section D's portfolios: the quintiles of `factor(variant, n)` under the published rules."""
    @_decorator(f"{kind}{n}", kind, fee, PUBLISHED.params)
    def book(t: Time, open: Price, close: Price, quote_volume: Notional) -> Weights:
        f = factor(variant, n)(close, quote_volume)
        return Weights(quintile_weights(kind, f["q"] == QUINTILES, f["q"] == 1, f["liquid"]),
                       rebalance=schedule(t, f["liquid"]))

    return book


def backtest(pf, data: pd.DataFrame, rules: Rules):
    """Run a portfolio under `rules`. Weir's warnings are left to the caller's counts (`res.counts`): W0907
    fires on every `fills="close"` run by design."""
    if not rules.delist:
        data = data.assign(_delist=0.0)  # no delisting closes: a delisted coin is held until the next rebalance
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        return pf.backtest(data)


def rebalances(res) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(res.turnover.index)


def delisted_holdings(res, last: pd.Series) -> int:
    """How many (rebalance, coin) holdings had the coin's data end before the next rebalance. `last` is each
    instrument's last date."""
    reb = rebalances(res)
    if len(reb) == 0:
        return 0
    target = res.bars["target"]
    held = target[(target != 0) & target.notna()]
    t = held.index.get_level_values(0)
    k = reb.get_indexer(t)
    ends = reb[1:].append(pd.DatetimeIndex([res.equity.index[-1]]))
    end = ends[k]
    last_t = last.reindex(held.index.get_level_values("instrument")).to_numpy()
    return int(np.sum((last_t >= t.to_numpy()) & (last_t < end.to_numpy())))


def summary(res) -> dict:
    """The account from the first rebalance on (before it the book is all cash)."""
    reb = rebalances(res)
    s = res.equity[res.equity.index >= reb[0]]
    st = stats(s, [], 1.0, periods=365, freq="D")
    years = (s.index[-1] - s.index[0]).days / 365.25
    final = s.iloc[-1]                                     # capital 1: the equity is the growth of 1
    turnover = res.turnover.to_numpy()
    return {"sharpe": st["sharpe"], "lo": st["sharpe_lo"], "hi": st["sharpe_hi"], "ret": st["return_pct"],
            "cagr": (final ** (1 / years) - 1) * 100 if final > 0 else -100.0,
            "dd": st["max_drawdown_pct"],
            "turnover": float(turnover[1:].mean() * 100) if len(turnover) > 1 else math.nan,
            "h1": st["halves"][0], "h2": st["halves"][1], "years": years, "final": final,
            "shortfalls": res.counts["shortfalls"], "rebalances": len(reb)}


def last_dates(long: pd.DataFrame) -> pd.Series:
    t = long.index.get_level_values(0)
    return pd.Series(t, index=long.index.get_level_values("instrument")).groupby(level=0).max()


def run_portfolio(long: pd.DataFrame, kind: str, n: int | None, fee: float, rules: Rules,
                  first: pd.Timestamp | None = None):
    """(summary, delisted holdings, result) of one portfolio. kind 'btc' is buy-and-hold BTC from `first`,
    the first rebalance of the other portfolios (None if the universe has no BTCUSDT)."""
    if kind == "btc":
        insts = long.index.get_level_values("instrument")
        if "BTCUSDT" not in set(insts) or first is None:
            return None
        btc = long.xs("BTCUSDT", level="instrument")[["open", "close"]]
        btc = btc.assign(buy=(btc.index == first).astype(float))
        res = backtest(hold_portfolio(fee, **rules.params), btc, rules)
        return summary(res), 0, res
    pf = momentum_portfolio(kind, n, fee, **rules.params)
    res = backtest(pf, long[["open", "close", "quote_volume"]], rules)
    return summary(res), delisted_holdings(res, last_dates(long)), res


KEYS = tuple((kind, n) for n in LOOKBACKS for kind in ("ls", "lo")) + (("ew", None), ("btc", None))


def portfolios(long: pd.DataFrame, fee: float, rules: Rules = PUBLISHED) -> dict:
    """Every portfolio on one universe: {(kind, L or None): (summary, delisted holdings, result)}."""
    res = {}
    for key in KEYS[:-1]:
        res[key] = run_portfolio(long, *key, fee, rules)
    first = rebalances(res[("ew", None)][2])
    btc = run_portfolio(long, "btc", None, fee, rules, first[0] if len(first) else None)
    if btc is not None:
        res[("btc", None)] = btc
    return res


class RankLayout(NamedTuple):
    """Where the random control's ranks go: the rows of the liquid pairs at each rebalance, grouped by
    rebalance (`bounds[i]:bounds[i + 1]`) and, within one, in the column order of the panel's wide
    (date x instrument) frame as pandas' `unstack` lays it out. That is the order the published runs drew in;
    it is not always alphabetical (on the survivors-only panel `unstack` puts OGNUSDT last)."""
    n: int                 # rows of the panel
    rows: np.ndarray
    bounds: np.ndarray
    size: np.ndarray       # per row in `rows`, the number of liquid pairs at its rebalance


def rank_layout(long: pd.DataFrame, liquid: np.ndarray, reb: pd.DatetimeIndex) -> RankLayout:
    t = pd.DatetimeIndex(long.index.get_level_values(0))
    columns = long["close"].unstack("instrument").columns
    inst = columns.get_indexer(long.index.get_level_values("instrument"))
    rows = np.flatnonzero(t.isin(reb) & liquid)
    rows = rows[np.lexsort((inst[rows], t.asi8[rows]))]              # by date, then instrument
    bounds = np.searchsorted(t.asi8[rows], reb.asi8, side="left")
    bounds = np.append(bounds, len(rows))
    size = np.repeat(np.diff(bounds), np.diff(bounds))
    return RankLayout(len(long), rows, bounds, size)


def draw_ranks(layout: RankLayout, rng: np.random.Generator) -> np.ndarray:
    """One run's draws: per rebalance, `rng.permutation` of its liquid pairs (0-based, as int32)."""
    b = layout.bounds
    return np.concatenate([rng.permutation(b[i + 1] - b[i]) for i in range(len(b) - 1)]).astype(np.int32)


def rank_column(layout: RankLayout, draws: np.ndarray) -> np.ndarray:
    """The long column of percentile ranks (1..n)/n of one run's draws, NaN outside the liquid rebalance rows."""
    out = np.full(layout.n, np.nan)
    out[layout.rows] = (draws + 1) / layout.size
    return out


_CTL: dict = {}   # the random control's shared inputs, set before the workers fork


def _control_run(draws: np.ndarray) -> tuple:
    c = _CTL
    data = c["data"].assign(rank=rank_column(c["layout"], draws))
    out = []
    for kind in ("ls", "lo"):
        res = backtest(ranked_portfolio(kind, c["fee"], **c["rules"].params), data, c["rules"])
        if not rebalances(res).equals(c["reb"]):
            raise AssertionError("the random control must rebalance on the study's Mondays")
        out.append(summary(res)["sharpe"])
    return tuple(out)


def random_control(long: pd.DataFrame, liquid: np.ndarray, reb: pd.DatetimeIndex, fee: float, runs: int = RUNS,
                   seed: int = SEED, rules: Rules = PUBLISHED, workers: int = WORKERS) -> dict:
    """Sharpe of `runs` portfolios built from random ranks among the same liquid pairs on the same Mondays.
    `liquid` is the signal's liquid flag per row of `long`. One generator draws every run in order, in this
    process, so the draws are the published ones; the backtests are spread over `workers` forked processes,
    or run here where the platform can't fork (Windows). Either way the result is the same, bit for bit."""
    rng = np.random.default_rng(seed)
    layout = rank_layout(long, liquid, reb)
    draws = (draw_ranks(layout, rng) for _ in range(runs))
    _CTL.update(data=long[["open", "close"]].assign(liquid=liquid.astype(float)), layout=layout, fee=fee,
                rules=rules, reb=reb)
    try:
        if workers > 1 and runs > 1 and "fork" in mp.get_all_start_methods():
            with mp.get_context("fork").Pool(workers) as pool:
                sharpes = list(pool.imap(_control_run, draws, chunksize=1))
        else:
            sharpes = [_control_run(d) for d in draws]
    finally:
        _CTL.clear()
    sharpes = np.array(sharpes, dtype=float).reshape(runs, 2)
    return {"ls": sharpes[:, 0], "lo": sharpes[:, 1]}


def survivors_only(long: pd.DataFrame) -> pd.DataFrame:
    """Keep only the instruments still trading on the panel's last day: what you get by downloading the
    pairs listed on an exchange today."""
    inst = long.index.get_level_values("instrument")
    t = long.index.get_level_values(0)
    last = pd.Series(t, index=inst).groupby(level=0).max()
    return long[inst.isin(last.index[last == t.max()])]


# =============================================================================
# 3. Report
# =============================================================================
NAMES = {"ls": "long/short Q5-Q1 (theoretical: spot can't short)", "lo": "long-only top quintile (tradable)",
         "ew": "equal-weight liquid universe", "btc": "buy-and-hold BTC"}


def line(s: dict, extra: str = "") -> str:
    to = f" | turnover {s['turnover']:.0f}%/wk" if math.isfinite(s["turnover"]) else ""
    return (f"Sharpe {s['sharpe']:+.2f} (95% CI {s['lo']:+.2f} to {s['hi']:+.2f}) | return {s['ret']:+.0f}% "
            f"({s['cagr']:+.0f}%/yr) | max DD {s['dd']:.0f}%{to} | halves {s['h1']:+.2f} / {s['h2']:+.2f}{extra}")


def engine_of(obj) -> str:
    """Which engine ran: `engine="auto"` picks Rust where it supports the program, else the Python reference."""
    keys = list(getattr(obj, "_programs", {}))
    return "rust" if any("rust" in str(k) for k in keys) else "python"


def study(long: pd.DataFrame, label: str, control: bool = True) -> dict:
    out, engine, msgs = run_signal(long)
    liquid = (out["liquid"].reindex(long.index).fillna(0) > 0).to_numpy()
    res = {fee: portfolios(long, fee) for fee in (FEE, 0.0)}
    reb = rebalances(res[FEE][("ew", None)][2])
    t = pd.DatetimeIndex(long.index.get_level_values(0))
    n_liq = pd.Series(liquid, index=t).groupby(level=0).sum().reindex(reb).to_numpy()
    dates = t.unique()
    mondays = dates[(dates.dayofweek == 0) & (dates >= reb[0])]
    pf_engine = engine_of(momentum_portfolio("lo", LOOKBACKS[0], FEE, **PUBLISHED.params))
    print(f"\n{label}")
    print(f"   {long.index.get_level_values('instrument').nunique()} instruments, {len(long):,} pair-days; "
          f"Weir engine: {engine} (signal), {pf_engine} (portfolios)")
    print("   Weir runtime warnings: " + ("; ".join(m[:120] + "..." for m in msgs) if msgs else "none (W0901 quiet)"))
    print(f"   {len(reb)} weekly rebalances, {reb[0]:%Y-%m-%d} to {reb[-1]:%Y-%m-%d}; "
          f"liquid pairs per rebalance: median {np.median(n_liq):.0f} (min {n_liq.min()}, max {n_liq.max()})")
    if not reb.equals(mondays):
        print(f"   NOTE: {len(mondays) - len(reb)} Mondays after the first rebalance had fewer than {MIN_PAIRS} "
              "liquid pairs and were skipped")
    ctl = random_control(long, liquid, reb, FEE) if control else None
    for n in LOOKBACKS:
        print(f"   LOOKBACK {n} DAYS (skipping the latest day)")
        for kind in ("ls", "lo"):
            s, dl, _ = res[FEE][(kind, n)]
            extra = ""
            if ctl is not None:
                pct = (ctl[kind] < s["sharpe"]).mean() * 100
                extra = f" | beats {pct:.0f}% of random rankings"
            print(f"      {NAMES[kind]}")
            print(f"         0.1%/side: {line(s, extra)}")
            print(f"         no costs:  {line(res[0.0][(kind, n)][0])}")
            print(f"         holdings that delisted during the week: {dl}")
    print("   BENCHMARKS")
    for key in (("ew", None), ("btc", None)):
        if key in res[FEE]:
            print(f"      {NAMES[key[0]]}")
            print(f"         0.1%/side: {line(res[FEE][key][0])}")
            if key[0] == "ew":
                print(f"         no costs:  {line(res[0.0][key][0])}")
    if ctl is not None:
        for kind in ("ls", "lo"):
            c = ctl[kind]
            print(f"   random-ranking control, {NAMES[kind].split(' (')[0]}, 0.1%/side ({RUNS} runs): Sharpe median "
                  f"{np.median(c):+.2f}, middle 90% {np.percentile(c, 5):+.2f} to {np.percentile(c, 95):+.2f}")
    return {"res": res, "ctl": ctl, "engine": engine, "warnings": msgs, "rebalances": reb}


def key_name(key) -> str:
    return NAMES[key[0]].split(" (")[0] + (f", L={key[1]}" if key[1] else "")


def default_rules(long: pd.DataFrame, published: dict) -> dict:
    """Section C: every portfolio at 0.1%/side under Weir's default rules, and each default alone on top of the
    published rules (design 0015, §7.2), with the W0906 counts of the cash accounts at a 1% buffer and at 0.
    `published` is `study(...)["res"][FEE]`, the same portfolios under the published rules."""
    first = rebalances(published[("ew", None)][2])[0]
    out = {}
    print("\nC. WEIR'S DEFAULT RULES (full universe, 0.1%/side)")
    print("   published rules: fills at Monday's close, fee on the pre-trade turnover, a coin with no row traded at "
          "its last close, a delisted coin held to the next Monday, fully invested")
    print("   Weir's defaults: filled at Tuesday's open (00:00 UTC), each fill pays the fee on its own notional, a coin "
          "with no bar doesn't trade, a delisting closes at its last close, 1% of equity kept in cash")
    for key in KEYS:
        if key not in published:
            continue
        base = published[key][0]
        runs = {r.name: run_portfolio(long, *key, FEE, r, first) for r in (DEFAULTS,) + SWITCHES}
        s = runs[DEFAULTS.name][0]
        print(f"   {key_name(key)}")
        print(f"      published rules: {line(base)}")
        closes = int((runs[DEFAULTS.name][2].fills["reason"] == "delist").sum())
        print(f"      Weir's defaults: {line(s)} | positions closed at a delisting: {closes}")
        effects = []
        for r in SWITCHES + (DEFAULTS,):
            e = runs[r.name][0]
            effects.append(f"{r.name} {e['sharpe'] - base['sharpe']:+.3f} Sharpe, "
                           f"{(e['final'] / base['final'] - 1) * 100:+.2f}% final equity")
        print("      each default alone: " + "; ".join(effects[:-1]))
        print(f"      all together: {effects[-1]}")
        if key[0] != "ls":   # a cash account: W0906 counts the rebalances whose buys the cash couldn't cover
            zero = Rules("defaults, no buffer", {"cash_buffer": 0.0}, delist=True)
            z = run_portfolio(long, *key, FEE, zero, first)[0]
            print(f"      W0906 (buys scaled for a cash shortfall): {s['shortfalls']} of {s['rebalances']} rebalances "
                  f"at the 1% buffer, {z['shortfalls']} with no buffer")
        out[key] = runs
    return out


def bucket_report(long: pd.DataFrame, variant: str, n: int, reb: pd.DatetimeIndex):
    """`quantile_report` of one signal at the study's Mondays, bought at the close as in the published rules.
    Returns (report, Weir's W0921 and W0922 messages)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = factor(variant, n).backtest(long[["close", "quote_volume"]])
        rep = quantile_report(out["q"], long, rebalance=pd.Series(True, index=reb), entry="close", signal=out["score"],
                              cost=FEE, k=QUINTILES)
    return rep, [str(w.message) for w in caught if str(w.message)[:5] in ("W0921", "W0922")]


def largest_difference(rep, long_only, long_short) -> float:
    """How far the report's compounded top quintile and spread are from the zero-cost portfolios' equity at the
    rebalances, relative (design 0024, D10)."""
    grown = rep.cumulative()
    return max(float(np.max(np.abs(grown[c].to_numpy() / res.equity.reindex(grown.index).to_numpy() - 1.0)))
               for c, res in ((QUINTILES, long_only), ("spread", long_short)))


def factor_reports(long: pd.DataFrame, full: dict) -> dict:
    """Section D: what each quintile earned per week, for momentum and residual momentum, winsorised or not.
    `full` is `study(...)`'s result on the full universe."""
    print("\nD. WHAT EACH QUINTILE EARNED (full universe, Monday close to Monday close, no costs unless stated)")
    print(f"   residual momentum: what a regression across the liquid pairs on beta ({BETA_DAYS} days, on the "
          f"equal-weighted market) and size (log {VOLUME_DAYS}-day quote volume) leaves; winsorised: the {TAIL:.0%} "
          "most extreme coins on each side pulled in")
    out, res0 = {}, full["res"][0.0]
    for n in LOOKBACKS:
        print(f"   LOOKBACK {n} DAYS (skipping the latest day)")
        for variant in VARIANTS:
            rep, said = bucket_report(long, variant, n, full["rebalances"])
            s = rep.summary()
            last = s.iloc[-1]
            week = " ".join(f"{m * 100:+.2f}" for m in s["mean"].iloc[:-1])
            print(f"      {variant}")
            print(f"         mean weekly return Q1..Q5: {week} % | monotonicity {last['monotonicity']:+.1f}")
            print(f"         Q5-Q1: {last['mean'] * 100:+.2f} %/wk (t {last['t']:+.2f}), Sharpe {last['sharpe']:+.2f} "
                  f"(95% CI {last['sharpe_lo']:+.2f} to {last['sharpe_hi']:+.2f}) | after 0.1%/side "
                  f"{rep.net_spread.mean() * 100:+.2f} %/wk | turnover {rep.spread_turnover.iloc[1:].mean() * 100:.0f}"
                  f"%/wk | rank IC {rep.ic.mean():+.3f} (t {rep.ic.mean() / rep.ic.sem():+.2f})")
            books = {}
            for kind in ("ls", "lo"):
                pf = factor_portfolio(variant, kind, n, FEE)
                books[kind] = summary(backtest(pf, long[["open", "close", "quote_volume"]], PUBLISHED))
            beats = ""
            if full["ctl"] is not None:
                beats = "; beats {:.0f}% / {:.0f}% of random rankings".format(
                    *((full["ctl"][kind] < books[kind]["sharpe"]).mean() * 100 for kind in ("ls", "lo")))
            print(f"         as portfolios at 0.1%/side, daily Sharpe: long/short {books['ls']['sharpe']:+.2f}, "
                  f"long-only {books['lo']['sharpe']:+.2f}{beats}")
            for m in said:
                print(f"         {m}")
            if variant == VARIANTS[0]:
                diff = largest_difference(rep, res0[("lo", n)][2], res0[("ls", n)][2])
                if not diff <= 1e-10:
                    raise AssertionError(f"the report and the zero-cost portfolios differ by {diff:.1e}")
                print(f"         the zero-cost portfolios' equity, compounded from this report: within {diff:.0e}")
            out[(variant, n)] = (rep, books)
    return out


def load_panel() -> pd.DataFrame:
    df = pd.read_csv(os.path.join(HERE, "data", "panel.csv.gz"), parse_dates=["date"])
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return df.set_index(["date", "instrument"]).sort_index()[["open", "close", "quote_volume"]]


def main() -> None:
    meta = json.load(open(os.path.join(HERE, "data", "meta.json")))
    uni = pd.read_csv(os.path.join(HERE, "data", "universe.csv"))
    long = load_panel()
    print("CROSS-SECTIONAL MOMENTUM IN CRYPTO: BINANCE USDT SPOT PAIRS, DELISTED PAIRS INCLUDED")
    print(f"   data: Binance archive, downloaded {meta['downloaded']}, {meta['first_month']} to {meta['last_month']}; "
          f"{meta['symbols']} symbols, {meta['instruments']} instruments ({meta['delisted']} delisted), "
          f"{meta['monthly_files']} monthly files")
    split = uni[uni["instrument"].str.contains("#")]
    print(f"   split into a new instrument (symbol reused after a gap of more than {meta['gap_days_for_new_instrument']} "
          f"days, or a token swap: a {meta['redenomination_ratio']:.0f}x price change across a trading halt): "
          f"{', '.join(split['instrument'])}" if len(split) else "   no symbol reuse or token swap found")
    luna = long.xs("LUNAUSDT", level="instrument") if "LUNAUSDT" in long.index.get_level_values(1) else None
    if luna is not None:
        print(f"   LUNAUSDT (Terra) last close {luna.index[-1]:%Y-%m-%d}: ${luna['close'].iloc[-1]:.6f} "
              f"(peak ${luna['close'].max():.2f})")
    print(f"   liquid = 30-day mean quote volume > ${MIN_QUOTE_VOLUME / 1e6:.0f}M and >= {MIN_HISTORY} days of history; "
          f"rebalanced at the close every Monday (UTC); quintiles of cs_rank(pct=True); costs {FEE * 100:.1f}% per side")

    full = study(long, "A. FULL UNIVERSE (survivorship-free)")
    surv_long = survivors_only(long)
    surv = study(surv_long, "B. SURVIVORS ONLY (pairs still trading at the end: the biased universe)")

    default_rules(long, full["res"][FEE])
    factor_reports(long, full)

    print("\nSURVIVORSHIP BIAS: Sharpe with 0.1%/side costs, full universe -> survivors only (CAGR in brackets)")
    for key in KEYS:
        a, b = full["res"][FEE].get(key), surv["res"][FEE].get(key)
        if a is None or b is None:
            continue
        name = key_name(key)
        a, b = a[0], b[0]
        print(f"   {name:<40} {a['sharpe']:+.2f} -> {b['sharpe']:+.2f}  ({a['cagr']:+.0f}%/yr -> {b['cagr']:+.0f}%/yr)")


if __name__ == "__main__":
    main()
