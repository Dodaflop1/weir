"""Does cross-sectional momentum work in crypto, on a survivorship-free universe?

    python fetch_data.py     # Binance archive -> ./data (git-ignored)
    python study.py          # writes the report to stdout (results.txt is one run)

Three steps, each with one job:

1. **The signal, in Weir** (`momentum`). On the long (timestamp, instrument) panel
   of every Binance USDT pair, delisted ones included: a causal liquidity
   filter, then the past L-day log return for L in {7, 14, 28}, ranked with
   `cs_rank(pct=True)` among the liquid pairs. Weir's compiler checks it for
   lookahead, so nothing in it can read a future close.

2. **Portfolios, in pandas/numpy** (`simulate`). This is the only place that
   looks forward, and it does so explicitly: ranks computed at the close of a
   Monday set target weights at that close, and the positions earn the price
   path from that close to the next Monday's close. A coin that delists while
   held is valued at its last available close until the next rebalance, when
   it is sold (LUNA's collapse is booked, not dropped).

3. **Statistics** (`weir.research.stats`, the same Sharpe, Lo (2002) 95%
   interval, drawdown and half-sample code the TradingView case study uses),
   a 300-run random-ranking control, and the same study re-run on the pairs
   that survived to the end, to show what survivorship bias does.
"""

from __future__ import annotations

import json
import math
import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from weir import Bool, Notional, Price, Ratio, cs_rank, isnan, lag, log, rolling_mean, signal  # noqa: E402
from weir.research import stats  # noqa: E402

# --- Parameters (all documented in the README) ---------------------------------------------------------------
LOOKBACKS = (7, 14, 28)     # momentum lookbacks, in days
SKIP = 1                    # skip the most recent day: separates momentum from the short-term reversal effect
MIN_QUOTE_VOLUME = 1e6      # liquid: 30-day mean daily quote volume above $1M ...
VOLUME_DAYS = 30
MIN_HISTORY = 60            # ... and at least 60 days of history (so no brand-new listings)
QUINTILE = 0.2              # top / bottom 20% by rank
FEE = 0.001                 # 0.1% per side on turnover (Binance spot taker fee)
MIN_PAIRS = 20              # start trading on the first Monday with at least this many liquid pairs
RUNS = 300                  # random-ranking control
SEED = 35


# =============================================================================
# 1. The signal, in Weir
# =============================================================================
@signal
def momentum(close: Price, quote_volume: Notional) -> {"liquid": Bool, "rank7": Ratio, "rank14": Ratio,
                                                        "rank28": Ratio}:
    # Causal universe filter: what a trader knows at today's close. lag(close, 59) exists only from an
    # instrument's 60th row (each instrument steps on its own rows), so this is "at least 60 days of history".
    liquid = (rolling_mean(quote_volume, VOLUME_DAYS) > MIN_QUOTE_VOLUME) & ~isnan(lag(close, MIN_HISTORY - 1))
    out = {"liquid": liquid}
    for n in LOOKBACKS:
        # log return from the close L+1 days ago to yesterday's close: today's move is skipped
        mom = log(lag(close, SKIP) / lag(close, SKIP + n))
        out[f"rank{n}"] = cs_rank(mom, pct=True, among=liquid)
    return out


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
# 2. Portfolios (pandas / numpy). The only step that looks forward.
# =============================================================================
def to_wide(long: pd.DataFrame, out: pd.DataFrame) -> dict:
    """Wide (date x instrument) arrays. `price` is forward-filled after an instrument's last row, so a coin
    that delists keeps its last close: holding it after that earns 0, and selling it at the next rebalance
    gets the last close. Before its first row it is NaN."""
    df = long[["close"]].join(out)
    wide = {c: df[c].unstack("instrument") for c in df.columns}
    dates = wide["close"].index
    insts = wide["close"].columns
    first = wide["close"].notna().idxmax()
    price = wide["close"].ffill()
    mask = np.arange(len(dates))[:, None] >= dates.get_indexer(first)[None, :]
    price = price.where(mask)
    present = wide["close"].notna().to_numpy()
    last_row = len(dates) - 1 - np.argmax(present[::-1], axis=0)
    return {"dates": dates, "insts": insts, "price": price.to_numpy(),
            "liquid": wide["liquid"].fillna(0).to_numpy() > 0,
            "ranks": {n: wide[f"rank{n}"].to_numpy() for n in LOOKBACKS}, "last_row": last_row}


def rebalance_rows(dates: pd.DatetimeIndex, liquid: np.ndarray) -> np.ndarray:
    """Every Monday (UTC) from the first one with at least MIN_PAIRS liquid pairs."""
    n = liquid.sum(axis=1)
    rows = np.flatnonzero((dates.dayofweek == 0) & (n >= MIN_PAIRS))
    if len(rows) == 0:
        return rows
    mondays = np.flatnonzero(dates.dayofweek == 0)
    return mondays[mondays >= rows[0]]


def quintile_weights(ranks: np.ndarray, kind: str) -> np.ndarray:
    """Target weights from percentile ranks (rank / count, NaN outside the liquid cross-section).
    kind: 'ls' = +1/n_top on the top quintile and -1/n_bottom on the bottom quintile (gross 2, net 0);
    'lo' = 1/n_top on the top quintile; 'ew' = 1/n on every ranked pair."""
    w = np.zeros_like(ranks)
    ok = np.isfinite(ranks)
    top, bottom = ok & (ranks > 1 - QUINTILE), ok & (ranks <= QUINTILE)
    if kind == "ew":
        n = ok.sum(axis=1, keepdims=True)
        return np.where(ok, 1.0 / np.maximum(n, 1), 0.0)
    nt = top.sum(axis=1, keepdims=True)
    w = np.where(top, 1.0 / np.maximum(nt, 1), 0.0)
    if kind == "ls":
        nb = bottom.sum(axis=1, keepdims=True)
        w = w - np.where(bottom, 1.0 / np.maximum(nb, 1), 0.0)
    return w


def simulate(price: np.ndarray, reb: np.ndarray, weights: np.ndarray, fee: float):
    """Mark-to-market equity (starting at 1) of a portfolio rebalanced at the close of each row in `reb`.

    At the close of rebalance row r, the current (drifted) weights are compared with the targets
    `weights[k]`, `fee` is paid on the turnover sum |target - current|, and positions are set in units at
    the close of r. Between rebalances the units are held: equity on day d is cash + sum(units * price[d]).
    Ranks that set `weights[k]` are known at the close of r (they use data up to r), and the returns they
    earn are those from r to the next rebalance, so the lookahead is explicit and only here.
    Returns (equity per row, NaN before the first rebalance; turnover per rebalance)."""
    D, N = price.shape
    eq = np.full(D, np.nan)
    turnover = np.zeros(len(reb))
    units, cash = np.zeros(N), 1.0
    for k, r in enumerate(reb):
        px = price[r]
        held = units != 0
        value = cash + float(np.sum(units[held] * px[held]))
        if value <= 0:                                  # a short book can wipe the account out
            eq[r:] = 0.0
            break
        current = np.zeros(N)
        current[held] = units[held] * px[held] / value
        target = weights[k]
        if np.any((target != 0) & ~np.isfinite(px)):
            raise ValueError("target weight on an instrument with no price")
        turnover[k] = float(np.abs(target - current).sum())
        value -= fee * turnover[k] * value
        units = np.zeros(N)
        tgt = target != 0
        units[tgt] = target[tgt] * value / px[tgt]
        cash = value - float(np.sum(units[tgt] * px[tgt]))
        end = reb[k + 1] if k + 1 < len(reb) else D - 1
        path = price[r:end + 1][:, tgt]
        eq[r:end + 1] = cash + path @ units[tgt]
        eq[r] = value
    return eq, turnover


def delist_events(reb: np.ndarray, weights: np.ndarray, last_row: np.ndarray, D: int) -> int:
    """How many (rebalance, coin) holdings had the coin's data end before the next rebalance."""
    n = 0
    for k, r in enumerate(reb):
        end = reb[k + 1] if k + 1 < len(reb) else D - 1
        held = weights[k] != 0
        n += int(np.sum(held & (last_row >= r) & (last_row < end)))
    return n


def summary(eq: np.ndarray, dates: pd.DatetimeIndex, turnover: np.ndarray) -> dict:
    s = pd.Series(eq, index=dates).dropna()
    st = stats(s, [], 1.0, periods=365, freq="D")
    years = (s.index[-1] - s.index[0]).days / 365.25
    final = s.iloc[-1]
    return {"sharpe": st["sharpe"], "lo": st["sharpe_lo"], "hi": st["sharpe_hi"], "ret": st["return_pct"],
            "cagr": (final ** (1 / years) - 1) * 100 if final > 0 else -100.0, "dd": st["max_drawdown_pct"],
            "turnover": float(turnover[1:].mean() * 100) if len(turnover) > 1 else math.nan,
            "h1": st["halves"][0], "h2": st["halves"][1], "years": years}


def btc_column(insts) -> int | None:
    return next((i for i, s in enumerate(insts) if s == "BTCUSDT"), None)


def portfolios(w: dict, fee: float) -> dict:
    """Every portfolio on one universe: {(name, L or None): (summary, equity, delist events)}."""
    reb = rebalance_rows(w["dates"], w["liquid"])
    price, D = w["price"], len(w["dates"])
    res = {}
    for n in LOOKBACKS:
        R = w["ranks"][n][reb]
        for kind in ("ls", "lo"):
            W = quintile_weights(R, kind)
            eq, to = simulate(price, reb, W, fee)
            res[(kind, n)] = (summary(eq, w["dates"], to), eq, delist_events(reb, W, w["last_row"], D))
    Wew = quintile_weights(np.where(w["liquid"][reb], 1.0, np.nan), "ew")
    eq, to = simulate(price, reb, Wew, fee)
    res[("ew", None)] = (summary(eq, w["dates"], to), eq, delist_events(reb, Wew, w["last_row"], D))
    b = btc_column(w["insts"])
    if b is not None:
        Wb = np.zeros((1, price.shape[1]))
        Wb[0, b] = 1.0
        eq, to = simulate(price, reb[:1], Wb, fee)
        res[("btc", None)] = (summary(eq, w["dates"], np.zeros(1)), eq, 0)
    return res


def random_ranks(liquid: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random percentile ranks (1..n)/n among each row's liquid pairs, NaN elsewhere."""
    out = np.full(liquid.shape, np.nan)
    for i, row in enumerate(liquid):
        idx = np.flatnonzero(row)
        out[i, idx] = (rng.permutation(len(idx)) + 1) / len(idx)
    return out


def random_control(w: dict, fee: float, runs: int = RUNS, seed: int = SEED) -> dict:
    """Sharpe of `runs` portfolios built from random ranks among the same liquid pairs on the same Mondays."""
    reb = rebalance_rows(w["dates"], w["liquid"])
    rng = np.random.default_rng(seed)
    out = {"ls": np.empty(runs), "lo": np.empty(runs)}
    for k in range(runs):
        R = random_ranks(w["liquid"][reb], rng)
        for kind in out:
            eq, _ = simulate(w["price"], reb, quintile_weights(R, kind), fee)
            s = pd.Series(eq, index=w["dates"]).dropna()
            out[kind][k] = stats(s, [], 1.0, periods=365, freq="D")["sharpe"]
    return out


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


def study(long: pd.DataFrame, label: str, control: bool = True) -> dict:
    out, engine, msgs = run_signal(long)
    w = to_wide(long, out)
    reb = rebalance_rows(w["dates"], w["liquid"])
    n_liq = w["liquid"][reb].sum(axis=1)
    print(f"\n{label}")
    print(f"   {long.index.get_level_values('instrument').nunique()} instruments, {len(long):,} pair-days; "
          f"Weir engine: {engine}")
    print("   Weir runtime warnings: " + ("; ".join(m[:120] + "..." for m in msgs) if msgs else "none (W0901 quiet)"))
    print(f"   {len(reb)} weekly rebalances, {w['dates'][reb[0]]:%Y-%m-%d} to {w['dates'][reb[-1]]:%Y-%m-%d}; "
          f"liquid pairs per rebalance: median {np.median(n_liq):.0f} (min {n_liq.min()}, max {n_liq.max()})")
    res = {fee: portfolios(w, fee) for fee in (FEE, 0.0)}
    ctl = random_control(w, FEE) if control else None
    for n in LOOKBACKS:
        print(f"   LOOKBACK {n} DAYS (skipping the latest day)")
        for kind in ("ls", "lo"):
            s, _, dl = res[FEE][(kind, n)]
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
    return {"res": res, "ctl": ctl, "engine": engine, "warnings": msgs}


def load_panel() -> pd.DataFrame:
    df = pd.read_csv(os.path.join(HERE, "data", "panel.csv.gz"), parse_dates=["date"])
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return df.set_index(["date", "instrument"]).sort_index()[["close", "quote_volume"]]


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

    print("\nSURVIVORSHIP BIAS: Sharpe with 0.1%/side costs, full universe -> survivors only (CAGR in brackets)")
    keys = [(k, n) for n in LOOKBACKS for k in ("ls", "lo")] + [("ew", None), ("btc", None)]
    for key in keys:
        a, b = full["res"][FEE].get(key), surv["res"][FEE].get(key)
        if a is None or b is None:
            continue
        name = NAMES[key[0]].split(" (")[0] + (f", L={key[1]}" if key[1] else "")
        a, b = a[0], b[0]
        print(f"   {name:<40} {a['sharpe']:+.2f} -> {b['sharpe']:+.2f}  ({a['cagr']:+.0f}%/yr -> {b['cagr']:+.0f}%/yr)")


if __name__ == "__main__":
    main()
