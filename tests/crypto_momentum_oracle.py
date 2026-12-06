"""The crypto-momentum study's original portfolio step, kept as the oracle for its `@portfolio` strategies.

Until design 0015's phase 5 the study simulated its portfolios with this pandas/numpy code (`simulate`),
written before Weir's portfolio broker and independent of it. The study now runs `@portfolio` strategies
(`study.momentum_portfolio`); the tests check that, with the five switches of design 0015 §7.1 set to this
code's assumptions (`study.PUBLISHED`), they reproduce it. `to_wide`, `rebalance_rows`, `quintile_weights`,
`simulate`, `delist_events` and `random_ranks` are the study's as published, moved here unchanged except for the
module-level constants they read. `portfolios` is adapted from the published one: it returns each portfolio's
raw equity, turnover and delisting count instead of the summary statistics.
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "case-studies", "crypto-momentum"))
from study import LOOKBACKS, MIN_PAIRS, QUINTILE  # noqa: E402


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


def random_ranks(liquid: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random percentile ranks (1..n)/n among each row's liquid pairs, NaN elsewhere."""
    out = np.full(liquid.shape, np.nan)
    for i, row in enumerate(liquid):
        idx = np.flatnonzero(row)
        out[i, idx] = (rng.permutation(len(idx)) + 1) / len(idx)
    return out


def portfolios(w: dict, fee: float) -> dict:
    """The published `study.portfolios`: {(kind, L or None): (equity, turnover, delist events)} on the wide
    data of `to_wide`, from the first rebalance; BTC bought at the first rebalance and held."""
    reb = rebalance_rows(w["dates"], w["liquid"])
    price, D = w["price"], len(w["dates"])
    res = {}
    for n in LOOKBACKS:
        R = w["ranks"][n][reb]
        for kind in ("ls", "lo"):
            W = quintile_weights(R, kind)
            eq, to = simulate(price, reb, W, fee)
            res[(kind, n)] = (eq, to, delist_events(reb, W, w["last_row"], D))
    Wew = quintile_weights(np.where(w["liquid"][reb], 1.0, np.nan), "ew")
    eq, to = simulate(price, reb, Wew, fee)
    res[("ew", None)] = (eq, to, delist_events(reb, Wew, w["last_row"], D))
    b = next((i for i, s in enumerate(w["insts"]) if s == "BTCUSDT"), None)
    if b is not None:
        Wb = np.zeros((1, price.shape[1]))
        Wb[0, b] = 1.0
        eq, to = simulate(price, reb[:1], Wb, fee)
        res[("btc", None)] = (eq, to, 0)
    return res
