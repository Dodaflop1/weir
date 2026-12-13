"""Design 0021, phase 1: capacity and liquidity in the Python reference engine.

- Compatibility: programs without ``capacity=`` keep their IR text,
  fingerprint, outputs, trades and snapshots (``capacity_compat.py``, a
  fixture written on main before LUC-104).
- Hand cases: §3.2's three examples and §6's list, each computed by hand from
  §3.1's formulas.
- The uncapped equality (§3.4): ``+inf`` volumes, and ``max_participation=None,
  k=0`` on positive volumes, give today's broker on the 18 shared columns, bit
  for bit.
- A random corpus (caps from 1% to 100%, ``k`` up to 0.1, lognormal volumes
  around the order sizes with planted zeros, NaNs, spikes and ``+inf``, both
  policies, limits, market-on-close, ticks, sleeves on panels), asserted to
  hold hundreds of capped entries, carried exits, rests finished by a
  market-on-close, partial reversals and two-exit bars. On it: batch == live
  (the Python stream, the live panel and ``backtest(live.log)``), the row
  schedule, causality, intra-bar causality (§3.6), snapshots split at random
  bars, §3.4's invariants, the P&L identity, the trade walk, and the replay of
  the live intents through a matcher written from §3.1 alone.
- Routing (phase 2: IR 15 text, ``save()``, ``engine="auto"`` picks Rust;
  ``tests/test_capacity_rust.py`` holds Rust's checks), W0405, W0912, W0913
  and the ``fill_bar`` warning.
- Planted bugs (§6), each caught by these checks, then reverted.
"""

import functools
import json
import math
import os
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

from test_guarantees import same  # noqa: E402
from test_live_panel import check_live  # noqa: E402
from test_panel_strategies import ohlc_panel, row_schedule  # noqa: E402
import weir  # noqa: E402
from weir import (Bool, Costs, Orders, Price, Ratio, Volume, WeirError, WeirWarning, ema, engine_py,  # noqa: E402
                  from_entry, lag, limit, load_state, notional, orders, panel, percent_of_equity, risk,
                  rolling_max, rolling_mean, rolling_min, units, where)
from weir.orders import Capacity, Strategy, delist_flags  # noqa: E402

N_SINGLE = int(os.environ.get("WEIR_CAPACITY_SINGLE", "40"))
N_PANEL = int(os.environ.get("WEIR_CAPACITY_PANEL", "24"))
STOP, TARGET, EXIT, REVERSE, CLOSE, REST = (engine_py.STOP, engine_py.TARGET, engine_py.EXIT, engine_py.REVERSE,
                                            engine_py.CLOSE, engine_py.REST)
SHARED = list(engine_py.BROKER_OUTPUTS[:18])


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return fn(*args, **kwargs)


# --- the corpus ------------------------------------------------------------------------------
def capacity_rules(seed, *, with_capacity=True, default_ref=False):
    """A random strategy's settings and rules: (rules, size, costs, policy, capacity or None)."""
    rng = np.random.default_rng(seed)
    policy = ["ignore", "reverse"][int(rng.integers(2))]
    level_kind = int(rng.integers(4))       # none, absolute, relative, mixed
    size = [units(int(rng.integers(5, 60))), notional(float(rng.choice([2_000, 8_000]))), percent_of_equity(30),
            risk(40.0)][int(rng.integers(4))]
    if size.mode == 3.0 and level_kind == 0:
        level_kind = 2
    costs = Costs(commission_pct=float(rng.choice([0.0, 0.05])), commission_per_unit=float(rng.choice([0.0, 0.01])),
                  commission_per_order=float(rng.choice([0.0, 1.0])), slippage=float(rng.choice([0.0, 0.2])))
    moc_kind = int(rng.integers(4))         # none, lag(flag), an open rule, True
    use_exit, use_limit = rng.integers(3) == 0, policy == "ignore" and rng.integers(3) == 0
    use_be = rng.integers(5) == 0
    frozen = bool(rng.integers(2))
    open_ref = int(rng.integers(4))         # the default (twice as likely), a rolling mean, a constant
    if default_ref:
        open_ref = 0
    cap = float(rng.choice([0.01, 0.05, 0.1, 0.25, 1.0]))
    k = float(rng.choice([0.0, 0.01, 0.05, 0.1]))
    fast, slow = int(rng.integers(2, 6)), int(rng.integers(6, 20))

    def rules(open: Price, high: Price, low: Price, close: Price, volume: Volume, sig: Ratio, flag: Bool) -> Orders:
        f, s = ema(close, fast), ema(close, slow)
        entry = where(sig != 0.0, sig, where((f > s) & (lag(f, 1) <= lag(s, 1)), 1.0, 0.0))
        stop = target = None
        if level_kind == 1:
            stop, target = rolling_min(low, slow), rolling_max(high, slow) * 1.01
        elif level_kind == 2:
            stop, target = from_entry(-0.006), from_entry(0.01)
        elif level_kind == 3:
            stop = from_entry(-0.005)
        kw = {}
        if moc_kind == 1:
            kw["exit_on_close"] = lag(flag, 1)
        elif moc_kind == 2:
            kw["exit_on_close"] = open < lag(close, 1)
        elif moc_kind == 3:
            kw["exit_on_close"] = True
        if use_exit:
            kw["exit"] = abs(close - f) / close > 0.006
        if use_limit:
            kw["entry_type"] = limit(close * (1.0 - sig * 0.002))
        if use_be:
            kw["breakeven"] = from_entry(-0.003)
        if with_capacity and open_ref == 2:
            kw["open_volume"] = rolling_mean(volume, 3)
        elif with_capacity and open_ref == 3:
            kw["open_volume"] = 400.0
        return Orders(entry=entry, stop=stop, target=target, when_in_position=policy, frozen=frozen, **kw)

    capacity = Capacity(None if cap == 1.0 and seed % 5 == 0 else cap, impact=k) if with_capacity else None
    return rules, size, costs, capacity


def cap_strategy(seed, *, sleeves=None, capital=None, capacity=None, with_capacity=True, name=None,
                 default_ref=False):
    rules, size, costs, drawn = capacity_rules(seed, with_capacity=with_capacity, default_ref=default_ref)
    return Strategy(rules, name or f"cap{seed}", size=size, costs=costs,
                    capital=100_000.0 if capital is None else capital, sleeves=sleeves,
                    capacity=capacity if capacity is not None else drawn)


def volumes(rng, n, scale):
    """Lognormal volumes around ``scale`` (so caps bind often), with planted zeros, NaNs, negatives, spikes and
    a few ``+inf``."""
    v = rng.lognormal(math.log(scale), 1.0, n)
    u = rng.random(n)
    v[u < 0.03] = 0.0
    v[(u >= 0.03) & (u < 0.05)] = np.nan
    v[(u >= 0.05) & (u < 0.06)] = -5.0
    v[(u >= 0.06) & (u < 0.08)] *= 50.0
    v[(u >= 0.08) & (u < 0.09)] = np.inf
    return v


def flipping(rng, n, p):
    out, last = np.zeros(n), 1.0
    for i in np.flatnonzero(rng.random(n) < p):
        last = -last if rng.random() < 0.7 else last
        out[i] = last
    return out


def ohlc(T, seed, tick=None, nan_rate=0.0):
    """Random OHLC around 100 with gaps; integer walks over 1024, or on a tick grid."""
    rng = np.random.default_rng(seed)
    close = np.maximum(np.cumsum(rng.integers(-600, 601, T)) + 102_400, 20_000) / 1024.0
    gap = np.where(rng.random(T) < 0.05, rng.integers(-900, 901, T) / 1024.0, 0.0)
    open_ = np.maximum(np.r_[close[:1], close[:-1]] + gap, 10.0)
    high = np.maximum(open_, close) + rng.integers(0, 400, T) / 1024.0
    low = np.minimum(open_, close) - rng.integers(0, 400, T) / 1024.0
    if tick:
        open_, high, low, close = (np.round(x / tick) * tick for x in (open_, high, low, close))
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close},
                      index=pd.date_range("2024-01-01", periods=T, freq="5min", tz="UTC"))
    if nan_rate:
        df.loc[rng.random(T) < nan_rate, ["open", "high", "low", "close"]] = np.nan
    return df


def single_data(seed):
    rng = np.random.default_rng(30_000 + seed)
    df = ohlc(int(rng.choice([400, 800])), 30_000 + seed, nan_rate=0.01 * (seed % 3))
    df["volume"] = volumes(rng, len(df), float(rng.choice([50.0, 200.0, 2_000.0])))
    df["sig"] = flipping(rng, len(df), float(rng.choice([0.2, 0.4])))
    df["flag"] = (rng.random(len(df)) < 0.3).astype(float)
    return df


def panel_data(seed):
    rng = np.random.default_rng(40_000 + seed)
    df = ohlc_panel(40_000 + seed, T=int(rng.choice([120, 240])))
    df["volume"] = volumes(rng, len(df), float(rng.choice([50.0, 200.0, 2_000.0])))
    df["sig"] = flipping(rng, len(df), float(rng.choice([0.2, 0.4])))
    df["flag"] = (rng.random(len(df)) < 0.3).astype(float)
    return df


def tick_of(seed):
    """A third of the corpus on a tick grid: 1/64 (exact in binary) and 0.01 (not, so 0002's snap of the impact's
    ticks matters: LUC-108's review found a no-snap mutation only on 0.01)."""
    return [None, None, 1 / 64, None, None, 0.01][seed % 6]


@functools.lru_cache(maxsize=None)
def single_corpus():
    out = []
    for seed in range(N_SINGLE):
        df = single_data(seed)
        t = tick_of(seed)
        if t:
            for c in ("open", "high", "low", "close"):
                df[c] = np.round(df[c] / t) * t
        s = cap_strategy(seed) if not t else ticked(cap_strategy(seed), t)
        out.append((seed, s, df, quiet(s.backtest, df, engine="python")))
    return out


def ticked(s, tick):
    """``s``'s rules with OHLC on a tick grid."""
    P = Price(tick=tick)

    def rules(open: P, high: P, low: P, close: P, volume: Volume, sig: Ratio, flag: Bool) -> Orders:
        return s.fn(open, high, low, close, volume, sig, flag)

    return Strategy(rules, s.name + "_ticked", size=s.size, costs=Costs(commission_pct=s.costs.commission_pct,
                    commission_per_order=s.costs.commission_per_order, slippage_ticks=int(s.costs.slippage > 0)),
                    capital=s.capital, sleeves=s.sleeves, capacity=s.capacity)


@functools.lru_cache(maxsize=None)
def panel_corpus():
    out, seed = [], 0
    while len(out) < N_PANEL:
        df = panel_data(seed)
        n = df.index.get_level_values(1).nunique()
        if n:
            s = cap_strategy(seed, sleeves=n, capital=25_000.0 * n)
            out.append((seed, s, df, quiet(s.backtest, df, engine="python")))
        seed += 1
    return out


# --- checks shared by the tests and the planted bugs ------------------------------------------
def comm(s, q, px) -> float:
    c = s.costs
    a = abs(q)
    return ((a * s.size.point_value) * px) * (c.commission_pct / 100.0) + a * c.commission_per_unit \
        + c.commission_per_order


def w_open_of(s, b):
    """The open reference each bar's open fills read (D1): the open reference output one bar back."""
    if s.capacity.open_from == "fill_bar":
        return b["volume"].to_numpy()
    return np.r_[np.nan, b["open_volume"].to_numpy()[:-1]]


def budget(cap, w):
    with np.errstate(invalid="ignore"):
        return np.where(w > 0.0, np.where(w == np.inf, np.inf, cap * np.where(w == np.inf, 1.0, w)), 0.0)


def invariant_failures(s, res, delisted=None) -> list:
    """§3.4 on every bar, the P&L identity with partial exits, and the trade walk. ``delisted``: one flag per bar
    (a sleeve's delisting bar, whose close is forced)."""
    b, t = res.bars, res.trades
    cap = s._capacity_params[0]
    bad = []
    n = len(b)
    pos, nxt_entry, nxt_exit = (b[c].to_numpy() for c in ("position", "next_entry", "next_exit"))
    req, got = b["entry_req"].to_numpy(), b["entry_qty"].to_numpy()
    x1, x2, q1, q2 = (b[c].to_numpy() for c in ("exit_price", "exit2_price", "exit_qty", "exit2_qty"))
    r1, r2 = b["exit_reason"].to_numpy(), b["exit2_reason"].to_numpy()
    stop, target = b["stop"].to_numpy(), b["target"].to_numpy()
    w_bar, w_open = b["volume"].to_numpy(), w_open_of(s, b)
    filled = np.nan_to_num(np.abs(got)) + np.nan_to_num(np.abs(q1)) * ~np.isnan(x1) \
        + np.nan_to_num(np.abs(q2)) * ~np.isnan(x2)
    forced = np.zeros(n, bool) if delisted is None else (np.asarray(delisted) == 1.0)
    limit_ = np.maximum(budget(cap, w_open), budget(cap, w_bar))
    over = (filled > limit_ * (1 + 1e-12) + 1e-9) & ~forced
    if over.any():
        bad.append(f"bar {int(np.flatnonzero(over)[0])}: {filled[over][0]!r} units filled, budget {limit_[over][0]!r}")
    e = ~np.isnan(got)
    if (np.isnan(req[e]) | (np.abs(got[e]) > np.abs(req[e])) | (np.sign(got[e]) != np.sign(req[e]))).any():
        bad.append("an entry filled more than requested, or on the other side")
    for slot_px, slot_q in ((x1, q1), (x2, q2)):
        if (~np.isnan(slot_px) & np.isnan(slot_q)).any():
            bad.append("an exit fill without its quantity")
    # a bar whose exit left part of its position starts a rest: brackets off, an exit pending, no entry until flat
    resting = np.zeros(n, bool)
    before = np.r_[0.0, pos[:-1]]
    for i in np.flatnonzero(~np.isnan(q1) | ~np.isnan(q2)):
        p, partial = before[i], False
        events = ([("x", q1[i])] if r1[i] != CLOSE and not np.isnan(q1[i]) else []) + \
            ([("e", got[i])] if e[i] else []) + ([("x", q1[i])] if r1[i] == CLOSE and not np.isnan(q1[i]) else []) + \
            ([("x", q2[i])] if not np.isnan(q2[i]) else [])
        for kind, q in events:
            if kind == "e":
                p = q
            else:
                partial = partial or p + q != 0.0
                p = p + q
        resting[i] = partial and pos[i] != 0.0
    if (resting & ~((nxt_exit == 1.0) & np.isnan(stop) & np.isnan(target))).any():
        bad.append("a rest without its pending exit, or with a bracket active")
    valid = ~b[["open", "high", "low", "close"]].isna().any(axis=1).to_numpy() if "open" in b else None
    rest_open = False
    for i in range(n):
        if rest_open and e[i]:
            bad.append(f"bar {i}: an entry filled while an exit was in progress")
            break
        if valid is not None and not valid[i]:
            continue
        if resting[i]:
            rest_open = True
        if pos[i] == 0.0:
            rest_open = False
        if rest_open and nxt_entry[i] != 0.0 and np.isnan(b["entry_limit"].iloc[i]):
            bad.append(f"bar {i}: a market entry placed while an exit was in progress")
            break
    # REST names no trade; a trade's exit quantities add up to its entry quantity
    if (t["reason"] == "rest").any():
        bad.append("a trade named `rest`")
    closed, _ = orders.walk_trades(*(b[c].to_numpy() for c in orders._TRADE_COLUMNS),
                                   *(b[c].to_numpy() for c in orders._EXIT_QTY_COLUMNS))
    for tr in closed:
        total = sum(abs(f[4]) for f in tr["fills"])
        want = abs(got[tr["entry_bar"]])
        if not math.isclose(total, want, rel_tol=1e-12, abs_tol=1e-12):
            bad.append(f"trade at bar {tr['entry_bar']}: exits total {total!r}, entry {want!r}")
            break
    # the P&L identity: cash = capital + closed trades' P&L + the open trade's exits - its entry commission
    open_part = 0.0
    if res.open_trade is not None:
        ot = res.open_trade
        open_part = -comm(s, ot["qty"], ot["entry_price"])
        _, cur = orders.walk_trades(*(b[c].to_numpy() for c in orders._TRADE_COLUMNS),
                                    *(b[c].to_numpy() for c in orders._EXIT_QTY_COLUMNS))
        if cur is not None:
            open_part += sum(f[3] for f in cur["fills"])
    want = res.capital + t["pnl"].sum() + open_part
    if n and not math.isclose(b["cash"].iloc[-1], want, rel_tol=1e-9, abs_tol=1e-6):
        bad.append(f"cash {b['cash'].iloc[-1]!r} != capital + trade P&L {want!r}")
    if (r1[np.isnan(x1) & np.isnan(q1)] != 0.0).any() or (r2[np.isnan(x2) & np.isnan(q2)] != 0.0).any():
        bad.append("an exit reason in an empty slot")
    return bad


def with_ohlc(res, df):
    """``res.bars`` with the data's OHLC beside it (for the invariants' skipped bars)."""
    b = res.bars.copy()
    for c in ("open", "high", "low", "close"):
        b[c] = df[c].to_numpy()
    return b


def corpus_counts(results) -> dict:
    c = {"capped entries": 0, "carried exits": 0, "rest then close": 0, "partial reversals": 0,
         "two-exit bars": 0, "starved": 0}
    for res in results:
        b = res.bars
        req, got = b["entry_req"].to_numpy(), b["entry_qty"].to_numpy()
        c["capped entries"] += int((~np.isnan(req) & (req != 0) & (np.nan_to_num(np.abs(got)) < np.abs(req))).sum())
        c["carried exits"] += int(((b["exit_reason"] == REST) | (b["exit2_reason"] == REST)).sum())
        c["rest then close"] += int(((b["exit_reason"] == REST) & (b["exit2_reason"] == CLOSE)).sum())
        c["partial reversals"] += int(((b["exit_reason"] == REVERSE) & (b["position"] != 0.0)
                                       & b["entry_price"].isna() & b["exit2_price"].isna()).sum())
        c["two-exit bars"] += int(b["exit2_price"].notna().sum())
        c["starved"] += res.capacity["starved"]
    return c


def live_bars(s, df):
    """The Python stream, one bar per update: the padded columns, in ``bar_columns`` order."""
    live = s.live(engine="python")
    names = [n for n, _ in s.inputs]
    steps = [live.update(**{n: row[n] for n in names}) for row in df[names].to_dict("records")]
    return steps, np.array([[st.values[c] for c in s.bar_columns] for st in steps])


def matrix(res):
    return res.bars[list(res.strategy.bar_columns)].to_numpy()


# --- an independent replay, written from §3.1 alone ---------------------------------------------
def capacity_replay(s, df, steps):
    """Each bar's fills from the previous step's intents and the bar's data,
    written from design 0021 §3.1 without the broker's code: market orders
    at the open (``max_qty`` caps them; an entry's requested size is the one
    the live step reports, ``entry_req``), stops and targets on TradingView's
    path with ``participation`` times the bar's volume, a market-on-close at
    the close (forced on a delisting bar), the impact ``price * k *
    sqrt(u / W)`` on the bar's running total. Unticked, no limits, no
    breakeven. Returns, per bar, a list of (kind, qty, price)."""
    o, h, l, c, v = (df[k].to_numpy() for k in ("open", "high", "low", "close", "volume"))
    cap, k, _ = s._capacity_params
    adv = s.costs.slippage + s.costs.half_spread
    pos, out, working = 0.0, [], []

    def imp(px, u, W):
        p = u / W if 0.0 < W < math.inf else (0.0 if W == math.inf else 1.0)
        return px * (k * math.sqrt(p))

    def room(B, u):
        return max(0.0, B - u)

    for t in range(len(o)):
        fills = []
        if np.isnan([o[t], h[t], l[t], c[t]]).any():  # no trading; the orders stay, with this bar's reference
            out.append(fills)
            working = steps[t].intents
            continue
        u = 0.0
        W_open = steps[t - 1].values["open_volume"] if t else math.nan
        B_bar = (math.inf if v[t] == math.inf else cap * v[t]) if v[t] > 0.0 else 0.0
        market = [x for x in working if x["type"] == "market"]
        if market and market[0]["reason"] == "entry":
            m = market[0]
            if pos != 0.0:  # the reversal's close leg
                q = -math.copysign(min(abs(pos), room(m["max_qty"], u)), pos)
                if q != 0.0:
                    u += abs(q)
                    fills.append(("reverse", q, o[t] + math.copysign(1.0, q) * (adv + imp(o[t], u, W_open))))
                    pos += q
            if pos == 0.0:
                r = steps[t].values["entry_req"]
                if not math.isnan(r) and r != 0.0:
                    q = math.copysign(min(abs(r), room(m["max_qty"], u)), r)
                    if q != 0.0:
                        u += abs(q)
                        fills.append(("entry", q, o[t] + math.copysign(1.0, q) * (adv + imp(o[t], u, W_open))))
                        pos = q
        elif market:
            m = market[0]
            q = -math.copysign(min(abs(pos), room(m["max_qty"], u)), pos)
            if q != 0.0:
                u += abs(q)
                fills.append(("exit", q, o[t] + math.copysign(1.0, q) * (adv + imp(o[t], u, W_open))))
                pos += q
        elif working and pos != 0.0:
            levels = [x for x in working if x["reason"] in ("stop", "target")]
            hit = None
            for x in levels:  # a gap through a level fills at the open
                sells_low = (x["type"] == "stop") == (x["side"] < 0)
                if (o[t] <= x["price"]) if sells_low else (o[t] >= x["price"]):
                    hit = (o[t], x, W_open, levels[0]["participation"] * W_open if W_open > 0 else 0.0)
                    break
            if hit is None:
                path = [o[t], h[t], l[t]] if (h[t] - o[t]) < (o[t] - l[t]) else [o[t], l[t], h[t]]
                for a, b_ in zip(path, path[1:]):
                    cand = [x for x in levels if min(a, b_) <= x["price"] <= max(a, b_)]
                    if cand:
                        x = min(cand, key=lambda x: abs(x["price"] - a))
                        hit = (x["price"], x, v[t], B_bar)
                        break
            if hit:
                px, x, W, B = hit
                if W == math.inf:
                    B = math.inf
                q = -math.copysign(min(abs(pos), room(B, u)), pos)
                if q != 0.0:
                    u += abs(q)
                    fills.append((x["reason"], q, px + math.copysign(1.0, q) * (adv + imp(px, u, W))))
                    pos += q
        if steps[t].on_close and pos != 0.0:
            forced = steps[t].values.get("_delist", 0.0) == 1.0
            q = -pos if forced else -math.copysign(min(abs(pos), room(B_bar, u)), pos)
            if q != 0.0:
                u += abs(q)
                fills.append(("close", q, c[t] + math.copysign(1.0, q) * (adv + imp(c[t], u, v[t]))))
                pos += q
        out.append(fills)
        working = steps[t].intents
    return out


def replay_failures(s, df, steps) -> list:
    if s.size.mode == 3.0 or any(st.values["entry_limit"] == st.values["entry_limit"] for st in steps):
        return []
    got = capacity_replay(s, df, steps)
    for t, (mine, st) in enumerate(zip(got, steps)):
        want = [(f["kind"], f["qty"], f["price"]) for f in st.expected_fills]
        want = [("rest" if kind == "rest" else kind, q, px) for kind, q, px in want]
        mine = [("rest" if kind == "exit" and any(w[0] == "rest" for w in want) else kind, q, px)
                for kind, q, px in mine]
        if len(mine) != len(want) or any(a[0] != b[0] or not math.isclose(a[1], b[1], rel_tol=1e-12, abs_tol=1e-12)
                                         or not math.isclose(a[2], b[2], rel_tol=1e-12) for a, b in zip(mine, want)):
            return [f"replay: bar {t}: {mine} != {want}"]
    return []


# --- the tests ---------------------------------------------------------------------------------
class Corpus(unittest.TestCase):
    def test_the_corpus_is_not_vacuous(self):
        c = corpus_counts([r for *_, r in single_corpus()] + [r for *_, r in panel_corpus()])
        print(f"\ncapacity corpus: {c}")
        self.assertGreaterEqual(c["capped entries"], 300)
        self.assertGreaterEqual(c["carried exits"], 300)
        self.assertGreaterEqual(c["rest then close"], 20)
        self.assertGreaterEqual(c["partial reversals"], 20)
        self.assertGreaterEqual(c["two-exit bars"], 100)
        self.assertGreaterEqual(c["starved"], 50)


class SingleInstrument(unittest.TestCase):
    def test_invariants(self):
        for seed, s, df, res in single_corpus():
            with self.subTest(seed=seed):
                res2 = orders.Result(with_ohlc(res, df), s)
                self.assertEqual(invariant_failures(s, res2), [])

    def test_batch_equals_live(self):
        for seed, s, df, res in single_corpus()[:16]:
            _, live = quiet(live_bars, s, df)
            with self.subTest(seed=seed):
                self.assertTrue(same(live, matrix(res)))

    def test_live_intents_replay_the_fills(self):
        checked = 0
        for seed, s, df, res in single_corpus():
            if tick_of(seed):
                continue
            steps, _ = quiet(live_bars, s, df)
            with self.subTest(seed=seed):
                self.assertEqual(replay_failures(s, df, steps), [])
            checked += s.size.mode != 3.0
        self.assertGreater(checked, 8)

    def test_warmup_and_snapshots_split_anywhere(self):
        rng = np.random.default_rng(1)
        for seed, s, df, res in single_corpus()[:12]:
            k = int(rng.integers(1, len(df)))
            live = s.live(engine="python")
            quiet(live.warmup, df.iloc[:k])
            again = load_state(s, live.state_bytes(), engine="python")
            rest = quiet(again.warmup, df.iloc[k:])
            with self.subTest(seed=seed, k=k):
                self.assertTrue(same(matrix(rest), matrix(res)[k:]))

    def test_causality(self):
        rng = np.random.default_rng(2)
        for seed, s, df, res in single_corpus()[:16]:
            if tick_of(seed):
                continue
            cut = int(rng.integers(0, len(df)))
            noisy = perturb(df, np.arange(len(df)) > cut, np.random.default_rng(seed))
            with self.subTest(seed=seed):
                self.assertTrue(same(matrix(quiet(s.backtest, noisy, engine="python"))[: cut + 1],
                                     matrix(res)[: cut + 1]))

    def test_intra_bar_causality(self):
        checked = intra_bar_check(single_corpus())
        self.assertGreater(checked, 200)

    def test_fill_bar_breaks_intra_bar_causality(self):
        cases = []
        for seed, s, df, _ in single_corpus()[:12]:
            fb = Strategy(s.fn, s.name + "_fb", size=s.size, costs=s.costs, capital=s.capital,
                          capacity=Capacity(s.capacity.max_participation, impact=s.capacity.impact,
                                            open_from="fill_bar"))
            cases.append((seed, fb, df, quiet(fb.backtest, df, engine="python")))
        with self.assertRaises(AssertionError):
            intra_bar_check(cases)


def perturb(df, rows, rng):
    """``df`` with random new high, low, close and volume on ``rows`` (the open kept), still consistent."""
    noisy = df.copy()
    m = int(rows.sum())
    o = noisy.loc[rows, "open"].to_numpy()
    c = o * (1.0 + 0.02 * (rng.random(m) - 0.5))
    noisy.loc[rows, "close"] = c
    noisy.loc[rows, "high"] = np.maximum(o, c) * (1.0 + 0.01 * rng.random(m))
    noisy.loc[rows, "low"] = np.minimum(o, c) * (1.0 - 0.01 * rng.random(m))
    noisy.loc[rows, "volume"] = rng.lognormal(5.0, 2.0, m)
    noisy.loc[rows, "sig"] = flipping(rng, m, 0.5)
    noisy.loc[rows, "flag"] = (rng.random(m) < 0.5).astype(float)
    return noisy


def open_fills(b, t):
    """The fills at bar ``t``'s open, quantity and price: those of a bar after a pending market order (whose first
    phase is wholly at the open)."""
    keep = ["entry_req", "entry_qty", "entry_price"]
    if b["exit_reason"].iloc[t] != CLOSE:
        keep += ["exit_price", "exit_reason", "exit_qty", "trade_pnl"]
    return b[keep].iloc[t].to_numpy(dtype=float)


def intra_bar_check(cases) -> int:
    """§3.6: change bar t's high, low, close and volume (and every later bar): the fills at t's open don't move."""
    checked = 0
    for seed, s, df, res in cases:
        b = res.bars
        rng = np.random.default_rng(seed)
        prev_market = ((b["next_entry"] != 0.0) & b["entry_limit"].isna()) | (b["next_exit"] == 1.0)
        valid = ~df[["open", "high", "low", "close"]].isna().any(axis=1)
        cand = [t for t in range(1, len(b)) if prev_market.iloc[t - 1] and valid.iloc[t] and valid.iloc[t - 1]]
        for t in rng.permutation(cand)[:12]:
            if tick_of(seed):
                continue
            noisy = perturb(df, np.arange(len(df)) >= t, rng)
            other = quiet(s.backtest, noisy, engine="python").bars
            assert same(open_fills(other, t), open_fills(b, t)), f"seed {seed}, bar {t}: a fill at the open moved"
            checked += 1
    return checked


class Panels(unittest.TestCase):
    def test_invariants_and_delistings(self):
        for seed, s, df, res in panel_corpus():
            g = panel.grid(panel.from_long(df, {}))
            flags = delist_flags(g)
            for name in res.instruments:
                rows = res._rows[name]
                one = res[name]
                with self.subTest(seed=seed, name=name):
                    self.assertEqual(invariant_failures(s, one, flags[rows]), [])
                    c = df["close"].to_numpy()[rows]
                    if flags[rows[-1]] and not np.isnan(c[-1]) and not np.isnan(df["open"].to_numpy()[rows][-1]):
                        self.assertEqual(one.bars["position"].iloc[-1], 0.0, "a delisted sleeve holds a position")

    def test_batch_equals_live_and_backtest_of_the_log(self):
        cases = [(seed, s, df) for seed, s, df, _ in panel_corpus()[:12]]
        self.assertEqual(quiet(check_live, cases, "python"), [])

    def test_the_row_schedule(self):
        for seed, s, df, res in panel_corpus()[:12]:
            with self.subTest(seed=seed):
                self.assertTrue(same(res.bars[list(s.output_names)].to_numpy().T, quiet(row_schedule, s, df)))

    def test_each_sleeve_alone(self):
        """A sleeve with no delisting equals its instrument run alone with the same capacity."""
        checked = 0
        for seed, s, df, res in panel_corpus()[:12]:
            g = panel.grid(panel.from_long(df, {}))
            flags = delist_flags(g)
            alone = cap_strategy(seed, capital=s.sleeve)
            for name in res.instruments:
                rows = res._rows[name]
                if flags[rows].any():
                    continue
                one = df.iloc[rows].droplevel(1)
                with self.subTest(seed=seed, name=name):
                    mine, other = res[name].bars, quiet(alone.backtest, one, engine="python").bars
                    cols = list(engine_py.BROKER_OUTPUTS)
                    self.assertTrue(same(mine[cols].to_numpy(), other[cols].to_numpy()))
                checked += 1
        self.assertGreater(checked, 5)


class UncappedEquality(unittest.TestCase):
    """§3.4: a capacity that never binds is today's broker on the 18 shared columns, bit for bit."""

    def check(self, volume_of, capacity_of):
        n = 0
        for seed in range(N_SINGLE):
            df = single_data(seed)
            df["volume"] = volume_of(df)
            t = tick_of(seed)
            base = cap_strategy(seed, with_capacity=False)
            capped = cap_strategy(seed, capacity=capacity_of(seed), default_ref=True)
            if t:
                for c in ("open", "high", "low", "close"):
                    df[c] = np.round(df[c] / t) * t
                base, capped = ticked(base, t), ticked(capped, t)
            a, b = quiet(base.backtest, df, engine="python"), quiet(capped.backtest, df, engine="python")
            with self.subTest(seed=seed):
                self.assertTrue(same(a.bars[SHARED].to_numpy(), b.bars[SHARED].to_numpy()))
                cols = ["entry_bar", "exit_bar", "side", "qty", "entry_price", "exit_price", "reason", "pnl"]
                pd.testing.assert_frame_equal(a.trades[cols], b.trades[cols])
                self.assertTrue((b.bars["impact"] == 0.0).all())
                self.assertEqual(full_exit_failures(b.bars), [])
            n += len(a.trades)
        self.assertGreater(n, 500)

    def test_infinite_volumes(self):
        self.check(lambda df: np.full(len(df), np.inf), lambda seed: Capacity(float([0.01, 0.1, 1.0][seed % 3]),
                                                                               impact=0.05))

    def test_no_cap_and_no_impact_on_positive_volumes(self):
        self.check(lambda df: np.full(len(df), 7.0), lambda seed: Capacity(None, impact=0.0))

    def test_nan_volume_on_the_bars_without_prices(self):
        """A bar with a NaN price makes no decision, so its volume (NaN here) is never an order's reference: an
        order pending across it reads its decision bar's."""
        def gaps(value):
            def volume_of(df):
                v = np.full(len(df), value)
                v[df[["open", "high", "low", "close"]].isna().any(axis=1).to_numpy()] = np.nan
                return v
            return volume_of

        self.check(gaps(7.0), lambda seed: Capacity(None, impact=0.0))
        self.check(gaps(np.inf), lambda seed: Capacity(0.1, impact=0.05))
        self.assertGreater(sum(single_data(seed)["open"].isna().sum() for seed in range(N_SINGLE)), 50)


def full_exit_failures(b) -> list:
    """Uncapped, every exit closes the whole position: bar by bar, in the order of its fills (an exit at the open,
    the entry, a market-on-close), each exit quantity is minus the position before it."""
    pos, got = b["position"].to_numpy(), b["entry_qty"].to_numpy()
    q1, q2, r1 = b["exit_qty"].to_numpy(), b["exit2_qty"].to_numpy(), b["exit_reason"].to_numpy()
    bad = []
    for i in np.flatnonzero(~np.isnan(q1) | ~np.isnan(q2)):
        p = pos[i - 1] if i else 0.0
        events = ([q1[i]] if r1[i] != CLOSE and not np.isnan(q1[i]) else []) + \
            ([("e", got[i])] if not np.isnan(got[i]) else []) + \
            ([q1[i]] if r1[i] == CLOSE and not np.isnan(q1[i]) else []) + ([q2[i]] if not np.isnan(q2[i]) else [])
        for ev in events:
            if isinstance(ev, tuple):
                p = ev[1]
            elif ev != -p:
                bad.append(f"bar {i}: an exit of {ev!r} with {p!r} held")
            else:
                p = 0.0
    return bad


class Sweeps(unittest.TestCase):
    """A capacity strategy in ``weir.sweep`` (design 0017): each row's stats equal its own backtest's, so the
    sweep pairs partial exits into trades as ``Result.trades`` does (§3.3)."""

    def check(self, seed, df, sleeves=None):
        def make(k, cap):
            return cap_strategy(seed, sleeves=sleeves, capital=None if sleeves is None else 25_000.0 * sleeves,
                                capacity=Capacity(cap, impact=k))

        sw = quiet(weir.sweep, make, df, grid={"k": [0.0, 0.05], "cap": [0.05, 1.0]}, workers=1, engine="python",
                   freq=None)
        for i, row in enumerate(sw.settings):
            st = quiet(make(**row).backtest, df, engine="python").stats(sw.periods, None)
            with self.subTest(seed=seed, row=i):
                for key in ("trades", "return_pct", "win_rate_pct", "profit_factor", "sharpe"):
                    self.assertTrue(same(np.array([sw.table.at[i, key]], dtype=float),
                                         np.array([st[key]], dtype=float)), key)

    def test_one_instrument(self):
        for seed in (1, 4, 7):
            self.check(seed, single_data(seed))

    def test_a_panel(self):
        seed, s, df, _ = panel_corpus()[3]
        self.check(seed, df, s.sleeves)


# --- hand cases (§3.2 and §6) ---------------------------------------------------------------------
def hand_strategy(size, *, cap=0.1, k=0.0, policy="ignore", tick=None, sleeves=None, open_from="decision",
                  costs=None, entry_limit=False):
    """Entries from ``sig``, exits from ``ex``, an absolute stop from ``stp`` (NaN keeps it), a market-on-close
    from ``moc`` (read one bar back, so it is known before the close: the data holds it one row early)."""
    P = Price if tick is None else Price(tick=tick)

    def rules(open: P, high: P, low: P, close: P, volume: Volume, sig: Ratio, ex: Bool, stp: P, moc: Bool,
              lim: P) -> Orders:
        kw = {"entry_type": limit(lim)} if entry_limit else {}
        return Orders(entry=sig, exit=ex, stop=stp, exit_on_close=lag(moc, 1), when_in_position=policy, **kw)

    return Strategy(rules, "hand", size=size, costs=costs or Costs(), capital=1_000_000.0, sleeves=sleeves,
                    capacity=Capacity(cap, impact=k, open_from=open_from))


def hand_frame(rows, tick=None):
    """``rows``: dicts with open/high/low/close/volume and optional sig, ex, stp, moc (the market-on-close of the
    *next* row), lim."""
    cols = {c: [r.get(c, d) for r in rows] for c, d in
            (("open", None), ("high", None), ("low", None), ("close", None), ("volume", 1e9), ("sig", 0.0),
             ("ex", 0.0), ("stp", math.nan), ("moc", 0.0), ("lim", math.nan))}
    for c in ("high", "low", "close"):
        cols[c] = [x if x is not None else cols["open"][i] for i, x in enumerate(cols[c])]
    return pd.DataFrame(cols, index=pd.date_range("2024-01-01", periods=len(rows), freq="1min", tz="UTC"))


def bar(o, h=None, l=None, c=None, v=1e9, **kw):
    return {"open": o, "high": h if h is not None else o, "low": l if l is not None else o,
            "close": c if c is not None else o, "volume": v, **kw}


class Hand(unittest.TestCase):
    def run_(self, s, rows):
        return quiet(s.backtest, hand_frame(rows), engine="python").bars

    def test_a_capped_entry_on_a_cent_grid(self):
        """§3.2: 2,500 requested at $4.00, the decision bar traded 12,000, cap 10%, k = 0.02: 1,200 fill, impact
        4.00 * 0.02 * sqrt(0.1) = 0.0253 = 2.53 ticks, rounded up to 3: $4.03. The rest is cancelled."""
        s = hand_strategy(units(2500), k=0.02, tick=0.01)
        b = self.run_(s, [bar(4.0, v=12_000, sig=1.0), bar(4.0, 4.1, 3.95, 4.05, v=1_000_000), bar(4.05)])
        self.assertEqual(b["entry_req"].iloc[1], 2500.0)
        self.assertEqual(b["entry_qty"].iloc[1], 1200.0)
        self.assertEqual(b["entry_price"].iloc[1], 4.03)
        self.assertEqual(b["position"].iloc[2], 1200.0)
        self.assertEqual(b["next_entry"].iloc[1], 0.0)  # nothing carried
        self.assertAlmostEqual(b["impact"].iloc[1], 1200 * 0.03, places=12)

    def test_a_carried_stop(self):
        """§3.2: 1,200 held, the stop at $3.90 crossed inside a bar that trades 8,000: 800 fill at
        3.90 - 3.90 * 0.02 * sqrt(0.1), 400 carried; at the next open, $3.85, the rest's reference is the stop
        bar's 8,000: the 400 fill (u/W = 0.05) at 3.85 - 3.85 * 0.02 * sqrt(0.05), reason rest."""
        s = hand_strategy(units(1200), k=0.02)
        b = self.run_(s, [bar(4.0, sig=1.0, stp=3.90, v=1e12), bar(4.0, v=1e12, stp=3.90),
                          bar(4.0, 4.0, 3.80, 3.86, v=8_000),
                          bar(3.85, 3.9, 3.8, 3.88, v=10), bar(3.9)])
        # the entry at bar 1's open read bar 0's volume (1e12): 1200 * ... impact
        self.assertEqual(b["entry_qty"].iloc[1], 1200.0)
        stop_px = 3.90 - 3.90 * (0.02 * math.sqrt(800 / 8000))
        self.assertEqual(b["exit_price"].iloc[2], stop_px)
        self.assertEqual(b["exit_reason"].iloc[2], STOP)
        self.assertEqual(b["exit_qty"].iloc[2], -800.0)
        self.assertEqual(b["position"].iloc[2], 400.0)
        self.assertEqual(b["next_exit"].iloc[2], 1.0)
        self.assertTrue(math.isnan(b["stop"].iloc[2]))
        rest_px = 3.85 - 3.85 * (0.02 * math.sqrt(400 / 8000))
        self.assertEqual(b["exit_price"].iloc[3], rest_px)
        self.assertEqual(b["exit_reason"].iloc[3], REST)
        self.assertEqual(b["position"].iloc[3], 0.0)
        res = orders.Result(b, s)
        t = res.trades.iloc[0]
        self.assertEqual((t["reason"], t["exit_bar"], t["exit_fills"]), ("stop", 3, 2))
        self.assertEqual(t["exit_price"], (800 * stop_px + 400 * rest_px) / 1200)
        # the slot P&L: the entry commission only in the fill that brings the position to 0 (here 0)
        self.assertEqual(b["trade_pnl"].iloc[2], -800 * (stop_px - b["entry_price"].iloc[1]) * -1)

    def test_a_reversal_shares_the_budget(self):
        """§3.2: long 300, a sell pending, the decision bar traded 5,000, cap 10% (B = 500), k = 0.01, open $10:
        the close leg fills 300 at 10 - 10 * 0.01 * sqrt(300/5000); the short asks for 500 and gets the 200 left,
        at 10 - 10 * 0.01 * sqrt(500/5000)."""
        s = hand_strategy(units(500), k=0.01, policy="reverse")
        b = self.run_(s, [bar(10.0, v=3_000, sig=1.0), bar(10.0, v=1e12), bar(10.0, v=5_000, sig=-1.0),
                          bar(10.0, v=1e12), bar(10.0)])
        self.assertEqual(b["entry_qty"].iloc[1], 300.0)
        self.assertEqual(b["exit_price"].iloc[3], 10.0 - 10.0 * (0.01 * math.sqrt(300 / 5000)))
        self.assertEqual(b["exit_reason"].iloc[3], REVERSE)
        self.assertEqual(b["entry_req"].iloc[3], -500.0)
        self.assertEqual(b["entry_qty"].iloc[3], -200.0)
        self.assertEqual(b["entry_price"].iloc[3], 10.0 - 10.0 * (0.01 * math.sqrt(500 / 5000)))
        self.assertEqual(b["position"].iloc[3], -200.0)

    def test_a_partial_reversal_cancels_the_entry(self):
        s = hand_strategy(units(500), policy="reverse")
        b = self.run_(s, [bar(10.0, v=1e12, sig=1.0), bar(10.0, v=1e12), bar(10.0, v=2_000, sig=-1.0),
                          bar(10.0, v=1e12), bar(10.0, v=1e12), bar(10.0)])
        self.assertEqual(b["exit_qty"].iloc[3], -200.0)
        self.assertEqual(b["position"].iloc[3], 300.0)
        self.assertTrue(math.isnan(b["entry_qty"].iloc[3]))
        self.assertEqual(b["entry_req"].iloc[3], -500.0)
        self.assertEqual(b["next_entry"].iloc[3], 0.0)
        self.assertEqual(b["exit_reason"].iloc[4], REST)
        self.assertEqual(b["position"].iloc[4], 0.0)

    def test_a_rest_over_three_bars_with_a_market_on_close_on_the_second(self):
        """Exit 1,000 with budgets of 300 per bar: 300 at the exit's open, 300 at the next open (rest), the
        market-on-close takes 300 more of that bar's own volume (whose budget is 600: 300 left), and the last
        100 at the third open."""
        s = hand_strategy(units(1000))
        b = self.run_(s, [bar(10.0, v=1e12, sig=1.0), bar(10.0, v=3_000, ex=1.0), bar(10.0, v=3_000, moc=1.0),
                          bar(10.0, v=6_000), bar(10.0, v=3_000), bar(10.0)])
        self.assertEqual(list(b["exit_reason"].iloc[2:5]), [EXIT, REST, REST])
        self.assertEqual(list(b["exit_qty"].iloc[2:5]), [-300.0, -300.0, -100.0])
        self.assertEqual(b["exit2_reason"].iloc[3], CLOSE)
        self.assertEqual(b["exit2_qty"].iloc[3], -300.0)
        self.assertEqual(list(b["position"].iloc[2:5]), [700.0, 100.0, 0.0])
        t = orders.Result(b, s).trades.iloc[0]
        self.assertEqual((t["reason"], t["exit_fills"], t["exit_bar"]), ("exit", 4, 4))

    def test_the_entry_commission_is_in_the_last_slot(self):
        """§3.3: each slot holds its own fill's P&L, and the entry commission is subtracted in the slot of the fill
        that brings the position to 0. Flat prices and $1 an order: -1 per partial exit, -2 for the last."""
        s = hand_strategy(units(1000), costs=Costs(commission_per_order=1.0))
        b = self.run_(s, [bar(10.0, v=1e12, sig=1.0), bar(10.0, v=3_000, ex=1.0), bar(10.0, v=3_000, moc=1.0),
                          bar(10.0, v=6_000), bar(10.0, v=3_000), bar(10.0)])
        self.assertEqual(list(b["trade_pnl"].iloc[2:5]), [-1.0, -1.0, -2.0])
        self.assertEqual(b["exit2_pnl"].iloc[3], -1.0)
        self.assertEqual(orders.Result(b, s).trades["pnl"].iloc[0], -5.0)

    def test_a_limit_entry_capped_at_its_limit(self):
        """A buy limit at 9.5 touched inside the bar is capped by that bar's own volume."""
        s = hand_strategy(units(1000), k=0.04, entry_limit=True)
        b = self.run_(s, [bar(10.0, v=1e12, sig=1.0, lim=9.5), bar(10.0, 10.1, 9.4, 9.8, v=4_000), bar(9.8)])
        self.assertEqual(b["entry_qty"].iloc[1], 400.0)
        self.assertEqual(b["entry_price"].iloc[1], 9.5 + 9.5 * (0.04 * math.sqrt(0.1)))
        self.assertEqual(b["next_entry"].iloc[1], 0.0)  # the rest is cancelled

    def test_a_stop_on_a_bar_with_no_volume_carries(self):
        """No fill on the stop bar (volume 0), and none at the next open either: an open fill reads the decision
        bar's volume, the stop bar's 0. The rest fills at the open after that."""
        s = hand_strategy(units(100))
        b = self.run_(s, [bar(10.0, v=1e12, sig=1.0, stp=9.0), bar(10.0, v=1e12, stp=9.0),
                          bar(9.5, 9.6, 8.8, 9.0, v=0.0), bar(9.0, v=1e12), bar(9.0, v=1e12), bar(9.0)])
        self.assertTrue(math.isnan(b["exit_price"].iloc[2]))
        self.assertEqual((b["exit_reason"].iloc[2], b["exit_qty"].iloc[2]), (STOP, 0.0))
        self.assertEqual(b["position"].iloc[2], 100.0)
        self.assertEqual(b["next_exit"].iloc[2], 1.0)
        self.assertEqual((b["exit_reason"].iloc[3], b["exit_qty"].iloc[3]), (REST, 0.0))
        self.assertEqual((b["exit_reason"].iloc[4], b["exit_qty"].iloc[4]), (REST, -100.0))
        t = orders.Result(b, s).trades.iloc[0]
        self.assertEqual((t["reason"], t["exit_fills"], t["exit_bar"]), ("stop", 1, 4))  # named by the stop

    def test_nan_negative_and_infinite_volume(self):
        for v, filled in ((math.nan, False), (-10.0, False), (0.0, False), (math.inf, True)):
            s = hand_strategy(units(100), cap=None if v == math.inf else 0.5, k=0.1)
            b = self.run_(s, [bar(10.0, v=v, sig=1.0), bar(10.0, v=v), bar(10.0)])
            with self.subTest(v=v):
                self.assertEqual(not math.isnan(b["entry_qty"].iloc[1]), filled)
                if filled:  # +inf lifts the cap and the impact
                    self.assertEqual((b["entry_qty"].iloc[1], b["entry_price"].iloc[1]), (100.0, 10.0))
        with self.subTest("no cap still needs volume"):
            s = hand_strategy(units(100), cap=None)
            b = self.run_(s, [bar(10.0, v=0.0, sig=1.0), bar(10.0, v=5.0), bar(10.0)])
            self.assertTrue(math.isnan(b["entry_qty"].iloc[1]))

    def ticked_impact(self, k):
        br = engine_py.Broker((0.0, 0.0, 1.0, 1.0, 1e6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                               1, 100, 1, 0.5, k, 0.0), engine_py._Overflow())
        # a raw price of 100 ticks of 0.01 ($1.00) and a participation of 1 (no usable volume): k dollars
        return br._impact(100.0, math.nan, 1.0)

    def test_ticked_impact_rounds_up_after_the_snap(self):
        """An impact a hair over 2 ticks is 2 after 0002's snap (within 2^-36 of the tick count), 2.4 ticks is 3
        (rounded against the trader), 2.0001 ticks is 3."""
        self.assertEqual(self.ticked_impact(0.02 * (1 + 2.0 ** -40)), 2.0)
        self.assertEqual(self.ticked_impact(0.024), 3.0)
        self.assertEqual(self.ticked_impact(0.020001), 3.0)
        self.assertEqual(self.ticked_impact(0.02), 2.0)

    def test_a_delisting_close_is_forced(self):
        """A sleeve's delisting close fills in full, over the cap, with impact at its real participation; on a bar
        with no volume, at a participation of 1 (impact = k * price). A user exit_on_close on another bar is
        capped. W0913 counts the forced fills over the cap."""
        s = hand_strategy(units(1000), k=0.02, sleeves=2)
        a = [bar(10.0, v=1e12, sig=1.0), bar(10.0, v=1e12), bar(10.0, v=2_000, moc=1.0), bar(10.0, v=2_000),
             bar(10.0, v=0.0)]
        b_rows = [bar(20.0, v=1e12)] * 6
        times = pd.date_range("2024-01-01", periods=6, freq="1min", tz="UTC")
        fa, fb = hand_frame(a), hand_frame(b_rows)
        fa.index, fb.index = times[:5], times
        df = pd.concat([fa.assign(inst="A"), fb.assign(inst="B")]).set_index("inst", append=True).sort_index()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res = s.backtest(df, engine="python")
        one = res["A"].bars
        # bar 3: the user's market-on-close (the moc flag on bar 2's row), capped: 200 of 2,000 at 10%
        self.assertEqual((one["exit_reason"].iloc[3], one["exit_qty"].iloc[3]), (CLOSE, -200.0))
        # bar 4: the delisting, volume 0. The rest at the open reads bar 3's 2,000 (budget 200): 200 fill, reason
        # rest; then the forced close takes the remaining 600 with impact k * price (participation 1, D3)
        self.assertEqual(one["exit_reason"].iloc[4], REST)
        self.assertEqual(one["exit_qty"].iloc[4], -200.0)
        self.assertEqual((one["exit2_reason"].iloc[4], one["exit2_qty"].iloc[4]), (CLOSE, -600.0))
        self.assertEqual(one["exit2_price"].iloc[4], 10.0 - 10.0 * (0.02 * math.sqrt(1.0)))
        self.assertEqual(one["position"].iloc[4], 0.0)
        self.assertEqual(res.capacity["over_cap"], 1)
        self.assertTrue(any("W0913" in str(x.message) for x in w))

    def test_a_delisting_over_the_cap_pays_its_real_participation(self):
        s = hand_strategy(units(1000), k=0.02, sleeves=2)
        a = [bar(10.0, v=1e12, sig=1.0), bar(10.0, v=1e12), bar(10.0, v=1e12), bar(10.0, v=500.0)]
        times = pd.date_range("2024-01-01", periods=5, freq="1min", tz="UTC")
        fa, fb = hand_frame(a), hand_frame([bar(20.0)] * 5)
        fa.index, fb.index = times[:4], times
        df = pd.concat([fa.assign(inst="A"), fb.assign(inst="B")]).set_index("inst", append=True).sort_index()
        res = quiet(s.backtest, df, engine="python")
        one = res["A"].bars
        self.assertEqual((one["exit_reason"].iloc[3], one["exit_qty"].iloc[3]), (CLOSE, -1000.0))
        self.assertEqual(one["exit_price"].iloc[3], 10.0 - 10.0 * (0.02 * math.sqrt(1000 / 500)))
        self.assertEqual(res.capacity["over_cap"], 1)

    def test_the_open_reference_comes_from_the_decision_bar(self):
        """A `where(close > open, inf, 0)` reference fills an entry only after a bar that closed up, read at
        the decision bar, never on the fill bar."""
        def rules(open: Price, high: Price, low: Price, close: Price, volume: Volume, sig: Ratio) -> Orders:
            return Orders(entry=sig, open_volume=where(close > open, volume * math.inf, volume * 0.0))

        s = Strategy(rules, "ref", size=units(10), capacity=Capacity(0.1))
        df = hand_frame([bar(10.0, 10.0, 10.0, 11.0, sig=1.0), bar(10.0, 10.0, 9.0, 9.0), bar(10.0)])
        b = quiet(s.backtest, df[["open", "high", "low", "close", "volume", "sig"]], engine="python").bars
        self.assertEqual(b["entry_qty"].iloc[1], 10.0)  # bar 0 closed up; bar 1 (the fill bar) closed down
        df2 = hand_frame([bar(10.0, 10.0, 9.0, 9.0, sig=1.0), bar(10.0, 11.0, 10.0, 11.0), bar(10.0)])
        b2 = quiet(s.backtest, df2[["open", "high", "low", "close", "volume", "sig"]], engine="python").bars
        self.assertTrue(math.isnan(b2["entry_qty"].iloc[1]))

    def test_a_bar_without_prices_between_the_decision_and_the_fill(self):
        """A bar with NaN prices makes no decision: the entry decided before it fills at the next bar with prices,
        capped by its decision bar's volume, whatever the skipped bar's volume (NaN or 0)."""
        gap = {"open": math.nan, "high": math.nan, "low": math.nan, "close": math.nan}
        for v in (math.nan, 0.0, 5.0):
            for cap, want in ((None, 100.0), (0.005, 50.0)):
                s = hand_strategy(units(100), cap=cap)
                b = self.run_(s, [bar(10.0, v=10_000, sig=1.0), dict(gap, volume=v), bar(10.0, v=1.0), bar(10.0)])
                with self.subTest(v=v, cap=cap):
                    self.assertEqual(b["entry_qty"].iloc[2], want)
                    self.assertEqual(b["open_volume"].iloc[1], 10_000.0)  # the latch didn't move

    def test_sizing_without_impact(self):
        """D10: a notional size is sized at the price before impact; impact applies to the capped quantity."""
        s = hand_strategy(notional(1_000.0), k=0.05)
        b = self.run_(s, [bar(10.0, v=1e12, sig=1.0), bar(10.0, v=1e12), bar(10.0)])
        self.assertEqual(b["entry_req"].iloc[1], 100.0)
        self.assertEqual(b["entry_qty"].iloc[1], 100.0)
        self.assertEqual(b["entry_price"].iloc[1], 10.0 + 10.0 * (0.05 * math.sqrt(100 / 1e12)))

    def test_live_intents_and_unfilled(self):
        s = hand_strategy(units(500))
        live = s.live(engine="python")
        names = [n for n, _ in s.inputs]
        rows = hand_frame([bar(10.0, v=2_000, sig=1.0), bar(10.0, v=4_000), bar(10.0, v=1e12, ex=1.0),
                           bar(10.0, v=1_000), bar(10.0, v=1e12)])
        steps = [live.update(**{n: r[n] for n in names}) for r in rows[names].to_dict("records")]
        self.assertEqual(steps[0].intents, [{"type": "market", "side": 1, "reason": "entry", "max_qty": 200.0}])
        self.assertEqual(steps[1].expected_fills, [{"kind": "entry", "price": 10.0, "qty": 200.0, "requested": 500.0}])
        self.assertEqual(steps[1].unfilled, [{"kind": "entry", "requested": 500.0, "filled": 200.0, "cut": 300.0}])
        self.assertEqual(steps[2].intents[0]["max_qty"], 1e11)
        self.assertEqual(steps[2].intents[0]["qty"], 200.0)
        self.assertEqual(steps[1].unfilled[0]["cut"], 300.0)
        self.assertEqual(steps[4].values["position"], 0.0)

    def test_unfilled_market_on_close_after_an_entry(self):
        """An entry fills at the open; the same bar's market-on-close finds no volume left (the bar's own volume
        is 1,000, a budget of 100, all taken by the entry): its whole position is cut."""
        s = hand_strategy(units(100), cap=0.1)
        live = s.live(engine="python")
        names = [n for n, _ in s.inputs]
        rows = hand_frame([bar(10.0, v=2_000, sig=1.0, moc=1.0), bar(10.0, v=1_000), bar(10.0, v=1e12), bar(10.0)])
        steps = [live.update(**{n: r[n] for n in names}) for r in rows[names].to_dict("records")]
        self.assertEqual(steps[1].values["entry_qty"], 100.0)
        self.assertEqual((steps[1].values["exit_reason"], steps[1].values["exit_qty"]), (CLOSE, 0.0))
        self.assertEqual(steps[1].unfilled, [{"kind": "close", "requested": -100.0, "filled": 0.0, "cut": -100.0}])


class Refusals(unittest.TestCase):
    def setUp(self):
        self.s = hand_strategy(units(10))

    def test_routing(self):
        """Phase 2 (LUC-108): IR 15 text and saved form, and ``engine="auto"`` picks Rust when it is built."""
        self.assertTrue(self.s.ir.capacity)
        self.assertTrue(self.s.ir.to_text().startswith("weir-ir 15\n"))
        self.assertTrue(self.s.saved_ir().startswith("weir-ir 15\n"))
        quiet(self.s.backtest, hand_frame([bar(10.0), bar(10.0)]), engine="auto")
        self.assertEqual(set(self.s._programs), {"weir.engine_rust" if weir.engine() == "rust" else "python"})
        # backtest only (D1): live() refuses it, and so does save(), since a saved file runs live from Rust and C;
        # its backtests run on Rust from the IR text
        fb = hand_strategy(units(10), open_from="fill_bar")
        for save in (fb.saved_ir, lambda: fb.save(os.devnull)):
            with self.assertRaises(WeirError) as e:
                save()
            self.assertIn("W0501", str(e.exception))
            self.assertIn("fill_bar", str(e.exception))
        self.assertTrue(fb.ir.to_text().startswith("weir-ir 15\n"))
        quiet(fb.backtest, hand_frame([bar(10.0), bar(10.0)]), engine="auto")
        self.assertEqual(set(fb._programs), {"weir.engine_rust" if weir.engine() == "rust" else "python"})

    def test_w0405_without_a_volume_input(self):
        def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0)

        with self.assertRaises(WeirError) as e:
            Strategy(rules, "novol", capacity=Capacity(0.1))
        self.assertIn("W0405", str(e.exception))
        self.assertIn("volume", str(e.exception))

        def wrong(open: Price, high: Price, low: Price, close: Price, volume: Ratio) -> Orders:
            return Orders(entry=1.0)

        with self.assertRaises(WeirError):
            Strategy(wrong, "badvol", capacity=Capacity(0.1))

        def ov(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
            return Orders(entry=1.0, open_volume=volume)

        with self.assertRaises(WeirError):
            Strategy(ov, "ov")  # open_volume= without capacity=

    def test_bad_parameters(self):
        for bad in (Capacity(0.0), Capacity(1.5), Capacity(0.1, impact=-1.0), Capacity(0.1, open_from="next")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                hand_strategy(units(1), cap=bad.max_participation, k=bad.impact, open_from=bad.open_from)

    def test_fill_bar_warns_and_live_refuses(self):
        s = hand_strategy(units(10), open_from="fill_bar")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            s.backtest(hand_frame([bar(10.0), bar(10.0)]), engine="python")
        self.assertTrue(any(orders.FILL_BAR_CODE in str(x.message) for x in w))
        with self.assertRaises(ValueError):
            s.live()

    def test_w0912_once(self):
        s = hand_strategy(units(10))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res = s.backtest(hand_frame([bar(10.0, v=0.0, sig=1.0), bar(10.0, v=0.0, sig=1.0), bar(10.0, v=0.0)]),
                             engine="python")
        self.assertEqual(sum("W0912" in str(x.message) for x in w), 1)
        self.assertEqual(res.capacity["starved"], 2)  # two entries due on bars whose decision volume was 0


# --- compatibility (D13) -----------------------------------------------------------------------
class Compatibility(unittest.TestCase):
    def test_programs_without_capacity_are_unchanged(self):
        import capacity_compat
        with open(os.path.join(HERE, "fixtures", "capacity_compat.json")) as f:
            before = json.load(f)
        now = capacity_compat.digests()
        self.assertEqual(set(now), set(before))
        phase1 = 0
        for name, d in now.items():
            if before[name].get("phase1"):
                # design 0021's phase 1 ran these on Python and refused their texts: phase 2 writes IR 15 with the
                # same fingerprint, and both engines reproduce phase 1's outputs, trades and snapshot
                phase1 += 1
                self.assertIsNone(before[name]["text"])
                self.assertTrue(d["text"] and d["saved"], name)
                engines = ["python", "rust"] if weir.engine() == "rust" else ["python"]
                for key in ("fingerprint", *(f"{what}_{e}" for what in ("bars", "trades", "snapshot") for e in engines)):
                    want = before[name].get(key.replace("_rust", "_python"))
                    if want is not None:
                        with self.subTest(name=name, key=key):
                            self.assertEqual(d.get(key), want, f"{name}: `{key}` differs from phase 1's")
                continue
            for key, want in before[name].items():
                if key in d or not key.endswith("_rust"):
                    with self.subTest(name=name, key=key):
                        msg = f"{name}: `{key}` differs from main before LUC-104"
                        if key.startswith("snapshot_") and d.get(key) != want:
                            msg += "\n" + quiet(capacity_compat.snapshot_dump, name, key[len("snapshot_"):])
                        self.assertEqual(d.get(key), want, msg)
        self.assertGreater(sum("snapshot_python" in d for d in before.values()), 60)
        self.assertGreaterEqual(phase1, 12)

    def test_bars_have_one_schema(self):
        _, s, df, res = single_corpus()[0]
        base = cap_strategy(0, with_capacity=False)
        plain = quiet(base.backtest, df, engine="python")
        self.assertEqual(list(plain.bars.columns), list(engine_py.BROKER_OUTPUTS))
        self.assertEqual(list(res.bars.columns), list(engine_py.BROKER_OUTPUTS) + ["volume", "open_volume"])
        self.assertTrue(plain.bars["exit_qty"].isna().all() and (plain.bars["impact"] == 0.0).all())


# --- planted bugs (§6), each caught and then reverted --------------------------------------------
def all_failures(n_single=10, n_panel=6) -> dict:
    out = {"invariants": [], "hand": [], "intra-bar": [], "replay": [], "delisting": [], "uncapped": []}
    cases = []
    for seed in range(n_single):
        df = single_data(seed)
        s = cap_strategy(seed)
        res = quiet(s.backtest, df, engine="python")
        cases.append((seed, s, df, res))
        out["invariants"] += invariant_failures(s, orders.Result(with_ohlc(res, df), s))
        if s.size.mode != 3.0:
            try:
                steps, _ = quiet(live_bars, s, df)
                out["replay"] += replay_failures(s, df, steps)
            except Exception as e:  # a broken state can break the live columns' readers: that is a catch too
                out["replay"].append(f"{type(e).__name__}: {e}")
    try:
        intra_bar_check(cases)
    except AssertionError as e:
        out["intra-bar"].append(str(e))
    seed, done = 0, 0
    while done < n_panel:
        df = panel_data(seed)
        n = df.index.get_level_values(1).nunique()
        if n:
            s = cap_strategy(seed, sleeves=n, capital=25_000.0 * n)
            res = quiet(s.backtest, df, engine="python")
            flags = delist_flags(panel.grid(panel.from_long(df, {})))
            for name in res.instruments:
                rows = res._rows[name]
                out["invariants"] += invariant_failures(s, res[name], flags[rows])
                if flags[rows[-1]] and res[name].bars["position"].iloc[-1] != 0.0 \
                        and not np.isnan(df["close"].to_numpy()[rows[-1]]):
                    out["delisting"].append(f"{name} delisted with a position")
            done += 1
        seed += 1
    u = UncappedEquality()
    u.failureException = AssertionError
    for name in ("test_infinite_volumes", "test_nan_volume_on_the_bars_without_prices"):
        try:
            getattr(u, name)()
        except AssertionError as e:
            out["uncapped"].append(f"{name}: {str(e)[:200]}")
    hand = Hand()
    hand.failureException = AssertionError
    for name in [n for n in dir(Hand) if n.startswith("test_")]:
        try:
            getattr(hand, name)()
        except (AssertionError, KeyError, IndexError) as e:
            out["hand"].append(f"{name}: {str(e)[:150]}")
    return {k: v for k, v in out.items() if v}


_capped, _close, _open = engine_py.Broker._capped, engine_py.Broker._close, engine_py.Broker._open


class PlantedBugs(unittest.TestCase):
    def test_the_checks_pass_without_a_bug(self):
        self.assertEqual(all_failures(), {})

    def caught(self, patch, by):
        with patch:
            found = all_failures()
        self.assertTrue(found, "the bug went unnoticed")
        self.assertTrue(set(by) & set(found), f"caught only by {sorted(found)}")
        return found

    def test_the_budget_not_shared(self):
        """Each fill capped alone (u ignored): a reversal's legs each get the whole budget."""
        def capped(self, r, W):
            u, self.u = self.u, 0.0
            try:
                return _capped(self, r, W)
            finally:
                self.u = u
        self.caught(mock.patch.object(engine_py.Broker, "_capped", capped), {"hand", "invariants"})

    def test_impact_on_the_fills_own_participation(self):
        def impact(self, raw, W, u, orig=engine_py.Broker._impact):
            return orig(self, raw, W, u - self.u)
        self.caught(mock.patch.object(engine_py.Broker, "_impact", impact), {"hand", "replay"})

    def test_an_entrys_rest_carried(self):
        """The cut part of an entry kept pending for the next open."""
        def open_(self, side, raw, out, W=math.nan):
            _open(self, side, raw, out, W)
            if self.capacity and not math.isnan(out[18]) and abs(out[12] if out[12] == out[12] else 0.0) < abs(out[18]):
                self.pend = side
        self.caught(mock.patch.object(engine_py.Broker, "_open", open_), {"hand", "invariants"})

    def test_an_exits_rest_cancelled(self):
        def close(self, px, reason, out, W=math.nan, forced=False):
            ok = _close(self, px, reason, out, W, forced)
            self.due = False
            return ok
        self.caught(mock.patch.object(engine_py.Broker, "_close", close), {"hand", "invariants"})

    def test_the_entry_commission_on_the_first_partial_exit(self):
        def close(self, px, reason, out, W=math.nan, forced=False):
            ec = self.entry_comm
            ok = _close(self, px, reason, out, W, forced)
            if self.capacity and self.qty != 0.0 and ec:
                slot = 7 if self.exits == 1 else 17
                if out[slot] == out[slot]:
                    out[slot] = out[slot] - ec
                    self.entry_comm = 0.0
            return ok
        self.caught(mock.patch.object(engine_py.Broker, "_close", close), {"hand", "invariants"})

    def test_a_bracket_left_active_while_exiting(self):
        def step(self, args, orig=engine_py.Broker.step):
            stop, target = self.stop, self.target
            out = orig(self, args)
            if self.capacity and self.exiting and self.qty != 0.0 and math.isnan(self.stop):
                self.stop, self.target = stop, target
                out[10], out[11] = stop, target
            return out
        self.caught(mock.patch.object(engine_py.Broker, "step", step), {"invariants"})

    def test_the_delisting_close_capped(self):
        def close(self, px, reason, out, W=math.nan, forced=False):
            return _close(self, px, reason, out, W, False)
        self.caught(mock.patch.object(engine_py.Broker, "_close", close), {"delisting", "hand"})

    def test_nan_volume_read_as_no_cap(self):
        def capped(self, r, W):
            return _capped(self, r, math.inf if math.isnan(W) else W)
        self.caught(mock.patch.object(engine_py.Broker, "_capped", capped), {"hand", "invariants"})

    def test_the_open_reference_read_on_the_fill_bar(self):
        self.caught(mock.patch.object(orders, "_open_reference", lambda ov, ohlc: (ov, ov)), {"intra-bar", "hand"})

    def test_the_open_reference_lagged_by_row(self):
        """The reference one row back, not from the last bar the broker stepped: a bar without prices between the
        decision and the fill hands its own volume to the fill."""
        def by_row(ov, ohlc):
            from weir.expr import Expr
            return Expr("lag", (ov,), (1.0,), Volume, None), ov
        self.caught(mock.patch.object(orders, "_open_reference", by_row), {"hand", "uncapped"})

    def test_a_fill_volume_expression_on_the_fill_bar(self):
        """The first draft's `fill_volume=where(close > open, inf, 0)`, read on the fill bar."""
        def ref(ov, ohlc):
            close, open_ = ohlc[3], ohlc[0]
            fill_volume = weir.where(close > open_, math.inf, 0.0)
            return fill_volume, fill_volume

        self.caught(mock.patch.object(orders, "_open_reference", ref), {"intra-bar", "hand"})

    def test_a_delisting_read_from_the_market_on_close_argument(self):
        """No `delist` arg: every market-on-close forced, the user's own too."""
        def close(self, px, reason, out, W=math.nan, forced=False):
            return _close(self, px, reason, out, W, forced or reason == CLOSE)
        self.caught(mock.patch.object(engine_py.Broker, "_close", close), {"hand", "invariants"})

    def test_a_forced_fill_with_no_volume_gives_a_nan_impact(self):
        def impact(self, raw, W, u, orig=engine_py.Broker._impact):
            return math.nan if not W > 0.0 else orig(self, raw, W, u)
        self.caught(mock.patch.object(engine_py.Broker, "_impact", impact), {"hand"})

    def test_impact_rounded_to_the_nearest_tick(self):
        def impact(self, raw, W, u, orig=engine_py.Broker._impact):
            if not self.tick:
                return orig(self, raw, W, u)
            k = self.k
            part = u / W if 0.0 < W < math.inf else (0.0 if W == math.inf else 1.0)
            x = self._price(raw) * (k * math.sqrt(part))
            return float(round(x * self.tick[1] / self.tick[0]))
        self.caught(mock.patch.object(engine_py.Broker, "_impact", impact), {"hand"})

    def test_sizing_with_impact_included(self):
        def request(self, side, raw, orig=engine_py.Broker._request):
            px, valid, stop, q, a = orig(self, side, raw)
            if self.capacity and valid and self.size_mode in (1.0, 2.0) and not math.isnan(q):
                q = side * (abs(q) * (1.0 - self.k))  # a size smaller by the impact it expects
            return px, valid, stop, q, a
        self.caught(mock.patch.object(engine_py.Broker, "_request", request), {"hand"})


if __name__ == "__main__":
    unittest.main()
