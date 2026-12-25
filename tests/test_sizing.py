"""Design 0036, phase 3: sizing (the sizing bit, IR 30): size series (D4), ``size_at="decision"`` and lots (D5).

- Compatibility: strategies that don't use them keep their IR version, text,
  fingerprint, outputs, trades and snapshots (``sizing_compat.py``, a fixture
  written on main before phase 3).
- An independent reference of D4, D5 and §3.6 (``reference``), written from
  the design with none of the broker's code, in 50-digit decimals: every
  sizing rule, constant or series, at the fill or at the decision, with lots
  (a constant or an input), market, limit, stop and stop-limit entries, both
  policies, tick grids. Compared with the broker on a random corpus where
  every rule fires often (asserted).
- Rust == Python on every output, on that corpus and a wider one (margin,
  capacity, percent costs, cost series, fill-bar brackets and trails, account
  rules, splits, sleeves on panels, a futures chain); batch == live (both
  engines' streams, the live panel, ``backtest(live.log)``); causality;
  snapshots split while a sized entry waits; the replay of the live intents,
  whose ``qty`` is the only size the matcher has.
- Hand cases, the compile-time checks (W0233, W0405, W0215), the warnings
  (W0952, W0953, W0954), IR 30, the goldens, and the planted bugs of §8 that
  phase 3 can hold, each caught, then reverted (Rust's are in
  ``engine/src/broker.rs``).
"""

import decimal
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

from entry_orders_golden_program import _prices  # noqa: E402
from test_guarantees import same  # noqa: E402
from test_live_panel import check_live  # noqa: E402
from test_margin import F, live_rows, matrix, on_grid, quiet  # noqa: E402
import weir  # noqa: E402
from weir import (Capacity, Costs, Margin, Orders, Price, Ratio, Volume, WeirError, WeirWarning,  # noqa: E402
                  adjusted, contracts, engine_py, from_entry, lag, limit, load_state, notional, percent_of_equity,
                  risk, stop, stop_limit, strategy, trail, units, where)
from weir.account_rules import AccountRules, DailyLoss  # noqa: E402
from weir.orders import Strategy  # noqa: E402

N_SINGLE = int(os.environ.get("WEIR_SIZING_SINGLE", "80"))
N_WIDE = int(os.environ.get("WEIR_SIZING_WIDE", "54"))
N_PANEL = int(os.environ.get("WEIR_SIZING_PANEL", "14"))
ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
RULES = ("units", "contracts", "notional", "percent", "risk")
nan, inf = math.nan, math.inf


def sized(rule, x):
    """The sizing rule ``rule`` of a number or a series ``x``."""
    return {"units": units, "contracts": lambda v: contracts(v, point_value=5.0), "notional": notional,
            "percent": percent_of_equity, "risk": risk}[rule](x)


BASE = {"units": 40.0, "contracts": 8.0, "notional": 6_000.0, "percent": 60.0, "risk": 60.0}


# --- the reference corpus ----------------------------------------------------------------------
def draw(seed):
    """A random strategy's settings, as plain data (the reference reads these, never the Strategy)."""
    rng = np.random.default_rng(seed)
    sp = {"seed": seed, "rule": RULES[seed % 5]}
    sp["tick"] = [None, None, 0.25, 1.0][int(rng.integers(4))]
    sp["policy"] = ["ignore", "reverse"][int(rng.integers(2))]
    sp["entry"] = "market" if sp["policy"] == "reverse" else \
        ["market", "limit", "stop", "stop_limit"][int(rng.integers(4))]
    sp["at"] = ["fill", "decision", "decision"][int(rng.integers(3))]
    sp["lot"] = [None, 1.0, 0.001, 7.0, "lots", "lots"][int(rng.integers(6))]
    sp["series"] = bool(rng.random() < 0.7) or (sp["at"] == "fill" and sp["lot"] is None)
    sp["stop"] = ["frac", "price"][int(rng.integers(2))]
    sp["r_stop"] = float(rng.choice([0.006, 0.015]))
    sp["target"] = float(rng.choice([0.01, 0.03]))
    sp["slip"] = bool(rng.integers(2))
    sp["capital"] = float(rng.choice([4_000.0, 10_000.0]))
    return sp


def build(sp, name=None):
    tick = sp["tick"]
    P = Price if tick is None else Price(tick=tick)
    kw = {} if sp["series"] else {"size": sized(sp["rule"], BASE[sp["rule"]])}

    def rules(open: P, high: P, low: P, close: P, sig: Ratio, lvl: Price, cap: Price, stp: Price, x: Ratio,
              lots: Volume) -> Orders:
        et = {"market": "market", "limit": limit(lvl), "stop": stop(lvl), "stop_limit": stop_limit(lvl, cap)}
        return Orders(entry=sig, entry_type=et[sp["entry"]], when_in_position=sp["policy"], frozen=True,
                      stop=from_entry(-sp["r_stop"]) if sp["stop"] == "frac" else stp,
                      target=from_entry(sp["target"]), size=sized(sp["rule"], x) if sp["series"] else None)

    costs = (Costs(commission_pct=0.04, slippage_ticks=int(sp["slip"])) if tick
             else Costs(commission_pct=0.04, slippage=0.01 * sp["slip"]))
    return Strategy(rules, name or f"z{sp['seed']}", costs=costs, capital=sp["capital"], size_at=sp["at"],
                    lot=sp["lot"], **kw)


def bad_sizes(rng, x):
    """``x`` with a NaN, a zero, a negative and an infinite value now and then."""
    x = np.array(x, dtype=float)
    u = rng.random(len(x))
    for lo, v in ((0.0, nan), (0.03, 0.0), (0.05, -5.0), (0.07, inf)):
        x[(u >= lo) & (u < lo + 0.02)] = v
    return x


def single_data(sp, T=300):
    rng = np.random.default_rng(50_000 + sp["seed"])
    o, h, lo, c = _prices(rng, T, tick=sp["tick"])
    nan_rows = rng.random(T) < 0.03
    for v in (o, h, lo, c):
        v[nan_rows] = nan
    sig = np.where(rng.random(T) < 0.4, rng.choice([1.0, -1.0], T), 0.0)
    buy = sig >= 0.0
    u = rng.integers(0, 97, T) / 100_000.0
    lvl = np.where(buy, lo * (1.0 + u), h * (1.0 - u)) if sp["entry"] == "limit" else \
        np.where(buy, h * (1.0 + u), lo * (1.0 - u))
    lots = np.where(rng.random(T) < 0.05, 2.0, 0.5) if sp["seed"] % 2 else np.full(T, 0.05)
    # the size: around the rule's base, small enough now and then to round to 0 lots
    x = BASE[sp["rule"]] * rng.choice([0.002, 0.5, 1.0, 1.7], T, p=[0.1, 0.3, 0.3, 0.3])
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "sig": sig, "lvl": lvl,
                         "cap": lvl * np.where(buy, 1.003, 0.997), "stp": np.where(buy, c * 0.985, c * 1.015),
                         "x": bad_sizes(rng, x), "lots": lots},
                        index=pd.date_range("2024-01-01", periods=T, freq="1h"))


@functools.lru_cache(maxsize=None)
def single_corpus():
    out = []
    for seed in range(N_SINGLE):
        sp = draw(seed)
        s, df = build(sp), single_data(sp)
        out.append((sp, s, df, quiet(s.backtest, df, engine="python")))
    return out


# --- the reference: D4, D5 and §3.6 from the design, in decimals ---------------------------------
def _down(q, lot):
    """``|q|`` toward zero to a multiple of ``lot``, with 0002's snap."""
    if lot is None:
        return q
    n = on_grid(abs(q), decimal.Decimal(repr(float(lot))), False)
    return n if q >= 0 else -n


def reference(sp, d):
    """One account bar by bar: per bar the entry filled (its quantity and price), the decided quantity of the entry
    waiting after the close, the three counts, and the cash."""
    T = len(d["open"])
    tick = decimal.Decimal(repr(sp["tick"])) if sp["tick"] else None
    pv = F(5) if sp["rule"] == "contracts" else F(1)
    adv = (tick if tick else F(0.01)) if sp["slip"] else F(0)
    rate = F(0.04) / F(100)
    cash, qty, avg, comm_in = F(sp["capital"]), F(0), F(0), F(0)
    pend = None
    stop_, target = None, None
    rows = []

    def grid(x, up):
        return on_grid(x, tick, up) if tick else x

    def initial_stop(side, px, order):
        if sp["stop"] == "frac":
            return grid(px * (1 - side * F(sp["r_stop"])), side < 0)
        return grid(order["stp"], side < 0)

    def quantity(side, raw, order, size, equity):
        px = raw + side * adv
        r = sp["rule"]
        if r in ("units", "contracts"):
            return side * size
        if r == "notional":
            return side * size / (px * pv)
        if r == "percent":
            return side * (size / 100) * equity / (px * pv) if equity > 0 else None
        dist = abs(px - initial_stop(side, px, order)) * pv
        return side * size / dist if dist > 0 else None

    for t in range(T):
        o, h, lo, c = (d[k][t] for k in ("open", "high", "low", "close"))
        row = {"entry_qty": None, "entry_px": None, "bad": 0, "zero": 0, "short": 0}
        rows.append(row)
        if any(v != v for v in (o, h, lo, c)):
            row.update(size=pend["qty"] if pend else None, cash=cash, skipped=True)
            continue
        o, h, lo, c = F(o), F(h), F(lo), F(c)

        def close(raw):
            nonlocal cash, qty, avg, stop_, target
            side = 1 if qty > 0 else -1
            px = raw - side * adv
            cash += qty * pv * (px - avg) - abs(qty) * pv * px * rate
            qty, stop_, target = F(0), None, None

        fill = None
        if pend and pend["type"] == "market":
            if qty != 0:
                close(o)
            fill = o
        elif pend and qty == 0:
            s, S, L = pend["side"], pend["S"], pend["L"]
            if S is not None and L is not None and s * (o - L) > 0:
                pend["S"] = S = None  # triggered past its cap: a limit from here on
            near, far = (h, lo) if s > 0 else (lo, h)
            if S is None:
                fill = o if s * (o - L) <= 0 else L if s * (far - L) <= 0 else None
            else:
                fill = o if s * (o - S) >= 0 else S if s * (near - S) >= 0 else None
        if fill is not None:
            s = pend["side"]
            q = pend["qty"]
            if q is None:
                q = quantity(s, fill, pend, pend["size"], cash)
                q = _down(q, pend["lot"]) if q is not None else None
            if q == 0:
                row["zero"] = 1
            elif q is not None:
                px = fill + s * adv
                comm = abs(q) * pv * px * rate
                if sp["at"] == "decision" and pv == 1 and q > 0 and q * px + comm > cash:
                    row["short"] = 1
                stop_ = initial_stop(s, px, pend)
                target = grid(px * (1 + s * F(sp["target"])), s > 0)
                cash -= comm
                qty, avg = q, px
                row.update(entry_qty=q, entry_px=px)
            pend = None
        elif qty != 0 and not (pend and pend["type"] == "market"):
            s = 1 if qty > 0 else -1
            path = (h, lo) if h - o < o - lo else (lo, h)
            if s * (o - stop_) <= 0 or s * (o - target) >= 0:
                close(o)
            else:
                for p in path:
                    if s * (p - stop_) <= 0:
                        close(stop_)
                        break
                    if s * (p - target) >= 0:
                        close(target)
                        break
        # the close: this bar's request
        sig = d["sig"][t]
        held = 0 if qty == 0 else 1 if qty > 0 else -1
        market = sp["entry"] == "market"
        if sig and (not market or held == 0 or (sp["policy"] == "reverse" and held != sig)):
            s = int(sig)
            order = {"side": s, "type": "market" if market else "rest", "S": None, "L": None, "stp": F(d["stp"][t]),
                     "qty": None}
            raw = c
            if not market:
                lvl = F(d["lvl"][t])
                if sp["entry"] == "limit":
                    order["L"] = raw = grid(lvl, s < 0)
                else:
                    order["S"] = raw = grid(lvl, s > 0)
                    if sp["entry"] == "stop_limit":
                        order["L"] = grid(F(d["cap"][t]), s < 0)
                        if s * (order["L"] - raw) < 0:
                            order["L"] = raw
            x = d["x"][t] if sp["series"] else BASE[sp["rule"]]
            lot = d["lots"][t] if sp["lot"] == "lots" else sp["lot"]
            place = True
            if not 0.0 < x < inf:
                row["bad"], place = 1, False
            else:
                order.update(size=F(x), lot=lot)
                if sp["at"] == "decision":
                    q = quantity(s, raw, order, F(x), cash + (qty * pv * (c - avg) if qty else 0))
                    if q is None:
                        row["bad"], place = 1, False
                    else:
                        order["qty"] = _down(q, lot)
                        if order["qty"] == 0:
                            row["zero"], place = 1, False
            if place:
                pend = order
        row.update(size=pend["qty"] if pend else None, cash=cash)
    return rows


def close_to(a, b):
    return abs(F(a) - b) <= abs(b) * F(1e-9) + F(1e-9)


def reference_failures(sp, res, df) -> tuple:
    """(the bars where the broker differs from the reference, the reference's rows)."""
    b = {k: res.bars[k].to_numpy() for k in ("entry_qty", "entry_price", "entry_size", "size_invalid", "size_zero",
                                             "cash_short", "cash")}
    rows = reference(sp, {k: df[k].to_numpy() for k in df})
    out = []
    for t, r in enumerate(rows):
        for got, want, what in ((b["entry_qty"][t], r["entry_qty"], "entry_qty"),
                                (b["entry_price"][t], r["entry_px"], "entry_price"),
                                (b["entry_size"][t], r["size"], "entry_size"), (b["cash"][t], r["cash"], "cash")):
            if (got != got) != (want is None) or (want is not None and not close_to(got, want)):
                out.append(f"bar {t}: {what} {got} != {want}")
        for got, want, what in ((b["size_invalid"][t], r["bad"], "size_invalid"),
                                (b["size_zero"][t], r["zero"], "size_zero"),
                                (b["cash_short"][t], r["short"], "cash_short")):
            if got != want:
                out.append(f"bar {t}: {what} {got} != {want}")
    return out, rows


def invariant_failures(s, res, df) -> list:
    """Every entry is whole lots, unless cut by capacity or margin; with ``size_at="decision"`` each entry's quantity
    is the ``entry_size`` of the bar before, bit for bit, unless cut."""
    out = []
    b = res.bars
    q, z = b["entry_qty"].to_numpy(), b["entry_size"].to_numpy()
    cut = s.capacity is not None or s.margin is not None
    split = df["_split"].to_numpy() if "_split" in df else np.ones(len(df))
    for t in np.flatnonzero(~np.isnan(q)):
        lot = None if s.lot is None else s.lot if not isinstance(s.lot, str) else nan
        if lot == lot and lot is not None and not cut:
            n = F(q[t]) / F(lot)
            if abs(n - n.to_integral_value()) > F(1e-9) * max(1, abs(n)):
                out.append(f"bar {t}: {q[t]} isn't whole lots of {lot}")
        if s.size_at == "decision" and split[t] == 1.0:
            if (abs(q[t]) > abs(z[t - 1]) if cut else q[t] != z[t - 1]) or q[t] * z[t - 1] <= 0:
                out.append(f"bar {t}: filled {q[t]}, decided {z[t - 1]}")
    return out


# --- the replay (§8): the live intents alone, matched by the rules of §3.1 and §3.2 ---------------
def replay_failures(s, df, steps) -> list:
    """The trades of a naive matcher that sees only the live intents (their ``qty`` included) and the bars, against
    the backtest's fills."""
    adv = s.costs.slippage
    pos, out = 0.0, []
    orders = []
    for t, (row, step) in enumerate(zip(df.to_dict("records"), steps)):
        o, h, lo, c = (row[k] for k in ("open", "high", "low", "close"))
        got = [(f["kind"], round(f["price"], 9), f.get("qty")) for f in step.expected_fills]
        want = []
        if o == o:
            entry = [x for x in orders if x["reason"] == "entry"]
            exits = [x for x in orders if x["reason"] != "entry"]
            e = entry[0] if entry else None
            if e and e["type"] == "market":
                if pos:
                    want.append(("reverse", round(o - math.copysign(adv, pos), 9), None))
                want.append(("entry", round(o + e["side"] * adv, 9), e["side"] * e["qty"]))
                pos = e["side"] * e["qty"]
            elif pos == 0.0 and e:
                b = e["side"] > 0
                far = lo if b else h
                near = h if b else lo
                beyond = (lambda x, y: x >= y) if b else (lambda x, y: x <= y)
                raw = nan
                if e["type"] == "limit":
                    raw = o if beyond(e["price"], o) else e["price"] if beyond(e["price"], far) else nan
                elif e["type"] == "stop" or beyond(e["limit"], o):
                    raw = o if beyond(o, e["price"]) else e["price"] if beyond(near, e["price"]) else nan
                else:  # past its cap: a limit now
                    raw = e["limit"] if beyond(e["limit"], far) else nan
                if raw == raw:
                    want.append(("entry", round(raw + e["side"] * adv, 9), e["side"] * e["qty"]))
                    pos = e["side"] * e["qty"]
            elif pos:
                sg = 1.0 if pos > 0 else -1.0
                lv = {x["reason"]: x["price"] for x in exits}
                points = [(o, True)] + [(p, False) for p in ((h, lo) if h - o < o - lo else (lo, h))]
                for p, at_open in points:
                    why = "stop" if "stop" in lv and sg * (p - lv["stop"]) <= 0 else \
                        "target" if "target" in lv and sg * (p - lv["target"]) >= 0 else None
                    if why:
                        px = p if at_open else lv[why]
                        want.append((why, round(px - sg * adv, 9), None))
                        pos = 0.0
                        break
            orders = step.intents
        if got != want:
            out.append(f"bar {t}: fills {got}, the intents give {want}")
    return out


# --- a wider corpus: every other block --------------------------------------------------------------
BLOCKS = (None, "margin", "capacity", "percent", "series", "management", "account", "split", "trail")


def wide(seed, *, sleeves=None):
    rng = np.random.default_rng(seed)
    block = BLOCKS[seed % len(BLOCKS)]
    if sleeves and block == "account":
        block = "margin"
    tick = [None, 0.25, 0.01][int(rng.integers(3))]
    P = Price if tick is None else Price(tick=tick)
    rule = RULES[int(rng.integers(5))]
    policy = ["ignore", "reverse"][int(rng.integers(2))]
    entry = "market" if policy == "reverse" else ["market", "stop", "stop_limit", "limit"][int(rng.integers(4))]
    at = ["fill", "decision", "decision"][int(rng.integers(3))]
    lot = [None, 1.0, 0.01, "lots"][int(rng.integers(4))]
    frozen, moc = bool(rng.integers(2)), rng.random() < 0.3
    series = rng.random() < 0.75 or (at == "fill" and lot is None)
    k = {"margin": 14.0, "capacity": 6.0}.get(block, 1.0)

    def orders(close, sig, lvl, dist, x, spread):
        kw = {}
        if entry == "stop":
            kw.update(entry_type=stop(lvl), expire=2)
        elif entry == "stop_limit":
            kw["entry_type"] = stop_limit(lvl, lvl * (1.0 + 0.002 * sig))
        elif entry == "limit":
            kw["entry_type"] = limit(lvl)
        if block == "series":
            kw["costs"] = Costs(slippage=spread, commission_pct=0.02)
        if block == "management":
            kw["exits_on_fill_bar"] = True
        if series:
            kw["size"] = sized(rule, x * (BASE[rule] * k))
        return Orders(entry=sig, stop=trail(dist) if block == "trail" else from_entry(-0.01),
                      target=from_entry(0.02), frozen=frozen, when_in_position=policy,
                      exit_on_close=lag(sig, 3) > 0.5 if moc else None, **kw)

    def rules(open: P, high: P, low: P, close: P, sig: Ratio, lvl: Price, dist: Price, x: Ratio, spread: Price,
              lots: Volume) -> Orders:
        return orders(close, sig, lvl, dist, x, spread)

    def rules_v(open: P, high: P, low: P, close: P, sig: Ratio, lvl: Price, dist: Price, x: Ratio, spread: Price,
                lots: Volume, volume: Volume) -> Orders:
        return orders(close, sig, lvl, dist, x, spread)

    kw = {"costs": Costs(commission_pct=0.04, **({"slippage_ticks": 1} if tick else {"slippage": 0.01}))}
    if block == "margin":
        kw["margin"] = Margin(0.1, 0.095, 0.5)
    elif block == "capacity":
        kw["capacity"] = Capacity(0.2, impact=0.02)
    elif block == "percent":
        kw["costs"] = Costs(commission_pct=0.03, slippage_pct=0.02, half_spread_pct=0.01)
    elif block == "series":
        kw.pop("costs")
    elif block == "account":
        kw.update(account_rules=AccountRules(daily_loss=DailyLoss(150.0), max_contracts=45, calendar="24/7"), bar="1h")
    elif block == "split":
        kw["splits"] = True
    if not series:
        kw["size"] = sized(rule, BASE[rule] * k)
    s = Strategy(rules_v if block == "capacity" else rules, f"zw{seed}", size_at=at, lot=lot,
                 capital=10_000.0 * (sleeves or 1), sleeves=sleeves, **kw)
    return s, tick


def wide_frame(rng, T, s, tick):
    o, h, lo, c = _prices(rng, T, tick=tick)
    nan_rows = rng.random(T) < 0.02
    for v in (o, h, lo, c):
        v[nan_rows] = nan
    sig = np.where(rng.random(T) < 0.35, rng.choice([1.0, -1.0], T), 0.0)
    buy = sig >= 0.0
    u = rng.integers(0, 97, T) / 100_000.0
    df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "sig": sig,
                       "lvl": np.where(buy, h * (1.0 + u), lo * (1.0 - u)),
                       "dist": (h - lo) * rng.choice([0.5, 1.5], T),
                       "x": bad_sizes(rng, rng.choice([0.0001, 0.6, 1.0, 1.4], T, p=[0.05, 0.3, 0.35, 0.3])),
                       "spread": rng.integers(1, 40, T) / 1024.0, "lots": np.full(T, float(rng.choice([1.0, 0.1])))})
    if s.capacity is not None:
        df["volume"] = rng.integers(20, 3_000, T) * 1.0
    if s.splits:
        df["_split"] = np.where(rng.random(T) < 0.06, rng.choice([2.0, 0.5, 0.1, 3.0], T), 1.0)
    return df


@functools.lru_cache(maxsize=None)
def wide_corpus():
    out = []
    for seed in range(3_000, 3_000 + N_WIDE):
        s, tick = wide(seed)
        df = wide_frame(np.random.default_rng(seed + 7), 250, s, tick)
        df.index = pd.date_range("2024-01-01", periods=len(df), freq="1h", tz="UTC")
        out.append((seed, s, df, quiet(s.backtest, df, engine="python")))
    return out


@functools.lru_cache(maxsize=None)
def panel_corpus():
    out = []
    for seed in range(4_000, 4_000 + N_PANEL):
        rng = np.random.default_rng(seed)
        n, T = int(rng.integers(2, 6)), 140
        s, tick = wide(seed, sleeves=n)
        times = pd.date_range("2024-01-01", periods=T, freq="1h")
        parts = []
        for j in range(n):
            a = 0 if rng.random() < 0.5 else int(rng.integers(0, T // 2))
            b = T if rng.random() < 0.5 else int(rng.integers(a + 10, T + 1))
            part = wide_frame(rng, b - a, s, tick)
            keep = rng.random(b - a) >= 0.08
            keep[0] = True
            part = part[keep]
            part.index = pd.MultiIndex.from_arrays([times[a:b][keep], [f"X{j}"] * int(keep.sum())],
                                                   names=["t", "inst"])
            parts.append(part)
        df = pd.concat(parts).sort_index(level=0, kind="stable")
        out.append((seed, s, df, quiet(s.backtest, df, engine="python")))
    return out


def live_bars(s, df, engine):
    live = s.live(engine=engine)
    steps = [live.update(**r) for r in live_rows(s, df)]
    return live, steps, np.array([[st.values[k] for k in s.bar_columns] for st in steps])


def perturb(df, rows, rng, tick=None):
    noisy = df.copy()
    k = int(rows.sum())
    o = noisy.loc[rows, "open"].to_numpy()
    c = o * (1.0 + 0.1 * (rng.random(k) - 0.5))
    noisy.loc[rows, "close"] = c
    noisy.loc[rows, "high"] = np.maximum(o, c) * (1.0 + 0.05 * rng.random(k))
    noisy.loc[rows, "low"] = np.minimum(o, c) * (1.0 - 0.05 * rng.random(k))
    for col in [x for x in ("sig", "lvl", "cap", "stp", "dist", "x", "spread", "lots", "volume") if x in noisy]:
        noisy.loc[rows, col] = rng.permutation(noisy.loc[rows, col].to_numpy())
    if "lots" in noisy:
        noisy.loc[rows, "lots"] = rng.choice([0.5, 3.0], k)
    if tick:
        for col in ("open", "high", "low", "close"):
            noisy[col] = np.round(noisy[col] / tick) * tick
        noisy["high"] = noisy[["open", "high", "close"]].max(axis=1)
        noisy["low"] = noisy[["open", "low", "close"]].min(axis=1)
    return noisy


# --- hand cases ---------------------------------------------------------------------------------
def hand(rows, size, *, tick=None, policy="ignore", entry="market", stop_=None, costs=None, **kw):
    """Hand-written bars (o, h, l, c, sig, lvl, x), sized by ``size(x)`` in the rules, on both engines."""
    P = Price if tick is None else Price(tick=tick)

    def rules(open: P, high: P, low: P, close: P, sig: Ratio, lvl: Price, x: Ratio) -> Orders:
        et = {"market": "market", "stop": stop(lvl), "limit": limit(lvl),
              "stop_limit": stop_limit(lvl, lvl * 1.01)}[entry]
        return Orders(entry=sig, entry_type=et, when_in_position=policy, stop=stop_, size=size(x))

    s = Strategy(rules, "hand", costs=costs or Costs(), **kw)
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "sig", "lvl", "x"], dtype=float)
    if s.splits:
        df["_split"] = kw.get("q", 1.0)
    out = [quiet(s.backtest, df, engine=e) for e in ENGINES]
    for r in out[1:]:
        assert same(r.bars.to_numpy(dtype=float), out[0].bars.to_numpy(dtype=float)), "Rust != Python"
    return s, df, out[0].bars


def flat(px, sig=0.0, lvl=nan, x=nan):
    return [px, px, px, px, sig, lvl, x]


class Hand(unittest.TestCase):
    """Numbers worked out by hand from §3.6."""

    def test_the_decision_prices_a_market_entry_at_its_close(self):
        """$1,000 at a close of 40: 25 shares, whatever the next open is. At the fill, $1,000 / 50 = 20."""
        rows = [flat(40.0, 1.0, x=1000.0), flat(50.0), flat(50.0)]
        _, _, b = hand(rows, notional, size_at="decision")
        self.assertEqual([b["entry_size"][0], b["entry_qty"][1]], [25.0, 25.0])
        self.assertTrue(math.isnan(b["entry_size"][1]))
        _, _, b = hand(rows, notional)
        self.assertTrue(math.isnan(b["entry_size"][0]))
        self.assertEqual(b["entry_qty"][1], 20.0)

    def test_the_costs_are_in_the_decision_price(self):
        """A buy at a close of 39.5 with a slippage of 0.5 is priced at 40, a sell at 39."""
        for side, want in ((1.0, 25.0), (-1.0, -1000.0 / 39.0)):
            _, _, b = hand([flat(39.5, side, x=1000.0), flat(39.5)], notional, size_at="decision",
                           costs=Costs(slippage=0.5))
            self.assertEqual(b["entry_size"][0], want)

    def test_a_resting_entry_is_sized_at_its_own_level(self):
        """A buy stop at 50 with $1,000 is 20 shares, though the close is 40 and it fills on a gap at 52; a stop-limit
        at its stop; a buy limit at 25 is 40 shares."""
        for entry, level, open_, want in (("stop", 50.0, 52.0, 20.0), ("stop_limit", 50.0, 50.25, 20.0),
                                          ("limit", 25.0, 24.0, 40.0)):
            _, _, b = hand([flat(40.0, 1.0, level, 1000.0), flat(open_)], notional, entry=entry, size_at="decision")
            with self.subTest(entry=entry):
                self.assertEqual([b["entry_size"][0], b["entry_qty"][1], b["entry_price"][1]], [want, want, open_])

    def test_risk_measures_the_stop_from_the_decision_price(self):
        """$100 at risk, a buy stop at 50 and a stop 2% below the fill: a distance of 1, so 100 shares, and the frozen
        stop is still priced from the fill."""
        _, _, b = hand([flat(40.0, 1.0, 50.0, 100.0), flat(52.0), flat(52.0)], risk, entry="stop",
                       stop_=from_entry(-0.02), size_at="decision")
        self.assertEqual(b["entry_qty"][1], 100.0)
        self.assertAlmostEqual(b["stop"][1], 50.96)

    def test_percent_of_equity_reads_the_open_position(self):
        """Long 100 from 10 with $1,000: at a close of 15 the equity is $1,500, so 100% of it is 100 at 15 (the cash
        alone, $1,000, would be 66)."""
        rows = [flat(10.0, 1.0, x=100.0), flat(10.0), flat(15.0, -1.0, x=100.0), flat(15.0)]
        _, _, b = hand(rows, percent_of_equity, policy="reverse", size_at="decision", capital=1_000.0, lot=1)
        self.assertEqual([b["entry_qty"][1], b["entry_size"][2], b["entry_qty"][3]], [100.0, -100.0, -100.0])

    def test_lots_round_toward_zero_on_both_sides(self):
        for side in (1.0, -1.0):
            for at in ("fill", "decision"):
                _, _, b = hand([flat(30.0, side, x=1000.0), flat(30.0)], notional, size_at=at, lot=1)
                self.assertEqual(b["entry_qty"][1], side * 33.0)
        _, _, b = hand([flat(30.0, 1.0, x=1000.0), flat(30.0)], notional, lot=10)
        self.assertEqual(b["entry_qty"][1], 30.0)

    def test_a_size_a_hair_below_whole_lots_snaps(self):
        """0.3 units in lots of 0.1 is 3 lots, though 0.3 / 0.1 is 2.9999999999999996 in floats."""
        for at in ("fill", "decision"):
            _, _, b = hand([flat(30.0, 1.0, x=0.3), flat(30.0)], units, size_at=at, lot=0.1)
            self.assertEqual(b["entry_qty"][1], 0.3)

    def test_zero_lots_places_nothing(self):
        """W0953: at the decision the order never goes out; at the fill it does and buys nothing."""
        _, _, b = hand([flat(30.0, 1.0, x=20.0), flat(30.0)], notional, size_at="decision", lot=1)
        self.assertEqual([b["next_entry"][0], b["size_zero"][0], b["position"][1]], [0.0, 1.0, 0.0])
        _, _, b = hand([flat(30.0, 1.0, x=20.0), flat(30.0)], notional, lot=1)
        self.assertEqual([b["next_entry"][0], b["size_zero"][0], b["size_zero"][1], b["position"][1]],
                         [1.0, 0.0, 1.0, 0.0])

    def test_a_bad_size_places_no_order_and_keeps_the_old_one(self):
        """D4: NaN, 0, negative and infinite sizes. A resting entry already waiting stays."""
        for x in (nan, 0.0, -5.0, inf):
            for at in ("fill", "decision"):
                _, _, b = hand([flat(30.0, 1.0, 40.0, 5.0), flat(30.0, 1.0, 35.0, x), flat(41.0)], units,
                               entry="stop", size_at=at)
                with self.subTest(x=x, at=at):
                    self.assertEqual([b["size_invalid"][1], b["entry_stop"][1], b["entry_qty"][2]], [1.0, 40.0, 5.0])

    def test_a_reversal_without_a_size_keeps_the_position(self):
        rows = [flat(30.0, 1.0, x=5.0), flat(30.0, -1.0, x=nan), flat(31.0, -1.0, x=3.0), flat(31.0)]
        _, _, b = hand(rows, units, policy="reverse", size_at="decision")
        self.assertEqual([b["position"][2], b["position"][3], b["size_invalid"][1]], [5.0, -3.0, 1.0])

    def test_the_size_is_read_at_the_decision(self):
        """The size of the fill's own bar is never read (D4)."""
        for at in ("fill", "decision"):
            _, _, b = hand([flat(30.0, 1.0, 40.0, 5.0), flat(30.0, x=9.0), flat(41.0, x=11.0)], units, entry="stop",
                           size_at=at)
            self.assertEqual(b["entry_qty"][2], 5.0)

    def test_cash_short(self):
        """W0954: 25 shares sized at 40 cost $1,250 at an open of 50, with $1,000 in the account. A short, a fill the
        cash covers, and contracts don't count."""
        def short(rows, size=percent_of_equity, **kw):
            return hand(rows, size, size_at="decision", capital=1_000.0, **kw)[2]["cash_short"][1]
        self.assertEqual(short([flat(40.0, 1.0, x=100.0), flat(50.0)]), 1.0)
        self.assertEqual(short([flat(40.0, 1.0, x=100.0), flat(40.0)]), 0.0)
        self.assertEqual(short([flat(40.0, -1.0, x=100.0), flat(50.0)]), 0.0)
        self.assertEqual(short([flat(40.0, 1.0, x=100.0), flat(50.0)], margin=Margin(0.5, 0.25, 0.5)), 0.0)
        self.assertEqual(short([flat(40.0, 1.0, x=3.0), flat(50.0)], lambda x: contracts(x, point_value=20.0)), 0.0)

    def test_the_margin_cut_still_acts_at_the_fill(self):
        """§3.6: 25 shares sized at 40; at 50 with a 100% margin, $1,000 buys 20."""
        _, _, b = hand([flat(40.0, 1.0, x=100.0), flat(50.0)], percent_of_equity, size_at="decision", capital=1_000.0,
                       margin=Margin(1.0, 0.5, 0.5))
        self.assertEqual([b["entry_size"][0], b["entry_qty"][1], b["margin_capped"][1]], [25.0, 20.0, 1.0])

    def test_the_contract_limit_at_the_decision(self):
        """Design 0037 §9: the lot, then the limit toward zero to the lot: 50 shares, a limit of 25, lots of 10."""
        rules_ = AccountRules(max_contracts=25, daily_loss=DailyLoss(5_000.0), calendar="24/7")

        def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio) -> Orders:
            return Orders(entry=sig)
        s = Strategy(rules, "limit", size=units(50), size_at="decision", lot=10, account_rules=rules_, bar="1h")
        df = pd.DataFrame({k: [30.0] * 3 for k in ("open", "high", "low", "close")} | {"sig": [1.0, 0.0, 0.0]},
                          index=pd.date_range("2024-01-01", periods=3, freq="1h", tz="UTC"))
        for e in ENGINES:
            b = quiet(s.backtest, df, engine=e).bars
            self.assertEqual([b["entry_size"].iloc[0], b["entry_qty"].iloc[1], b["rule_cut"].iloc[0],
                              b["rule_cut"].iloc[1]], [20.0, 20.0, 1.0, 0.0])

    def test_a_split_while_the_entry_waits(self):
        """A decided 25 shares is 50 after a 2-for-1 split, and 2 (of 2.5) after a 1-for-10; a size series in units
        too, while an amount of money stays."""
        def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio, x: Ratio) -> Orders:
            return Orders(entry=sig, size=units(x))
        for q, px, want in ((2.0, 20.0, 50.0), (0.1, 400.0, 2.0)):
            for at in ("fill", "decision"):
                s = Strategy(rules, "split", size_at=at, lot=1, splits=True)
                df = pd.DataFrame({k: [40.0, px] for k in ("open", "high", "low", "close")}
                                  | {"sig": [1.0, 0.0], "x": [25.0, nan], "_split": [1.0, q]})
                for e in ENGINES:
                    with self.subTest(q=q, at=at, engine=e):
                        self.assertEqual(quiet(s.backtest, df, engine=e).bars["entry_qty"][1], want)

    def test_a_tick_grid(self):
        """On a 0.25 grid a buy stop at 50.1 rests at 50.25: $1,005 is 20 shares there."""
        _, _, b = hand([flat(40.0, 1.0, 50.1, 1005.0), flat(52.0)], notional, tick=0.25, entry="stop",
                       size_at="decision")
        self.assertEqual([b["entry_stop"][0], b["entry_size"][0]], [50.25, 20.0])

    def test_intents_carry_the_quantity(self):
        s, df, _ = hand([flat(40.0, 1.0, 50.0, 1000.0), flat(41.0), flat(52.0)], notional, entry="stop",
                        size_at="decision")
        for e in ENGINES:
            live = s.live(engine=e)
            steps = [quiet(live.update, **r) for r in live_rows(s, df)]
            want = {"type": "stop", "side": 1, "price": 50.0, "reason": "entry", "qty": 20.0}
            self.assertEqual([st.intents for st in steps], [[want], [want], []])
        s, df, _ = hand([flat(40.0, 1.0, 50.0, 1000.0), flat(41.0)], notional)
        self.assertEqual(quiet(s.live().update, **live_rows(s, df)[0]).intents,
                         [{"type": "market", "side": 1, "reason": "entry"}])


# --- compile time and warnings ---------------------------------------------------------------------
class Checks(unittest.TestCase):
    def codes(self, fn, **kw):
        with self.assertRaises(WeirError) as e:
            Strategy(fn, "c", **kw)
        return [d.code for d in e.exception.diagnostics]

    def test_w0233(self):
        def rules(open: Price, high: Price, low: Price, close: Price, lots: Volume, r: Ratio) -> Orders:
            return Orders(entry=1.0)
        for lot in (0, -1.0, nan, inf, True, 1e-17, 1.0 / 3.0, (1,), "nope", "r", "close"):
            with self.subTest(lot=lot):
                self.assertEqual(self.codes(rules, lot=lot), ["W0233"])
        for lot in (1, 0.001, 100.0, np.float64(0.5), "lots"):
            self.assertEqual(Strategy(rules, "c", lot=lot).ir.to_text().split("\n", 1)[0], "weir-ir 30")

    def test_w0233_on_futures(self):
        import weir.futures as wf
        from futures_roll_compat import CME
        fut = wf.Futures(wf.NQ, roll=wf.Roll.before_expiry(), bar="1h", calendar=CME)
        P = Price(tick=0.25)

        def rules(open: P, high: P, low: P, close: P, lots: Volume) -> Orders:
            return Orders(entry=1.0)
        for lot in (0.5, "lots"):
            self.assertEqual(self.codes(rules, lot=lot, futures=fut), ["W0233"])

    def test_the_size_in_the_rules(self):
        def twice(open: Price, high: Price, low: Price, close: Price, x: Ratio) -> Orders:
            return Orders(entry=1.0, size=units(x))

        def price(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0, size=units(close))

        def money(open: Price, high: Price, low: Price, close: Price, v: Volume) -> Orders:
            return Orders(entry=1.0, size=notional(v))

        def number(open: Price, high: Price, low: Price, close: Price, x: Ratio) -> Orders:
            return Orders(entry=1.0, size=x)

        def no_stop(open: Price, high: Price, low: Price, close: Price, x: Ratio) -> Orders:
            return Orders(entry=1.0, size=risk(x))
        self.assertEqual(self.codes(twice, size=units(5)), ["W0405"])
        for fn in (price, money, number, no_stop):
            with self.subTest(fn=fn.__name__):
                self.assertEqual(self.codes(fn), ["W0405"])

    def test_natural_units_are_taken(self):
        def shares(open: Price, high: Price, low: Price, close: Price, v: Volume) -> Orders:
            return Orders(entry=1.0, size=units(v / 100.0))

        def dollars(open: Price, high: Price, low: Price, close: Price, v: Volume) -> Orders:
            return Orders(entry=1.0, stop=from_entry(-0.1), size=risk(close * v * 0.01))
        for fn in (shares, dollars):
            self.assertTrue(Strategy(fn, "n").ir.sizing)

    def test_an_adjusted_size_is_refused(self):
        from weir import Time

        def rules(t: Time, open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
            return Orders(entry=1.0, size=units(adjusted(volume)))
        self.assertEqual(self.codes(rules), ["W0215"])

    def test_a_constant_in_the_rules_is_a_param(self):
        def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close > lag(close, 1), size=notional(500))

        def plain(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close > lag(close, 1))
        self.assertEqual(Strategy(rules, "s").ir.to_text(), Strategy(plain, "s", size=notional(500)).ir.to_text())

    def test_size_at(self):
        def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0)
        with self.assertRaises(ValueError):
            Strategy(rules, "s", size_at="close")
        self.assertFalse(Strategy(rules, "s", size_at="fill").ir.sizing)
        x = Strategy(rules, "s", size_at="decision")
        self.assertEqual(x.saved_ir().split("\n", 1)[0], "weir-ir 30")

    def test_copies_keep_the_sizing(self):
        def rules(open: Price, high: Price, low: Price, close: Price, x: Ratio) -> Orders:
            return Orders(entry=1.0, size=units(x))
        s = Strategy(rules, "s", size_at="decision", lot=2)
        for t in (s.with_entries(), s._stressed(costs_x=2)):
            self.assertEqual((t.size_at, t.lot, t.ir.sizing), ("decision", 2.0, True))

    def test_only_brokers_with_the_bit_have_its_columns(self):
        def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0)
        cols = set(engine_py.SIZING_OUTPUT_NAMES)
        self.assertFalse(cols & set(Strategy(rules, "s").bar_columns))
        self.assertTrue(cols <= set(Strategy(rules, "s", lot=1).bar_columns))

    def test_the_warnings(self):
        """W0952, W0953 and W0954, once each per backtest, with the count and the first bar."""
        @strategy(size_at="decision", lot=1, capital=1_000)
        def s(open: Price, high: Price, low: Price, close: Price, sig: Ratio, x: Ratio) -> Orders:
            return Orders(entry=sig, size=notional(x), exit=close > 0.0)
        px = [40.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0]
        df = pd.DataFrame({k: px for k in ("open", "high", "low", "close")}
                          | {"sig": [1.0, 0, 1.0, 0, 1.0, 1.0, 0], "x": [1000.0, 0, nan, 0, 20.0, 30.0, 0]})
        for e in ENGINES:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                s.backtest(df, engine=e)
            text = [str(x.message) for x in w if issubclass(x.category, WeirWarning)]
            self.assertEqual([t[:5] for t in text], ["W0952", "W0953", "W0954"])
            self.assertIn("1 entry (the first at 2)", text[0])
            self.assertIn("2 entries (the first at 4)", text[1])
            self.assertIn("1 entry (the first at 1)", text[2])


class SnapshotState(unittest.TestCase):
    def test_a_decided_size_on_the_wrong_side_is_refused(self):
        def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0)
        from weir.snapshot import SnapshotError
        s = Strategy(rules, "s", size=units(5), size_at="decision")
        for q in (-5.0, inf, nan):
            live = s.live(engine="python")
            quiet(live.update, open=1.0, high=1.0, low=1.0, close=1.0)
            broker = next(k for k in vars(live._stream)["kernels"] if isinstance(k, engine_py.Broker)) \
                if "kernels" in vars(live._stream) else None
            if broker is None:
                broker = find_broker(live._stream)
            broker.pend_qty = q
            raw = live.state_bytes()
            for e in ENGINES:
                with self.subTest(q=q, engine=e), self.assertRaises((SnapshotError, ValueError)):
                    load_state(s, raw, engine=e)


def find_broker(x, depth=4):
    """The Broker somewhere inside a Python stream."""
    if isinstance(x, engine_py.Broker):
        return x
    if depth and isinstance(x, (list, tuple)):
        items = x
    elif depth and isinstance(x, dict):
        items = x.values()
    elif depth and hasattr(x, "__dict__"):
        items = vars(x).values()
    else:
        return None
    return next((b for b in (find_broker(i, depth - 1) for i in items) if b is not None), None)


class Compatibility(unittest.TestCase):
    def test_programs_with_constant_sizes_are_unchanged(self):
        """Every digest recorded on main before phase 3 (``sizing_compat.py``)."""
        import sizing_compat
        with open(os.path.join(HERE, "fixtures", "sizing_compat.json")) as f:
            fixture = json.load(f)
        now = sizing_compat.digests()
        self.assertEqual(sorted(fixture), sorted(now))
        for name, d in fixture.items():
            for key, value in d.items():
                if key.endswith("_rust") and weir.engine() != "rust":
                    continue
                with self.subTest(case=name, key=key):
                    self.assertEqual(now[name].get(key), value)


# --- the corpus -----------------------------------------------------------------------------
class Corpus(unittest.TestCase):
    def test_the_corpus_is_not_vacuous(self):
        ev = {k: 0 for k in ("decided", "at_fill", "bad", "zero", "zero_at_fill", "short", "lots", "resting",
                             "reversed", "series", "gap")}
        for sp, s, df, res in single_corpus():
            b = res.bars
            n = int(b["entry_qty"].notna().sum())
            ev["decided" if sp["at"] == "decision" else "at_fill"] += n
            ev["bad"] += int(b["size_invalid"].sum())
            ev["zero" if sp["at"] == "decision" else "zero_at_fill"] += int(b["size_zero"].sum())
            ev["short"] += int(b["cash_short"].sum())
            ev["lots"] += n if sp["lot"] == "lots" else 0
            ev["resting"] += n if sp["entry"] != "market" else 0
            ev["reversed"] += int((b["exit_reason"] == engine_py.REVERSE).sum())
            ev["series"] += n if sp["series"] else 0
            ev["gap"] += int((b["entry_size"].notna() & df["open"].isna()).sum())
        for k, v in ev.items():
            with self.subTest(event=k):
                self.assertGreaterEqual(v, 20, ev)

    def test_the_reference(self):
        for sp, s, df, res in single_corpus():
            with self.subTest(seed=sp["seed"]):
                self.assertEqual(reference_failures(sp, res, df)[0][:3], [])

    def test_invariants(self):
        cases = [(sp["seed"], s, df, res) for sp, s, df, res in single_corpus()] + list(wide_corpus())
        for seed, s, df, res in cases:
            with self.subTest(seed=seed):
                self.assertEqual(invariant_failures(s, res, df)[:3], [])

    def test_rust_equals_python(self):
        if "rust" not in ENGINES:
            self.skipTest("the Rust engine isn't built")
        cases = [(sp["seed"], s, df, res) for sp, s, df, res in single_corpus()] + list(wide_corpus()) \
            + list(panel_corpus())
        for seed, s, df, res in cases:
            with self.subTest(seed=seed):
                other = quiet(s.backtest, df, engine="rust")
                self.assertTrue(same(other.bars.to_numpy(dtype=float), res.bars.to_numpy(dtype=float)))

    def test_the_wide_corpus_reaches_every_block(self):
        n = {k: 0 for k in ("two_exits", "margin", "capacity", "percent", "series", "management", "account", "splits",
                            "decided", "bad", "zero", "limit_cut", "split_waiting")}
        for _, s, df, res in list(wide_corpus()) + list(panel_corpus()):
            b = res.bars
            fills = int(b["entry_qty"].notna().sum())
            n["two_exits"] += int(b["exit2_price"].notna().sum())
            n["margin"] += int((b["margin_capped"] != 0).sum())
            n["capacity"] += int((b["entry_qty"].abs() < b["entry_req"].abs()).sum())
            n["percent"] += fills * s.ir.percent_costs
            n["series"] += fills * s.ir.cost_series
            n["management"] += fills * s.ir.management
            n["account"] += fills * s.ir.account_rules
            n["splits"] += fills * bool(s.splits)
            n["decided"] += fills * (s.size_at == "decision")
            n["bad"] += int(b["size_invalid"].sum())
            n["zero"] += int(b["size_zero"].sum())
            if "rule_cut" in b:
                n["limit_cut"] += int(b["rule_cut"].sum())
            if s.splits and s.size_at == "decision":
                n["split_waiting"] += int(((df["_split"].to_numpy() != 1.0)[1:]
                                           & b["entry_size"].notna().to_numpy()[:-1]).sum())
        for k, v in n.items():
            with self.subTest(block=k):
                self.assertGreaterEqual(v, 5, n)

    def test_futures(self):
        """A futures chain: whole contracts, then whole lots; the decided size survives a roll; Rust == Python and
        live == batch on the chain."""
        import weir.futures as wf
        from futures_roll_compat import CME, chain
        from weir import Time
        ch = chain(72_000, 700)
        fut = wf.Futures(wf.NQ, roll=wf.Roll.before_expiry(), bar="1h", calendar=CME)
        P = Price(tick=0.25)

        def rules(t: Time, open: P, high: P, low: P, close: P) -> Orders:
            up = adjusted(close) > lag(adjusted(close), 6)
            return Orders(entry=where(up, 1.0, -1.0), stop=from_entry(-0.01), when_in_position="reverse",
                          size=risk(where(up, 9_000.0, 25_000.0)))
        for at in ("fill", "decision"):
            s = Strategy(rules, "f", capital=1_000_000, futures=fut, size_at=at, lot=2,
                         costs=Costs(commission_per_unit=2.0, slippage_ticks=1))
            runs = [quiet(s.backtest, ch, engine=e).bars for e in ENGINES]
            q = runs[0]["entry_qty"].dropna()
            self.assertGreater(len(q), 20)
            self.assertTrue(((q % 2) == 0).all())
            for r in runs[1:]:
                self.assertTrue(same(r.to_numpy(dtype=float), runs[0].to_numpy(dtype=float)))


class Guarantees(unittest.TestCase):
    def test_batch_equals_live(self):
        cases = [(sp["seed"], s, df, res) for sp, s, df, res in single_corpus()[:15]] + list(wide_corpus())[:18]
        for seed, s, df, res in cases:
            for engine in ENGINES:
                _, _, live = quiet(live_bars, s, df, engine)
                with self.subTest(seed=seed, engine=engine):
                    self.assertTrue(same(live, matrix(res)))

    def test_live_panels_and_the_log(self):
        cases = [(seed, s, df) for seed, s, df, _ in panel_corpus() if not s.splits][:7]
        for engine in ENGINES:
            self.assertEqual(quiet(check_live, cases, engine), [])

    def test_the_replay(self):
        """The live intents alone give the backtest's fills: their quantities are known when the orders go out."""
        n = 0
        for sp, s, df, res in single_corpus():
            if sp["at"] != "decision" or sp["tick"]:
                continue
            _, steps, _ = quiet(live_bars, s, df, ENGINES[-1])
            with self.subTest(seed=sp["seed"]):
                self.assertEqual(replay_failures(s, df, steps)[:3], [])
            n += int(res.bars["entry_qty"].notna().sum())
        self.assertGreater(n, 300)

    def test_snapshots_split_while_an_entry_waits(self):
        rng = np.random.default_rng(3)
        waiting = 0
        cases = [(sp["seed"], s, df, res) for sp, s, df, res in single_corpus()[:20]] + list(wide_corpus())[:18]
        for seed, s, df, res in cases:
            wait = np.flatnonzero((res.bars["next_entry"] != 0.0).to_numpy())
            ks = {int(rng.integers(1, len(df)))}
            if len(wait) and wait[len(wait) // 2] + 1 < len(df):
                ks.add(int(wait[len(wait) // 2]) + 1)
                waiting += 1
            for k in ks:
                for a, b in [(e, f) for e in ENGINES for f in ENGINES]:
                    live = s.live(engine=a)
                    quiet(live.warmup, df.iloc[:k])
                    again = load_state(s, live.state_bytes(), engine=b)
                    rest = quiet(again.warmup, df.iloc[k:])
                    with self.subTest(seed=seed, k=k, engines=(a, b)):
                        self.assertTrue(same(matrix(rest), matrix(res)[k:]))
        self.assertGreater(waiting, 25)

    def test_causality(self):
        """Changing any input after t (sizes and lots too) changes nothing at or before t."""
        rng = np.random.default_rng(4)
        cases = [(sp["seed"], s, df, res, sp["tick"]) for sp, s, df, res in single_corpus()[:20]]
        cases += [(seed, s, df, res, wide(seed)[1]) for seed, s, df, res in wide_corpus()[:18]]
        for seed, s, df, res, tick in cases:
            cut = int(rng.integers(0, len(df)))
            noisy = perturb(df, np.arange(len(df)) > cut, np.random.default_rng(seed), tick)
            for engine in ENGINES:
                with self.subTest(seed=seed, engine=engine):
                    self.assertTrue(same(matrix(quiet(s.backtest, noisy, engine=engine))[: cut + 1],
                                         matrix(res)[: cut + 1]))

    def test_the_fill_bar_cannot_change_a_decided_size(self):
        """Sharper than causality: with the size fixed at the decision, a new next bar moves the fill's price and
        never its quantity."""
        for sp, s, df, res in single_corpus()[:40]:
            if sp["at"] != "decision" or sp["entry"] != "market":
                continue
            entries = np.flatnonzero(res.bars["entry_qty"].notna())
            for t in entries[:3]:
                noisy = df.copy()
                noisy.iloc[t, [df.columns.get_loc(k) for k in ("open", "high", "low", "close")]] = \
                    float(np.nanmean(df["close"])) // 1 + 3.0
                got = quiet(s.backtest, noisy, engine=ENGINES[-1]).bars["entry_qty"].iloc[t]
                self.assertEqual(got, res.bars["entry_qty"].iloc[t])


class Goldens(unittest.TestCase):
    """``tests/golden/v30_sizing*`` (IR 30) were written once from ``sizing_golden_program`` by the Python engine: its
    programs and data still match them. (``cargo test`` checks that Rust reproduces them.)"""

    def lines(self, name):
        with open(os.path.join(HERE, "golden", name), encoding="utf-8") as f:
            return [ln for ln in f if not ln.startswith("#")]

    def strip(self, text):
        return [ln for ln in text.splitlines() if not ln.startswith(("#", "writer "))]

    def test_one_instrument(self):
        import sizing_golden_program as g
        from test_margin_rust import _unhex
        s, cols = g.columns()
        with open(os.path.join(HERE, "golden", "v30_sizing.weir-ir"), encoding="utf-8") as f:
            self.assertEqual(self.strip(f.read()), self.strip(s.saved_ir()))
        out = np.asarray(quiet(s._program(None).batch, cols))
        golden = self.lines("v30_sizing.golden")
        self.assertEqual(len(golden), g.ROWS)
        for i, line in enumerate(golden):
            ins, outs = line.split("->")
            self.assertTrue(same(np.array([_unhex(v) for v in ins.split()]), np.array([c[i] for c in cols])), i)
            self.assertTrue(same(np.array([_unhex(v) for v in outs.split()]), out[:, i]), i)
        b = quiet(s.backtest, g.frame(), engine="python").bars
        for col, least in (("size_invalid", 5), ("size_zero", 5), ("cash_short", 5)):
            self.assertGreaterEqual(int(b[col].sum()), least, col)

    def test_panel(self):
        import sizing_golden_program as g
        from test_margin_rust import _unhex
        s, grids, presence = g.panel_columns()
        with open(os.path.join(HERE, "golden", "v30_sizing_panel.weir-ir"), encoding="utf-8") as f:
            self.assertEqual(self.strip(f.read()), self.strip(s.saved_ir()))
        cube = np.asarray(quiet(s._program(None).batch_panel, grids, presence))
        golden = self.lines("v30_sizing_panel.panel-golden")
        self.assertEqual(golden[0].split(), ["lanes", str(g.LANES), "rows", str(presence.shape[0])])
        self.assertEqual(len(golden) - 1, int(presence.sum()))
        for line in golden[1:]:
            at, rest = line.split(":")
            r, lane = map(int, at.split())
            outs = rest.split("->")[1]
            self.assertTrue(same(np.array([_unhex(x) for x in outs.split()]), cube[:, r, lane]))
        res = quiet(s.backtest, g.panel_frame(), engine="python")
        self.assertGreaterEqual(int((res.bars["margin_capped"] != 0).sum()), 10)
        self.assertGreaterEqual(int(res.bars["size_zero"].sum()), 5)


# --- planted bugs (§8), each caught, then reverted -------------------------------------------
def all_failures(n_single=40) -> dict:
    out = {"reference": [], "invariants": [], "hand": []}
    for seed in range(n_single):
        sp = draw(seed)
        s, df = build(sp), single_data(sp)
        try:
            res = quiet(s.backtest, df, engine="python")
            out["reference"] += reference_failures(sp, res, df)[0][:1]
            out["invariants"] += invariant_failures(s, res, df)[:1]
        except Exception as e:  # a broken broker can break the readers: a catch too
            out["reference"].append(f"{type(e).__name__}: {e}")
    case = Hand()
    case.failureException = AssertionError
    for name in [n for n in dir(Hand) if n.startswith("test_")]:
        try:
            with mock.patch(f"{__name__}.ENGINES", ["python"]):
                getattr(case, name)()
        except Exception as e:
            out["hand"].append(f"{name}: {str(e)[:160]}")
    return {k: v for k, v in out.items() if v}


B = engine_py.Broker
_orig = {n: getattr(B, n) for n in ("_request", "_sized", "_decided", "_size")}


class PlantedBugs(unittest.TestCase):
    def test_the_checks_pass_without_a_bug(self):
        self.assertEqual(all_failures(), {})

    def caught(self, patch, by):
        with patch:
            found = all_failures()
        self.assertTrue(found, "the bug went unnoticed")
        self.assertEqual(set(by) - set(found), set(), f"caught only by {sorted(found)}")

    def test_a_decision_size_recomputed_at_the_fill(self):
        def request(self, side, raw):
            px, valid, stop_, q, a = _orig["_request"](self, side, raw)
            return px, valid, stop_, self._size(side, px, stop_) if valid else q, a
        self.caught(mock.patch.object(B, "_request", request), {"reference", "invariants", "hand"})

    def test_lots_rounded_to_nearest(self):
        def lot_units(u, lot):
            if lot != lot or lot == 0.0 or u == 0.0:
                return u
            return round(u / lot) * lot
        self.caught(mock.patch.object(engine_py, "lot_units", lot_units), {"reference", "hand"})

    def test_a_size_read_on_the_fill_bar(self):
        step = B.step

        def stepped(self, args):
            if self.sizing and self.size_series and self.pend != 0.0 and args[0] == args[0]:
                self.pend_size = args[self.z_arg]
            return step(self, args)
        self.caught(mock.patch.object(B, "step", stepped), {"reference", "hand"})

    def test_a_resting_entry_sized_at_the_close(self):
        def sized_(self, side, raw, stop_in, args, c, out):
            return _orig["_sized"](self, side, c, stop_in, args, c, out)
        self.caught(mock.patch.object(B, "_sized", sized_), {"reference", "hand"})

    def test_equity_without_the_open_position(self):
        def equity_at(self, px):
            return self.cash
        self.caught(mock.patch.object(B, "_equity_at", equity_at), {"reference", "hand"})


if __name__ == "__main__":
    unittest.main()
