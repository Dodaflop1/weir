"""Design 0022, phase 1: margin, liquidation and financing in the Python reference engine.

- Compatibility: programs without margin or financing keep their IR text,
  fingerprint, outputs, trades and snapshots (``margin_compat.py``, a fixture
  written on main before LUC-106).
- An independent reference of §3.2–§3.3 (``reference``), written from the
  design alone in exact rational arithmetic, with none of the broker's code:
  the entry cut by brute force over the inequality, the liquidation found by
  testing the maintenance inequality at the path's prices, funding events
  counted one by one. Compared with the broker on a random corpus biased to
  lever up and spike: long and short, leverage, liquidations (on fill bars,
  after reversals, through gaps past the bankruptcy price), margin series
  with NaN and out-of-range values, borrow series with NaN (refused shorts),
  funding series with NaN, constant funding on a grid, carry, both deficit
  rules, NaN bars, sleeves on panels with delistings.
- §3.6's invariants on every run, written apart from the kernels.
- Batch == live (the Python stream; the live panel, ``backtest(live.log)`` and
  the Assembler with late ticks), causality, snapshots split at random bars
  (mid-trade with financing accrued, and right after a liquidation), the
  replay of the live intents through a matcher written from §3 alone.
- §8.1's hand cases, ``funding_per_bar`` against a loop over the events in
  ``Fraction``s, routing (IR 16 since phase 2), the warnings, and the planted bugs of §8.5
  that phase 1 can hold, each caught, then reverted.
"""

import functools
import json
import math
import os
import sys
import unittest
import warnings
import decimal
from decimal import Decimal
from fractions import Fraction
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

from test_guarantees import same  # noqa: E402
from test_live_panel import LATE, check_assembler, check_live  # noqa: E402
from test_panel_strategies import row_schedule  # noqa: E402
import weir  # noqa: E402
from weir import (Bool, Capacity, Costs, Margin, Orders, Price, Ratio, Volume, WeirError, WeirWarning,  # noqa: E402
                  as_float, where, contracts, engine_py, from_entry, lag, limit, load_state, notional, orders, panel,
                  percent_of_equity, units)
from weir.ticks import LEVEL_SNAP, LEVEL_SNAP_MAX  # noqa: E402
from weir.margin import funding_per_bar, neumaier  # noqa: E402
from weir.orders import Strategy, delist_flags  # noqa: E402

N_SINGLE = int(os.environ.get("WEIR_MARGIN_SINGLE", "60"))
N_PANEL = int(os.environ.get("WEIR_MARGIN_PANEL", "20"))
STOP, EXIT, REVERSE, CLOSE, LIQ = (engine_py.STOP, engine_py.EXIT, engine_py.REVERSE, engine_py.CLOSE,
                                   engine_py.LIQUIDATION)
# The reference's numbers: 50 significant digits, exact on every float input (a float is a binary fraction with
# at most 53 significant bits), so its rounding is far below the broker's and its own code shares none with it.
decimal.getcontext().prec = 50


def F(x) -> Decimal:
    return Decimal(int(x)) if isinstance(x, (int, np.integer)) else Decimal(float(x))


YEAR = F(31_557_600_000_000)  # 365.25 days in µs
HOUR = 3_600_000_000


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return fn(*args, **kwargs)


# --- the corpus --------------------------------------------------------------------------------
def draw(seed, *, sleeves=None, capital=10_000.0):
    """A random strategy's settings, as plain data (the reference reads these, never the Strategy)."""
    rng = np.random.default_rng(seed)
    sp = {"seed": seed, "sleeves": sleeves, "capital": capital, "pv": 1.0}
    sp["policy"] = ["ignore", "reverse"][int(rng.integers(2))]
    kind = int(rng.integers(4))
    if kind == 0:
        sp["size"] = ("units", float(rng.choice([150, 300, 600])))
    elif kind == 1:
        sp["size"] = ("notional", float(rng.choice([2.0, 4.0, 8.0])) * (capital / (sleeves or 1)))
    elif kind == 2:
        sp["size"] = ("percent", float(rng.choice([200, 400, 800])))
    else:  # contracts with a point value (0014's sizing): every money amount is times it
        sp["size"], sp["pv"] = ("units", float(rng.choice([30, 60, 120]))), 5.0
    sp["rate"] = float(rng.choice([0.0, 0.05])) / 100.0
    sp["unit"] = float(rng.choice([0.0, 0.01]))
    sp["order"] = float(rng.choice([0.0, 1.0]))
    sp["slip"] = float(rng.choice([0.0, 0.0625]))
    sp["stop"] = float(rng.choice([-0.02, -0.06])) if rng.random() < 0.35 else None
    sp["frozen"] = bool(rng.integers(2))
    sp["use_exit"] = rng.random() < 0.3
    sp["use_moc"] = rng.random() < 0.3
    has_margin = rng.random() < 0.85
    has_fin = rng.random() < 0.7 or not has_margin
    if has_margin:
        i = float(rng.choice([0.05, 0.1, 0.2, 0.25, 0.5, 1.0]))
        sp["margin"] = {"initial": i, "maintenance": i * float(rng.choice([0.4, 0.6, 0.9])),
                        "fee": float(rng.choice([0.0, 0.5, 1.0])),
                        "initial_short": float(rng.choice([i, min(1.0, 2 * i)])) if rng.random() < 0.3 else None,
                        "maintenance_short": None, "deficit": ["owe", "forgive"][int(rng.integers(2))]}
        if rng.random() < 0.3:
            m = sp["margin"]
            m["maintenance_short"] = min(0.9 * (m["initial_short"] or i), m["maintenance"] * 1.5, 0.95)
        sp["im"] = rng.random() < 0.3
        sp["mm"] = rng.random() < 0.3
    else:
        sp["margin"], sp["im"], sp["mm"] = None, False, False
    if has_fin:
        sp["borrow_pct"] = float(rng.choice([5.0, 40.0])) if rng.random() < 0.7 else None
        sp["brw"] = sp["borrow_pct"] is not None and rng.random() < 0.5
        sp["cash_pct"] = float(rng.choice([8.0, 30.0])) if rng.random() < 0.5 else None
        sp["fund"] = rng.random() < 0.5
        sp["funding_pct"] = float(rng.choice([0.01, -0.03])) if rng.random() < 0.4 else None
        sp["bar"] = "1h" if (sp["fund"] or sp["funding_pct"] is not None or rng.random() < 0.3) else None
    else:
        sp.update(borrow_pct=None, brw=False, cash_pct=None, fund=False, funding_pct=None, bar=None)
    # drawn last, so the draws above are those of the corpus before limits and capacity joined it
    sp["limit"] = sp["policy"] == "ignore" and rng.random() < 0.4
    sp["capacity"] = float(rng.choice([0.01, 0.05])) if rng.random() < 0.25 else None  # impact k, no cap
    sp["tick"] = None
    return sp


def build(sp, *, name=None):
    """The Strategy for settings ``sp``."""
    tick = sp["tick"]
    P = Price if tick is None else Price(tick=tick)
    stop_r, frozen, policy, use_limit = sp["stop"], sp["frozen"], sp["policy"], sp["limit"]
    use_exit, use_moc, im, mm, brw, fund = sp["use_exit"], sp["use_moc"], sp["im"], sp["mm"], sp["brw"], sp["fund"]

    def rules(open: P, high: P, low: P, close: P, sig: Ratio, ex: Bool, flag: Bool, im_: Ratio, mm_: Ratio,
              brw_: Ratio, fund_: Price) -> Orders:
        kw = {}
        if stop_r is not None:
            kw["stop"] = from_entry(stop_r)
        if use_exit:
            kw["exit"] = ex
        if use_moc:
            kw["exit_on_close"] = lag(flag, 1)
        if im:
            kw["initial_margin"] = im_
        if mm:
            kw["maintenance_margin"] = mm_
        if brw:
            kw["borrow"] = brw_
        if fund:
            kw["funding"] = fund_
        if use_limit:  # a buy limit 0.2% under the close, a sell limit 0.2% over it
            kw["entry_type"] = limit((as_float(close) if tick else close) * (1.0 - sig * 0.002))
        return Orders(entry=sig, when_in_position=policy, frozen=frozen, **kw)

    capacity = Capacity(None, impact=sp["capacity"]) if sp["capacity"] is not None else None
    if capacity is not None:
        def rules_v(open: P, high: P, low: P, close: P, volume: Volume, sig: Ratio, ex: Bool, flag: Bool,
                    im_: Ratio, mm_: Ratio, brw_: Ratio, fund_: Price) -> Orders:
            return rules(open, high, low, close, sig, ex, flag, im_, mm_, brw_, fund_)
        fn = rules_v
    else:
        fn = rules
    kind, v = sp["size"]
    if sp["pv"] != 1.0:
        size = contracts(v, point_value=sp["pv"])
    else:
        size = {"units": units, "notional": notional, "percent": percent_of_equity}[kind](v)
    if tick is None:
        costs = Costs(commission_pct=sp["rate"] * 100.0, commission_per_unit=sp["unit"],
                      commission_per_order=sp["order"], slippage=sp["slip"])
    else:
        costs = Costs(commission_pct=sp["rate"] * 100.0, commission_per_unit=sp["unit"],
                      commission_per_order=sp["order"], slippage_ticks=int(sp["slip"] > 0))
    m = sp["margin"]
    margin = None if m is None else Margin(m["initial"], m["maintenance"], m["fee"], initial_short=m["initial_short"],
                                            maintenance_short=m["maintenance_short"], deficit=m["deficit"])
    return Strategy(fn, name or f"m{sp['seed']}", size=size, costs=costs, capital=sp["capital"],
                    sleeves=sp["sleeves"], margin=margin, borrow_pct=sp["borrow_pct"], cash_pct=sp["cash_pct"],
                    funding_pct=sp["funding_pct"], funding_every="8h" if sp["funding_pct"] is not None else None,
                    bar=sp["bar"], capacity=capacity)


def flipping(rng, n, p):
    out, last = np.zeros(n), 1.0
    for i in np.flatnonzero(rng.random(n) < p):
        last = -last if rng.random() < 0.6 else last
        out[i] = last
    return out


def columns(rng, T, sp, close):
    """The order and financing columns: signals, exits, flags, margin, borrow and funding series, and a volume
    (positive whole numbers around the order sizes, and some +inf: impact only, never a cap)."""
    i = sp["margin"]["initial"] if sp["margin"] else 0.5
    im = np.where(rng.random(T) < 0.5, i, i * 2.0)
    im[rng.random(T) < 0.1] = np.nan
    im[rng.random(T) < 0.03] = -0.5                          # out of range: clamped
    mm = im * 0.5
    mm[rng.random(T) < 0.1] = np.nan
    mm[rng.random(T) < 0.012] = 1.5                          # above initial and above 1: clamped
    brw = rng.choice([3.0, 25.0, 120.0], T)
    brw[rng.random(T) < 0.15] = np.nan                       # not borrowable
    fund = np.where(np.arange(T) % 8 == 7, rng.integers(-40, 60, T) / 1024.0 * close / 100.0, 0.0)
    fund[rng.random(T) < 0.05] = np.nan
    volume = rng.integers(20, 5_000, T).astype(float)
    volume[rng.random(T) < 0.05] = np.inf
    return {"sig": flipping(rng, T, 0.2), "ex": (rng.random(T) < 0.08).astype(float),
            "flag": (rng.random(T) < 0.15).astype(float), "im_": im, "mm_": mm, "brw_": brw, "fund_": fund,
            "volume": volume}


def prices(rng, T, nan_rate=0.0, tick=None):
    """Spiky OHLC: integer walks over 1024 with gaps of up to 40% and intrabar spikes of up to 45%."""
    close = np.maximum(np.cumsum(rng.integers(-1500, 1501, T)) + 102_400, 30_000).astype(float)
    gap = np.where(rng.random(T) < 0.08, rng.integers(-40_000, 40_001, T), 0)
    open_ = np.maximum(np.r_[close[:1], close[:-1]] + gap, 10_000)
    spike = np.where(rng.random(T) < 0.1, rng.integers(0, 45_000, T), 0)
    side = rng.random(T) < 0.5
    high = np.maximum(open_, close) + rng.integers(0, 1200, T) + np.where(side, spike, 0)
    low = np.maximum(np.minimum(open_, close) - rng.integers(0, 1200, T) - np.where(side, 0, spike), 2_000)
    o, h, lo, c = (x / 1024.0 for x in (open_, high, low, close))
    if tick:
        o, h, lo, c = (np.round(x / tick) * tick for x in (o, h, lo, c))
        h, lo = np.maximum.reduce([h, o, c]), np.minimum.reduce([lo, o, c])
    nan = rng.random(T) < nan_rate
    for x in (o, h, lo, c):
        x[nan] = np.nan
    return o, h, lo, c


def single_data(sp, T=320):
    rng = np.random.default_rng(10_000 + sp["seed"])
    o, h, lo, c = prices(rng, T, nan_rate=0.02 * (sp["seed"] % 3 == 1), tick=sp["tick"])
    df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c},
                      index=pd.date_range("2024-01-01", periods=T, freq="1h"))
    return df.assign(**columns(rng, T, sp, np.nan_to_num(c, nan=100.0)))


def panel_data(sp):
    """A long panel of 2 to 6 instruments listing and delisting at random hours, with missing rows."""
    rng = np.random.default_rng(20_000 + sp["seed"])
    n, T = int(rng.integers(2, 7)), 160
    times = pd.date_range("2024-01-01", periods=T, freq="1h")
    parts = []
    for j in range(n):
        a = 0 if rng.random() < 0.5 else int(rng.integers(0, T // 2))
        b = T if rng.random() < 0.5 else int(rng.integers(a + 10, T + 1))
        o, h, lo, c = prices(rng, b - a, nan_rate=0.01)
        df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c}).assign(
            **columns(rng, b - a, sp, np.nan_to_num(c, nan=100.0)))
        keep = rng.random(b - a) >= 0.08
        keep[0] = True
        df = df[keep]
        df.index = pd.MultiIndex.from_arrays([times[a:b][keep], [f"X{j}"] * int(keep.sum())], names=["t", "inst"])
        parts.append(df)
    return pd.concat(parts).sort_index(level=0, kind="stable")


@functools.lru_cache(maxsize=None)
def single_corpus():
    out = []
    for seed in range(N_SINGLE):
        sp = draw(seed)
        if seed % 4 == 3 and sp["capacity"] is None:  # a quarter on a tick grid (impact in ticks isn't drawn)
            sp["tick"] = 0.25
        s = build(sp)
        df = single_data(sp)
        out.append((sp, s, df, quiet(s.backtest, df, engine="python")))
    return out


@functools.lru_cache(maxsize=None)
def panel_corpus():
    out = []
    for seed in range(100, 100 + N_PANEL):
        sp0 = draw(seed)
        df = panel_data(sp0)
        n = df.index.get_level_values(1).nunique()
        sp = draw(seed, sleeves=n, capital=10_000.0 * n)
        if sp["capacity"] is None:
            df = df.drop(columns="volume")  # only a capacity strategy reads it (the live log has its inputs)
        s = build(sp)
        out.append((sp, s, df, quiet(s.backtest, df, engine="python")))
    return out


# --- the reference: §3.2-§3.3 in exact arithmetic, from the design alone -----------------------
def fr(x):
    return None if x is None or x != x else F(x)


def on_grid(level, tick, up):
    """0002's placement of a level on a tick grid (§4.4 there), on the exact level: the nearest grid point when
    within its snap window (``LEVEL_SNAP`` of the tick count, at most ``LEVEL_SNAP_MAX``), else up or down."""
    scaled = level / tick
    whole = scaled.to_integral_value(rounding=decimal.ROUND_FLOOR)
    nearest = whole + (1 if scaled - whole >= F(0.5) else 0)
    if abs(scaled - nearest) <= min(abs(nearest) * F(LEVEL_SNAP), F(LEVEL_SNAP_MAX)):
        return nearest * tick
    return (whole + (1 if scaled != whole else 0) if up else whole) * tick


def reference(sp, d, t_us, delisted=False, choices=None):
    """One instrument's account bar by bar, in 50-digit decimals. ``d``: column -> array; ``t_us``: µs.

    ``choices``: {bar: True/False} for the ties floats can't resolve (equity exactly at maintenance at the
    open: liquidated at the open, or a hair inside the bar); a tie not in it is taken at the open and marked.
    Returns per-bar dicts: position, cash, equity, liq (the level for the next bar), maint, the exits
    [reason, price, slot P&L], the entry (price, qty), the counts, the cumulative financing."""
    choices = choices or {}
    T = len(t_us)
    tick = F(sp["tick"]) if sp["tick"] else None
    pv = F(sp["pv"])
    pol_rev = sp["policy"] == "reverse"
    kind, size_v = sp["size"]
    size_v = F(size_v) / 100 if kind == "percent" else F(size_v)
    rate, unit, order = F(sp["rate"]), F(sp["unit"]), F(sp["order"])
    adv = (tick if sp["slip"] > 0 else F(0)) if tick else F(sp["slip"])
    k_imp = F(sp["capacity"]) if sp["capacity"] is not None else None
    stop_r = fr(sp["stop"])
    m = sp["margin"]
    if m:
        c_i, c_m = F(m["initial"]), F(m["maintenance"])
        c_is = F(m["initial_short"]) if m["initial_short"] is not None else c_i
        c_ms = F(m["maintenance_short"]) if m["maintenance_short"] is not None else c_m
        fee, forgive = F(m["fee"]) / 100, m["deficit"] == "forgive"
        rates = {1: [c_i, c_m], -1: [c_is, c_ms]}
    fin_on = (any(sp[k] is not None for k in ("borrow_pct", "cash_pct", "funding_pct"))
              or (sp["bar"] is not None and sp["fund"]))
    b_const = F(sp["borrow_pct"]) / 100 if sp["borrow_pct"] is not None else F(0)
    k_rate = F(sp["cash_pct"]) / 100 if sp["cash_pct"] is not None else F(0)
    f_rate = F(sp["funding_pct"]) / 100 if sp["funding_pct"] is not None else F(0)
    every, bar_us = 8 * HOUR, HOUR

    cash, qty, avg, ecomm, fin = F(sp["capital"]) / (sp["sleeves"] or 1), F(0), None, F(0), F(0)
    pend, pend_lim, pend_exit, stop = 0, None, False, None
    t_prev, gskip, w_last = None, F(0), None
    cum = {"funding": F(0), "borrow": F(0), "carry": F(0)}
    rows = []

    def sign(x):
        return (x > 0) - (x < 0)

    def comm(q, px):
        return rate * abs(q) * pv * px + unit * abs(q) + order

    def level(st):
        """The price where equity meets maintenance: cash + q pv (p - avg) = m |q| pv p, one formula for both
        sides; None when no positive price solves it for a long. On a grid, placed against the trader."""
        q = st["qty"]
        mm = rates[sign(q)][1]
        p = (q * pv * st["avg"] - st["cash"]) / (q * pv - mm * abs(q) * pv)
        if q > 0 and p <= F(1e-9) * st["avg"]:  # an unlevered long (or one within rounding of it): no level
            return None
        return on_grid(p, tick, q > 0) if tick else p

    def slack(st, p):
        """equity - maintenance at price p, and the tolerance below which floats can't tell its sign."""
        q = st["qty"]
        notional = abs(q) * pv * p
        return st["cash"] + q * pv * (p - st["avg"]) - rates[sign(q)][1] * notional, F(1e-12) * notional

    for j in range(T):
        o, h, lo, c = (fr(d[k][j]) for k in ("open", "high", "low", "close"))
        row = {"exits": [], "entry": None, "capped": 0, "clamped": 0, "refused": 0, "forgiven": F(0)}
        if o is None or h is None or lo is None or c is None:
            if sp["fund"] and d["fund_"][j] == d["fund_"][j]:
                gskip += F(d["fund_"][j])
            row.update(position=qty, cash=None, equity=None, skipped=True, **cum)
            rows.append(row)
            continue
        row["skipped"] = False
        w_open = w_last  # the open reference: the decision bar's volume (the last bar stepped)
        w_bar = F(d["volume"][j]) if "volume" in d else F("Infinity")
        u = F(0)

        def moved(raw, side, W, q):
            """The fill price: raw moved by slippage, and by 0021's impact on the bar's running total."""
            nonlocal u
            if k_imp is None:
                return raw + side * adv
            u += abs(q)
            imp = F(0) if W.is_infinite() else raw * (k_imp * (u / W).sqrt())
            return raw + side * (adv + imp)

        def close_(raw, reason, W):
            nonlocal qty, avg, cash, ecomm, fin, stop
            side = sign(qty)
            q = -qty
            px = moved(raw, -side, W, q)
            pnl = qty * pv * (px - avg) - comm(q, px)
            if reason == LIQ:
                pnl -= fee * abs(q) * pv * px
            cash += pnl
            row["exits"].append([reason, px, pnl - ecomm - fin])
            qty, avg, ecomm, fin, stop = F(0), None, F(0), F(0), None
            if reason == LIQ and forgive and cash < 0:
                row["forgiven"] += -cash
                row["exits"][-1][2] += -cash
                cash = F(0)

        def open_(side, raw, W):
            nonlocal qty, avg, cash, ecomm, stop
            px = raw + side * adv  # before impact: the size and the margin cut read it (§3.3)
            q = side * size_v if kind == "units" else (side * size_v / (px * pv) if kind == "notional"
                                                        else side * (size_v * cash) / (px * pv))
            if kind == "percent" and not m and cash <= 0:
                q = F(0)  # LUC-128: no equity to size from, no entry (margin's cut below handles its own)
            if m:
                i = rates[side][0]
                E = cash
                if E <= 0:
                    row["capped"], q = 1, F(0)
                else:
                    # brute force over the inequality E - comm(q) >= i |q| pv px: the largest |q| that satisfies it
                    def fits(a):
                        return E - comm(a, px) >= i * a * pv * px
                    if not fits(abs(q)):
                        lo_q, hi_q = F(0), abs(q)
                        if not fits(lo_q):
                            hi_q = F(0)
                        for _ in range(170):
                            mid = (lo_q + hi_q) / 2
                            lo_q, hi_q = (mid, hi_q) if fits(mid) else (lo_q, mid)
                        need = i * abs(q) * pv * px
                        if need > E * (1 + F(1e-12)):  # beyond the commission's room
                            row["capped"] = 1
                        elif need > E * (1 - F(1e-12)):
                            row["capped_tie"] = True  # the request needs exactly the equity: either count is right
                        q = side * lo_q
            if q != 0:
                fill = moved(raw, side, W, q)
                cm = comm(q, fill)
                cash -= cm
                qty, avg, ecomm = q, fill, cm
                # a frozen stop is placed for the order's side, a re-read one for the position's (they differ only
                # when a size on negative cash flips the order: a broker quirk older than margin)
                lvl_side = side if sp["frozen"] else sign(q)
                stop = None
                if stop_r is not None:
                    stop = fill * (1 + lvl_side * stop_r)
                    stop = on_grid(stop, tick, lvl_side < 0) if tick else stop
                row["entry"] = (fill, q)

        u_open, bracket, start = qty, False, o
        if pend != 0 and pend_lim is None:
            side = pend
            if qty != 0:
                close_(o, REVERSE, w_open)
            open_(side, o, w_open)
            pend, u_open = 0, qty
        elif pend != 0 and qty == 0:  # a resting limit, only while flat
            side, lim = pend, pend_lim
            hit = (o <= lim, lo <= lim) if side > 0 else (o >= lim, h >= lim)
            if hit[0] or hit[1]:
                raw = o if hit[0] else lim
                open_(side, raw, w_open if hit[0] else w_bar)
                pend, pend_lim = 0, None
                if hit[0]:
                    u_open = qty
                else:
                    start = raw  # the position exists from the limit on: its level's path starts there
        elif pend_exit and qty != 0:
            close_(o, EXIT, w_open)
            u_open = qty
        elif qty != 0:
            bracket = True
            side = sign(qty)
            st = {"qty": qty, "avg": avg, "cash": cash}
            L = level(st) if m else None
            # the adverse levels the path can reach first: the nearer one wins, the trader's stop on a tie
            cands = [(x, why) for x, why in ((stop, STOP), (L, LIQ)) if x is not None]
            if cands:
                x, why = (max if side > 0 else min)(cands, key=lambda a: (a[0], a[1] == STOP) if side > 0
                                                    else (a[0], a[1] != STOP))
                if why == LIQ and stop is not None and stop == L:
                    why = STOP
                gap = o <= x if side > 0 else o >= x
                touch = lo <= x if side > 0 else h >= x
                if gap or touch:
                    if gap:
                        u_open = F(0)
                    close_(o if gap else x, why, w_open if gap else w_bar)
        if m and not bracket and qty != 0:
            st = {"qty": qty, "avg": avg, "cash": cash}
            side = sign(qty)
            at_start, tol = slack(st, start)
            L = level(st)
            if tick:  # on a grid the level itself, rounded against the trader, decides
                past = L is not None and ((start <= L) if side > 0 else (start >= L))
                tie = False
            else:
                past, tie = at_start <= tol, abs(at_start) <= tol
            if tie:
                row["tie"] = True
                past = choices.get(j, True)
            if past:
                close_(start, LIQ, w_open if start == o else w_bar)
                if start == o:
                    u_open = F(0)
            elif L is not None and ((lo <= L) if side > 0 else (h >= L)):
                close_(L, LIQ, w_bar)
        pend_exit = False
        moc = (sp["use_moc"] and j > 0 and d["flag"][j - 1] == 1.0) or (delisted and j == T - 1)
        if moc and qty != 0:
            close_(c, CLOSE, w_bar)
        if fin_on:
            g = gskip
            if sp["fund"] and d["fund_"][j] == d["fund_"][j]:
                g += F(d["fund_"][j])
            if f_rate != 0:
                start_t = int(t_prev) + bar_us if t_prev is not None else int(t_us[j])
                end = int(t_us[j]) + bar_us
                n, k = 0, start_t // every + 1
                while k * every <= end:  # every settlement of the grid in (start, end], one by one
                    n, k = n + 1, k + 1
                g += f_rate * n * c
            funding, borrow, carry = u_open * pv * g, F(0), F(0)
            if qty != 0 and t_prev is not None:
                dt = F(int(t_us[j]) - int(t_prev))
                if qty < 0:
                    b = F(d["brw_"][j]) / 100 if sp["brw"] and d["brw_"][j] == d["brw_"][j] else b_const
                    borrow = b * dt / YEAR * (-qty) * pv * c
                else:
                    owed = qty * pv * c - (cash + qty * pv * (c - avg))
                    carry = k_rate * dt / YEAR * owed if owed > 0 else F(0)
            cash -= funding + borrow + carry
            cum = {"funding": cum["funding"] + funding, "borrow": cum["borrow"] + borrow,
                   "carry": cum["carry"] + carry}
            if qty != 0:
                fin += funding + borrow + carry
            elif funding != 0:
                row["exits"][-1][2] -= funding
                if m and forgive and cash < 0 and any(e[0] == LIQ for e in row["exits"]):
                    row["forgiven"] += -cash
                    row["exits"][-1][2] += -cash
                    cash = F(0)
            t_prev, gskip = t_us[j], F(0)
        e = d["sig"][j]
        no_borrow = sp["brw"] and d["brw_"][j] != d["brw_"][j]
        if e == e and e != 0:
            side = 1 if e > 0 else -1
            held = sign(qty)
            if sp["limit"]:  # a limit rests even while in a position; a NaN price places nothing
                if side < 0 and no_borrow:
                    row["refused"] = 1
                else:
                    raw = float(d["close"][j]) * (1.0 - float(e) * 0.002)  # the rule's own float arithmetic
                    if raw == raw:
                        pend, pend_lim = side, (on_grid(F(raw), tick, side < 0) if tick else F(raw))
            elif held == 0 or (pol_rev and held != side):
                if side < 0 and no_borrow:
                    row["refused"] = 1
                else:
                    pend = side
        if pend < 0 and pend_lim is not None and no_borrow:
            pend, pend_lim, row["refused"] = 0, None, 1  # a resting short limit can't fill unborrowable
        if not (pend != 0 and pend_lim is None) and qty != 0 and sp["use_exit"] and d["ex"][j] == 1.0:
            pend_exit = True
        if m:
            ser_i = fr(d["im_"][j]) if sp["im"] else None
            ser_m = fr(d["mm_"][j]) if sp["mm"] else None
            own_is, own_ms = m["initial_short"] is not None, m["maintenance_short"] is not None
            for side, (ci, cmm, own_i, own_m) in ((1, (c_i, c_m, False, False)), (-1, (c_is, c_ms, own_is, own_ms))):
                # §3.1 as the owner decided: a series value applies unless an explicit short constant wins; one
                # out of range is missing on this bar (the constant applies) and counted
                i1 = ci if own_i or ser_i is None else ser_i
                if not own_i and ser_i is not None and ser_i < F(1e-6):
                    i1, row["clamped"] = ci, 1
                m1 = cmm if own_m or ser_m is None else ser_m
                if not own_m and ser_m is not None and not (F(0) <= ser_m <= F(1 - 1e-6) and ser_m <= i1):
                    m1, row["clamped"] = cmm, 1
                if m1 > i1:  # a series initial below the constant maintenance: out of range as well
                    i1, row["clamped"] = ci, 1
                rates[side] = [i1, m1]
            row["liq"] = level({"qty": qty, "avg": avg, "cash": cash}) if qty != 0 else None
            row["maint"] = rates[sign(qty)][1] * abs(qty) * pv * c if qty != 0 else F(0)
        w_last = w_bar
        row.update(position=qty, cash=cash, equity=cash + (qty * pv * (c - avg) if qty != 0 else 0), **cum)
        rows.append(row)
    return rows


def _close(a, b, scale):
    return abs(float(a) - float(b)) <= 1e-9 * max(scale, abs(float(b)))


def compare(sp, bars, rows, label="", upto=None) -> list:
    """The broker's bars against the reference's rows: positions, cash, equity, every exit's reason, price
    and slot P&L, entries, levels, the requirement, the counts and the financing totals (up to bar ``upto``)."""
    out = []
    scale = sp["capital"] / (sp["sleeves"] or 1) * sp["pv"]
    b = {c: bars[c].to_numpy() for c in bars.columns}
    for j, r in enumerate(rows):
        if upto is not None and j > upto:
            break
        where = f"{label} seed {sp['seed']} bar {j}"
        if not _close(b["position"][j], r["position"], 1.0):
            out.append(f"{where}: position {b['position'][j]} != {float(r['position'])}")
            return out  # everything after diverges
        if r["skipped"]:
            continue
        for k in ("cash", "equity"):
            if not _close(b[k][j], r[k], scale):
                out.append(f"{where}: {k} {b[k][j]} != {float(r[k])}")
                return out
        got = [(b["exit_reason"][j], b["exit_price"][j], b["trade_pnl"][j])] if b["exit_price"][j] == b[
            "exit_price"][j] else []
        if b["exit2_price"][j] == b["exit2_price"][j]:
            got.append((b["exit2_reason"][j], b["exit2_price"][j], b["exit2_pnl"][j]))
        if [g[0] for g in got] != [e[0] for e in r["exits"]]:
            out.append(f"{where}: exits {[g[0] for g in got]} != {[e[0] for e in r['exits']]}")
            return out
        for g, e in zip(got, r["exits"]):
            if not (_close(g[1], e[1], 100.0) and _close(g[2], e[2], scale)):
                out.append(f"{where}: exit {g} != {tuple(map(float, e))}")
        if (r["entry"] is None) != (b["entry_price"][j] != b["entry_price"][j]) or (
                r["entry"] is not None and not (_close(b["entry_qty"][j], r["entry"][1], 1.0)
                                                and _close(b["entry_price"][j], r["entry"][0], 100.0))):
            out.append(f"{where}: entry {b['entry_price'][j], b['entry_qty'][j]} != {r['entry']}")
        for k, col in (("capped", "margin_capped"), ("clamped", "margin_clamped"), ("refused", "borrow_refused")):
            if float(b[col][j]) != float(r[k]) and not (k == "capped" and r.get("capped_tie")):
                out.append(f"{where}: {col} {b[col][j]} != {r[k]}")
        if not _close(b["forgiven"][j], r["forgiven"], scale):
            out.append(f"{where}: forgiven {b['forgiven'][j]} != {float(r['forgiven'])}")
        for k in ("funding", "borrow", "carry"):
            if not _close(b[k][j], r[k], scale):
                out.append(f"{where}: {k} {b[k][j]} != {float(r[k])}")
        if sp["margin"]:
            L = r["liq"]
            if (L is None) != (b["liq_price"][j] != b["liq_price"][j]) or (
                    L is not None and not _close(b["liq_price"][j], L, 100.0)):
                out.append(f"{where}: liq_price {b['liq_price'][j]} != {L if L is None else float(L)}")
            if not _close(b["maintenance"][j], r["maint"], scale):
                out.append(f"{where}: maintenance {b['maintenance'][j]} != {float(r['maint'])}")
        if out:
            return out
    return out


def times_us(index) -> np.ndarray:
    return pd.DatetimeIndex(index).as_unit("us").asi8.astype(np.int64)


def follow_ties(sp, bars, d, t_us, delisted=False) -> tuple:
    """The reference's rows with each tie resolved the broker's way: at a tie, both branches are run, and the
    one whose bar agrees with the broker's is kept; the comparison then carries on past it. Returns (rows,
    the number of ties)."""
    choices = {}
    while True:
        rows = reference(sp, d, t_us, delisted, choices)
        new = next((j for j, r in enumerate(rows) if r.get("tie") and j not in choices), None)
        if new is None:
            return rows, len(choices)
        for pick in (True, False):
            trial = reference(sp, d, t_us, delisted, {**choices, new: pick})
            if not compare(sp, bars, trial, upto=new):
                choices[new] = pick
                break
        else:
            choices[new] = True  # neither agrees: the comparison will say where


def reference_failures(sp, s, df, res) -> list:
    reference_failures.ties = 0
    if "inst" not in (df.index.names or []):
        d = {c: df[c].to_numpy() for c in df.columns}
        rows, ties = follow_ties(sp, res.bars, d, times_us(df.index))
        reference_failures.ties += ties
        return compare(sp, res.bars, rows)
    flags = delist_flags(panel.grid(panel.from_long(df, {})))
    out = []
    for name in res.instruments:
        rows = res._rows[name]
        one = df.iloc[rows]
        d = {c: one[c].to_numpy() for c in df.columns}
        ref, ties = follow_ties(sp, res[name].bars, d, times_us(one.index.get_level_values(0)),
                                delisted=bool(flags[rows[-1]]))
        reference_failures.ties += ties
        out += compare(sp, res[name].bars, ref, name)
    return out


# --- §3.6's invariants, from the outputs alone ------------------------------------------------
def invariant_failures(sp, s, res, df) -> list:
    """No liquidation leaves a position or is followed by another exit in its bar; the P&L identity with
    financing in the trades; after each entry, equity - commission >= initial * |q| * px (constant rates);
    a position held at a close was above maintenance on the path (constant rates, before financing);
    with "forgive" no liquidation bar ends below 0; with "owe" a negative account after a liquidation
    follows a gap (a fill at the open) or the bar's funding."""
    out = []
    b = res.bars
    m = sp["margin"]
    pos = b["position"].to_numpy()
    eq, cash = b["equity"].to_numpy(), b["cash"].to_numpy()
    o, h, lo, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    r1, r2 = b["exit_reason"].to_numpy(), b["exit2_reason"].to_numpy()
    p1, p2 = b["exit_price"].to_numpy(), b["exit2_price"].to_numpy()
    fund = b["funding"].to_numpy()
    rate, unit, order, pv = sp["rate"], sp["unit"], sp["order"], sp["pv"]
    adv = (sp["tick"] if sp["slip"] else 0.0) if sp["tick"] else sp["slip"]  # whole ticks on a grid
    impact = b["impact"].to_numpy()
    constant = m is not None and not sp["im"] and not sp["mm"]
    prev_cash = sp["capital"] / (sp["sleeves"] or 1)
    for j in range(len(b)):
        liq_here = r1[j] == LIQ or r2[j] == LIQ
        if liq_here:
            if pos[j] != 0.0:
                out.append(f"bar {j}: a liquidation left a position")
            if r1[j] == LIQ and not np.isnan(p2[j]):
                out.append(f"bar {j}: an exit after a liquidation")
            if m and m["deficit"] == "forgive" and eq[j] < 0.0:
                out.append(f"bar {j}: below 0 after a forgiven liquidation")
            if m and m["deficit"] == "owe" and cash[j] < -1e-9:
                # at its level the equity is exactly the maintenance requirement (>= 0), so the fill can leave it
                # below 0 only by the fee and the costs; anything more needs a gap (a fill at the open) or funding
                q0 = abs(b["entry_qty"].iat[j]) if b["entry_qty"].iat[j] == b["entry_qty"].iat[j] else abs(
                    pos[j - 1] if j else 0.0)
                per_unit = impact[j] / (q0 * pv) if q0 else 0.0  # the open moved by slippage and 0021's impact
                at_open = any(r == LIQ and abs(p - o[j]) <= adv + per_unit + 1e-9 * abs(o[j])
                              for r, p in ((r1[j], p1[j]), (r2[j], p2[j])))
                # a limit entry filled inside the bar starts the path at its fill: a level already passed there is
                # a gap of its own (the entry price isn't the open moved by slippage)
                ep = b["entry_price"].iat[j]
                from_limit = ep == ep and abs(abs(ep - o[j]) - adv) > 1e-9 and s.capacity is None
                charged = j > 0 and fund[j] != fund[j - 1]
                px = p1[j] if r1[j] == LIQ else p2[j]
                q = abs(b["entry_qty"].iat[j]) if b["entry_qty"].iat[j] == b["entry_qty"].iat[j] else abs(
                    pos[j - 1] if j else 0.0)
                costs = ((m["fee"] / 100.0 + rate) * q * pv * px + unit * q + order + adv * q * pv
                         + impact[j])  # 0021's impact is a cost of the fill too
                if not (at_open or from_limit or charged) and cash[j] < -costs - 1e-9 * max(1.0, costs):
                    out.append(f"bar {j}: {cash[j]} after a liquidation at its level, beyond its costs {costs}")
        entry_px, entry_q = b["entry_price"].iat[j], b["entry_qty"].iat[j]
        if constant and entry_px == entry_px and s.capacity is None and np.isnan(p1[j]) or (
                constant and entry_px == entry_px and s.capacity is None and engine_py.after_entry(r1[j])):
            # an entry from flat (no reversal before it in the bar): E is the cash at the last close, and the
            # fill price before impact is the entry price (no capacity): E - commission >= initial * |q| * px
            i = m["initial"] if entry_q > 0 else (m["initial_short"] or m["initial"])
            comm = rate * abs(entry_q) * pv * entry_px + unit * abs(entry_q) + order
            need = i * abs(entry_q) * pv * entry_px
            if prev_cash - comm < need - 1e-12 * max(need, 1.0):
                out.append(f"bar {j}: an entry past its initial margin ({prev_cash} - {comm} < {need})")
        if constant and pos[j] != 0.0 and not np.isnan(c[j]) and np.isnan(p1[j]) and np.isnan(b["entry_price"].iat[j]):
            # held across the whole bar with no fill: the adverse extreme did not breach, so neither did the close
            mm = m["maintenance"] if pos[j] > 0 else (m["maintenance_short"] or m["maintenance"])
            before = eq[j] + (fund[j] - fund[j - 1] if j else 0.0) + (
                (b["borrow"].iat[j] - b["borrow"].iat[j - 1] + b["carry"].iat[j] - b["carry"].iat[j - 1]) if j else 0)
            if before < mm * abs(pos[j]) * pv * c[j] * (1.0 - 1e-9) - 1e-9:
                out.append(f"bar {j}: held at a close below maintenance before financing")
        if not np.isnan(cash[j]):
            prev_cash = cash[j]
    # the P&L identity, financing included in the trades
    t, ot = res.trades, res.open_trade
    final = eq[~np.isnan(eq)][-1] if np.any(~np.isnan(eq)) else math.nan
    if not math.isnan(final):
        open_mark = 0.0
        if ot is not None:
            e = ot["entry_bar"]
            q, px = (ot["qty"] * ot["side"]), ot["entry_price"]
            last = int(np.flatnonzero(~np.isnan(eq))[-1])
            ec = rate * abs(q) * pv * px + unit * abs(q) + order
            fin_cols = [b[k].to_numpy() for k in ("funding", "borrow", "carry")]
            fin = sum(f[last] - (f[e - 1] if e else 0.0) for f in fin_cols)
            open_mark = q * pv * (c[last] - px) - ec - fin
        total = res.capital + float(t["pnl"].sum()) + open_mark
        if abs(total - final) > 1e-7 * max(1.0, abs(final), res.capital):
            out.append(f"P&L identity: {total} != final equity {final}")
    return out


# --- live, snapshots, causality ----------------------------------------------------------------
def live_rows(s, df):
    names = [n for n, _ in s.inputs]
    out = []
    for t, row in zip(df.index, df.to_dict("records")):
        row = dict(row)
        if Strategy.TIME_INPUT in names:
            row[Strategy.TIME_INPUT] = t
        out.append({n: row[n] for n in names})
    return out


def live_bars(s, df):
    live = s.live(engine="python")
    steps = [live.update(**r) for r in live_rows(s, df)]
    return live, steps, np.array([[st.values[c] for c in s.bar_columns] for st in steps])


def matrix(res):
    return res.bars[list(res.strategy.bar_columns)].to_numpy()


def perturb(df, rows, rng, tick=None):
    noisy = df.copy()
    k = int(rows.sum())
    o = noisy.loc[rows, "open"].to_numpy()
    c = o * (1.0 + 0.3 * (rng.random(k) - 0.5))
    noisy.loc[rows, "close"] = c
    noisy.loc[rows, "high"] = np.maximum(o, c) * (1.0 + 0.2 * rng.random(k))
    noisy.loc[rows, "low"] = np.minimum(o, c) * (1.0 - 0.2 * rng.random(k))
    for col in ("sig", "fund_", "brw_", "im_", "mm_", "volume"):
        noisy.loc[rows, col] = rng.permutation(noisy.loc[rows, col].to_numpy())
    if tick:  # ticked prices stay on their grid
        for col in ("open", "high", "low", "close"):
            noisy[col] = np.round(noisy[col] / tick) * tick
        noisy["high"] = noisy[["open", "high", "close"]].max(axis=1)
        noisy["low"] = noisy[["open", "low", "close"]].min(axis=1)
    return noisy


# --- the replay: a matcher written from §3 alone ------------------------------------------------
def grid_level(level, tick, up):
    """0002's placement of a float level on a tick grid: snapped to the nearest point when within its window,
    else rounded up or down (the matcher's own copy of the rule)."""
    if not tick or level != level:
        return level
    scaled = level / tick
    nearest = math.floor(scaled + 0.5)
    if abs(scaled - nearest) <= min(abs(nearest) * LEVEL_SNAP, LEVEL_SNAP_MAX):
        return nearest * tick
    return (math.ceil(scaled) if up else math.floor(scaled)) * tick


def replay_failures(sp, s, df, steps) -> list:
    """Each bar's expected fills from the previous step's intents and ``Step.margin``, the bar's prices and
    §3.2: market orders at the open (an entry cut by initial margin from the account the step reported), a
    resting limit while flat (at the open on a gap, else at its price), the bracket stop, and the liquidation
    at the level (or where the path starts, on a gap: the open, or a limit's fill inside the bar): the step's
    own level when nothing filled on the bar, else the level of the position just opened, from §3.2's formula,
    placed on the grid against the trader. Point values and tick grids included; not capacity (its impact
    needs each bar's volume and the decision bar's). The kinds and prices must match ``expected_fills``."""
    out = []
    m = sp["margin"]
    tick, pv = sp["tick"], sp["pv"]
    adv = (tick if sp["slip"] else 0.0) if tick else sp["slip"]
    rate, unit, order = sp["rate"], sp["unit"], sp["order"]

    def comm(q, px):
        return ((abs(q) * pv) * px) * rate + abs(q) * unit + order

    prev = None
    for j, st in enumerate(steps):
        o, h, lo = (df[k].iat[j] for k in ("open", "high", "low"))
        if prev is None or np.isnan(o) or np.isnan(df["close"].iat[j]):
            if not np.isnan(o) and not np.isnan(df["close"].iat[j]):
                prev = st
            continue
        pos, cash = prev.values["position"], prev.values["cash"]
        avg = prev.values["avg_price"]
        want = []
        opened, start = False, o

        def enter(side, raw):
            nonlocal cash, pos, avg, opened
            px = raw + side * adv
            kind, v = sp["size"]
            q = side * v if kind == "units" else (side * (v / (px * pv)) if kind == "notional"
                                                  else side * ((v / 100.0 * cash) / (px * pv)))
            if kind == "percent" and not m and cash <= 0:
                q = 0.0  # LUC-128: no equity to size from, no entry
            if m and not sp["im"]:
                i = m["initial"] if side > 0 else (m["initial_short"] or m["initial"])
                qmax = max((cash - order) / ((px * pv) * (i + rate) + unit), 0.0) if cash > 0 else 0.0
                if abs(q) > qmax:
                    q = side * qmax
            if q != 0.0:
                want.append(("entry", px))
                cash, pos, avg, opened = cash - comm(q, px), q, px, True

        for it in prev.intents:
            if it["type"] == "market" and it["reason"] == "entry":
                if pos != 0.0:
                    px = o - np.sign(pos) * adv
                    cash = cash + pos * pv * (px - avg) - comm(pos, px)
                    want.append(("reverse", px))
                    pos = 0.0
                enter(it["side"], o)
            elif it["type"] == "limit" and it["reason"] == "entry" and pos == 0.0:
                side, lim = it["side"], it["price"]
                gap, touch = ((o <= lim, lo <= lim) if side > 0 else (o >= lim, h >= lim))
                if gap or touch:
                    enter(side, o if gap else lim)
                    start = o if gap else lim
            elif it["type"] == "market" and it["reason"] == "exit":
                want.append(("exit", o - np.sign(pos) * adv))
                pos = 0.0
        if opened and (sp["im"] or sp["mm"]):
            prev = st  # the series' rates aren't in the step: this bar's cut and level can't be predicted from it
            continue
        if pos != 0.0:
            side = np.sign(pos)
            if opened:
                level, stop = math.nan, math.nan  # brackets are never active on their fill bar; the level is
                if m:
                    mm = m["maintenance"] if side > 0 else (m["maintenance_short"] or m["maintenance"])
                    w = abs(pos) * pv
                    level = ((w * avg - cash) / (w * (1 - mm)) if side > 0 else (cash + w * avg) / (w * (1 + mm)))
                    level = grid_level(level, tick, side > 0) if (side < 0 or level > 1e-9 * avg) else math.nan
            else:
                level = prev.margin["level"] if m else math.nan
                stops = [it["price"] for it in prev.intents if it["type"] == "stop"]
                stop = stops[0] if stops else math.nan
            if level == level and abs(level - start) <= 1e-9 * abs(start):
                prev = st  # a tie where the path starts: floats can't resolve it
                continue
            cands = [(x, k) for x, k in ((stop, "stop"), (level, "liquidation")) if x == x]
            if cands:
                # the level the path reaches first: the higher for a long, the lower for a short; the stop on a tie
                if side > 0:
                    x, k = max(cands, key=lambda a: (a[0], a[1] == "stop"))
                else:
                    x, k = min(cands, key=lambda a: (a[0], a[1] != "stop"))
                if (start <= x) if side > 0 else (start >= x):
                    want.append((k, start - side * adv))
                elif (lo <= x) if side > 0 else (h >= x):
                    want.append((k, x - side * adv))
        got = [(f["kind"], f["price"]) for f in st.expected_fills if f["kind"] != "close"]
        if [w[0] for w in want] != [g[0] for g in got] or not all(
                abs(w[1] - g[1]) <= 1e-9 * max(1.0, abs(g[1])) for w, g in zip(want, got)):
            out.append(f"seed {sp['seed']} bar {j}: replay {want} != {got}")
            break
        prev = st
    return out


# --- hand cases --------------------------------------------------------------------------------
def hand(rows, *, size=units(100), capital=10_000.0, margin=None, policy="ignore", costs=None, tick=None,
         stop=None, moc=False, capacity=None, freq="1D", start="2024-01-01", **kw):
    """A strategy reading its entries (``sig``), exits (``ex``), market-on-close (``moc_``) and series from
    the data, and the backtest of ``rows`` (dicts of o, h, l, c and columns)."""
    P = Price if tick is None else Price(tick=tick)
    fields = {k for r in rows for k in r} - {"o", "h", "l", "c"}

    def rules(open: P, high: P, low: P, close: P, sig: Ratio, ex: Bool, moc_: Bool, im_: Ratio, mm_: Ratio,
              brw_: Ratio, fund_: Price, volume: Volume, lim_: P) -> Orders:
        f = {}
        if "lim_" in fields:
            f["entry_type"] = limit(lim_)
        if "im_" in fields:
            f["initial_margin"] = im_
        if "mm_" in fields:
            f["maintenance_margin"] = mm_
        if "brw_" in fields:
            f["borrow"] = brw_
        if "fund_" in fields:
            f["funding"] = fund_
        if stop is not None:
            f["stop"] = stop
        if moc:
            f["exit_on_close"] = lag(moc_, 1)
        return Orders(entry=sig, exit=ex, when_in_position=policy, **f)

    s = Strategy(rules, "hand", size=size, capital=capital, margin=margin, costs=costs or Costs(),
                 capacity=capacity, **kw)
    df = pd.DataFrame({"open": [r["o"] for r in rows], "high": [r.get("h", r["o"]) for r in rows],
                       "low": [r.get("l", r["o"]) for r in rows], "close": [r.get("c", r["o"]) for r in rows]},
                      index=pd.date_range(start, periods=len(rows), freq=freq))
    for col, default in (("sig", 0.0), ("ex", 0.0), ("moc_", 0.0), ("im_", math.nan), ("mm_", math.nan),
                         ("brw_", 5.0), ("fund_", 0.0), ("volume", math.inf), ("lim_", math.nan)):
        df[col] = [r.get(col, default) for r in rows]
    return s, df, quiet(s.backtest, df, engine="python")


def bar(o, h=None, lo=None, c=None, **kw):
    return {"o": o, "h": o if h is None else h, "l": o if lo is None else lo, "c": o if c is None else c, **kw}


def M(i=0.5, m=0.1, fee=1.0, **kw):
    return Margin(initial=i, maintenance=m, liquidation_fee_pct=fee, **kw)


class Hand(unittest.TestCase):
    """§8.1, each number written out by hand."""

    def test_a_short_liquidated_intrabar(self):
        """$10,000, short 100 at 100, maintenance 10%: L = (10,000 + 100*100) / (100 * 1.1); the bar opens at 150
        and trades to 190: the fill is at L, P&L -100 * 81.8181..., fee 1% of 18,181.82, cash 1,636.36."""
        s, df, r = hand([bar(100, sig=-1), bar(100), bar(150, 190, 150, 170), bar(170)], margin=M())
        b = r.bars
        L = (10_000.0 + 100.0 * 100.0) / (100.0 * (1.0 + 0.1))
        self.assertEqual(b["liq_price"].iat[1], L)
        self.assertEqual(b["exit_reason"].iat[2], LIQ)
        self.assertEqual(b["exit_price"].iat[2], L)
        pnl = -100.0 * (L - 100.0)
        self.assertAlmostEqual(pnl, -8181.818181818182, places=8)
        fee = 0.01 * (100.0 * L)
        self.assertAlmostEqual(fee, 181.8181818181818, places=9)
        self.assertAlmostEqual(b["cash"].iat[2], 1636.3636363636365, places=8)
        self.assertEqual(b["position"].iat[2], 0.0)
        # equity at L was exactly 10% of the notional
        self.assertAlmostEqual(10_000.0 - 100.0 * (L - 100.0), 0.1 * 100.0 * L, places=8)
        self.assertEqual(list(r.trades["reason"]), ["liquidation"])
        self.assertAlmostEqual(r.trades["pnl"].iat[0], pnl - fee, places=8)
        self.assertEqual(r.margin["liquidations"], 1)

    def test_the_same_short_gapping_through(self):
        """Opens at 200: filled at the open, P&L -10,000, fee 200: cash -200 owed, or 0 with 200 forgiven."""
        rows = [bar(100, sig=-1), bar(100), bar(200, 210, 195, 205), bar(205)]
        _, _, owe = hand(rows, margin=M())
        self.assertEqual(owe.bars["exit_price"].iat[2], 200.0)
        self.assertEqual(owe.bars["cash"].iat[2], -200.0)
        self.assertEqual(owe.bars["forgiven"].iat[2], 0.0)
        _, _, forgive = hand(rows, margin=M(deficit="forgive"))
        self.assertEqual(forgive.bars["cash"].iat[2], 0.0)
        self.assertEqual(forgive.bars["forgiven"].iat[2], 200.0)
        self.assertEqual(forgive.margin["forgiven"], 200.0)
        self.assertEqual(forgive.trades["pnl"].iat[0], -10_000.0)  # the forgiven 200 is back in the trade

    def test_a_long_on_a_tick_grid(self):
        """L rounded up to the grid (a long is liquidated a tick early): a low exactly at the rounded level
        liquidates, a tick above it doesn't."""
        # long 100 at 100 on $10,000 at initial 1, maintenance 0.5: L = (10,000 - 10,000)... use 50 units:
        # L = (50*100 - 10,000) <= 0: no level; use 200 units at initial 0.5: L = (20,000 - 10,000) / (200*0.5) = 100
        # with maintenance 0.3: L = 10,000 / 140 = 71.428571... -> 71.43 on a cent grid (up)
        base = [bar(100, sig=1), bar(100)]
        _, _, r = hand(base + [bar(80, 80, 71.43, 75), bar(75)], size=units(200), margin=M(0.5, 0.3), tick=0.01)
        self.assertAlmostEqual(r.bars["liq_price"].iat[1], 71.43, places=9)
        self.assertEqual(r.bars["exit_reason"].iat[2], LIQ)
        self.assertAlmostEqual(r.bars["exit_price"].iat[2], 71.43, places=9)
        _, _, r = hand(base + [bar(80, 80, 71.44, 75), bar(75)], size=units(200), margin=M(0.5, 0.3), tick=0.01)
        self.assertEqual(r.bars["exit_reason"].iat[2], 0.0)
        self.assertEqual(r.bars["position"].iat[2], 200.0)

    def test_a_liquidation_on_the_fill_bar(self):
        """An entry at the open and its liquidation in the same bar: one round trip, the entry listed first."""
        _, _, r = hand([bar(100, sig=-1), bar(100, 200, 99, 150), bar(150)], margin=M())
        b = r.bars
        self.assertEqual(b["entry_price"].iat[1], 100.0)
        self.assertEqual(b["exit_reason"].iat[1], LIQ)
        self.assertEqual(b["position"].iat[1], 0.0)
        self.assertEqual(len(r.trades), 1)
        self.assertEqual((r.trades["entry_bar"].iat[0], r.trades["exit_bar"].iat[0]), (1, 1))
        self.assertEqual([f["kind"] for f in orders.fills(r.bars.iloc[1].to_dict())], ["entry", "liquidation"])

    def test_a_limit_filled_inside_the_bar_starts_its_path_at_the_fill(self):
        """9,000 units, initial 1.1%, maintenance 1%, slippage 0.5, a buy limit at 99.5; the bar opens at 99.8 and
        trades to 99.4. The entry fills at 100.0 with L = (9,000 * 100 - 10,000) / (9,000 * 0.99) = 99.888...;
        at the fill the price (99.5) is already past L, so the position is liquidated there: 99.5 - 0.5 = 99.0,
        cash 1,000. (Read from the open, 99.8 - 0.5 = 99.3 and cash 3,700: a fill before the position existed.)"""
        kw = dict(size=units(9000), margin=M(0.011, 0.01, 0.0), costs=Costs(slippage=0.5))
        _, _, r = hand([bar(100, sig=1, lim_=99.5), bar(99.8, 99.8, 99.4, 99.6), bar(99.6)], **kw)
        b = r.bars
        self.assertEqual((b["entry_price"].iat[1], b["exit_reason"].iat[1]), (100.0, LIQ))
        self.assertEqual(b["exit_price"].iat[1], 99.0)
        self.assertEqual(b["cash"].iat[1], 1_000.0)
        # a limit filled above its level: the path from the fill reaches L at the low, and fills at L
        _, _, r = hand([bar(100, sig=1, lim_=99.95), bar(99.98, 99.98, 99.4, 99.6), bar(99.6)],
                       size=units(9000), margin=M(0.011, 0.01, 0.0))
        L = (9000.0 * 99.95 - 10_000.0) / (9000.0 * (1.0 - 0.01))
        self.assertEqual((r.bars["exit_reason"].iat[1], r.bars["exit_price"].iat[1]), (LIQ, L))
        # the short mirror: a sell limit at 100.5 fills at 100.0; L = 100.11 is behind the fill: liquidated at
        # 100.5 + 0.5 = 101.0
        _, _, r = hand([bar(100, sig=-1, lim_=100.5), bar(100.2, 100.6, 100.2, 100.4), bar(100.4)], **kw)
        self.assertEqual((r.bars["exit_reason"].iat[1], r.bars["exit_price"].iat[1]), (LIQ, 101.0))
        self.assertEqual(r.bars["cash"].iat[1], 1_000.0)
        # with design 0021's impact (k = 0.001, the bar's volume 72,000): the entry and the forced liquidation
        # both move by impact on the bar's running total; the liquidation still starts at the limit's price
        cap = Capacity(max_participation=1.0, impact=0.001)
        _, _, r = hand([bar(100, sig=1, lim_=99.5, volume=1e9), bar(99.8, 99.8, 99.4, 99.6, volume=72_000.0),
                        bar(99.6)], capacity=cap, **kw)
        b = r.bars
        self.assertEqual(b["entry_price"].iat[1], 99.5 + (0.5 + 99.5 * (0.001 * math.sqrt(9000.0 / 72_000.0))))
        self.assertEqual(b["exit_reason"].iat[1], LIQ)
        self.assertEqual(b["exit_price"].iat[1], 99.5 - (0.5 + 99.5 * (0.001 * math.sqrt(18_000.0 / 72_000.0))))

    def test_forgive_after_the_bars_funding(self):
        """A short of 100 at 100, maintenance 10%, fee 9%: liquidated at 181.82 with 181.82 left; the bar's
        funding of -5 per unit costs the short 500 (it held the position after the open): -318.18, floored at 0
        with deficit="forgive" and counted."""
        _, _, r = hand([bar(100, sig=-1), bar(100), bar(150, 190, 150, 170, fund_=-5.0), bar(170)],
                       margin=M(fee=9.0, deficit="forgive"), bar="1D")
        b = r.bars
        L = (10_000.0 + 100.0 * 100.0) / (100.0 * (1.0 + 0.1))
        left = 10_000.0 - 100.0 * (L - 100.0) - 0.09 * (100.0 * L)
        self.assertAlmostEqual(left, 181.8181818181818, places=8)
        self.assertEqual(b["exit_reason"].iat[2], LIQ)
        self.assertEqual(b["cash"].iat[2], 0.0)
        self.assertAlmostEqual(b["forgiven"].iat[2], 500.0 - left, places=8)
        self.assertAlmostEqual(b["forgiven"].iat[2], 318.1818181818182, places=8)
        self.assertAlmostEqual(r.trades["pnl"].iat[0], -10_000.0, places=8)  # the trade lost the sleeve, no more

    def test_a_resting_short_limit_is_cancelled_when_unborrowable(self):
        """A sell limit placed while borrowable, then a close with a NaN borrow rate: cancelled there (counted),
        so a later bar that reaches it fills nothing."""
        rows = [bar(100, sig=-1, lim_=105.0, brw_=5.0), bar(100, 101, 99, 100, brw_=math.nan),
                bar(104, 110, 103, 106), bar(106)]
        _, _, r = hand(rows, borrow_pct=5.0)
        b = r.bars
        self.assertEqual(list(b["borrow_refused"]), [0.0, 1.0, 0.0, 0.0])
        self.assertTrue(b["entry_price"].isna().all())
        self.assertEqual(b["position"].iat[3], 0.0)
        # borrowable throughout: the same limit fills at 105
        rows[1]["brw_"] = 5.0
        _, _, r = hand(rows, borrow_pct=5.0)
        self.assertEqual(r.bars["entry_price"].iat[2], 105.0)

    def test_a_fully_funded_long_on_a_grid_has_no_level(self):
        """`Margin(initial=1)` and an entry cut to the largest size: `u * avg - cash` is exactly 0, but rounding can
        leave it a few ulps above, which a tick grid would turn into a whole tick (0.25: a long liquidated if the
        price ever touched it). Seeds of LUC-106's review, on a quarter grid, against the reference."""
        for seed in (1035, 1086, 1092, 1110, 1149, 1158, 1170):
            sp = dict(draw(seed), tick=0.25, capacity=None)
            s = build(sp)
            df = single_data(sp)
            res = quiet(s.backtest, df, engine="python")
            with self.subTest(seed=seed):
                self.assertEqual(reference_failures(sp, s, df, res), [])
                if seed == 1110:
                    self.assertEqual((res.bars["position"].iat[4], res.bars["avg_price"].iat[4]),
                                     (res.bars["position"].iat[4], 102.75))
                    self.assertGreater(res.bars["position"].iat[4], 0.0)
                    self.assertTrue(np.isnan(res.bars["liq_price"].iat[4]))

    def test_a_reversal_then_a_liquidation(self):
        """A reversing broker without market-on-close has two exit slots once margin is on: the reversal at
        the open (slot 1, reverse) and the new short's liquidation intrabar (slot 2)."""
        s, _, r = hand([bar(100, sig=1), bar(100, sig=-1), bar(100, 200, 99, 150), bar(150)], margin=M(),
                       policy="reverse")
        self.assertEqual(s._broker_outputs, 18 + 5)
        b = r.bars
        self.assertEqual((b["exit_reason"].iat[2], b["exit2_reason"].iat[2]), (REVERSE, LIQ))
        self.assertEqual(b["position"].iat[2], 0.0)
        self.assertEqual(list(r.trades["reason"]), ["reverse", "liquidation"])
        # without margin the same reversing broker has 15 outputs (design 0016)
        s2, _, _ = hand([bar(100, sig=1), bar(100)], policy="reverse")
        self.assertEqual(s2._broker_outputs, 15)

    def test_a_stop_and_the_level_on_the_same_side(self):
        """A stop nearer the open fills as `stop`; a stop beyond L never fills; a stop exactly at L, `stop`."""
        L = (10_000.0 + 100.0 * 100.0) / (100.0 * (1.0 + 0.1))
        rows = [bar(100, sig=-1), bar(100), bar(150, 190, 150, 170), bar(170)]
        for level, want, px in ((160.0, STOP, 160.0), (185.0, LIQ, L), (L, STOP, L)):
            _, _, r = hand(rows, margin=M(), stop=level)
            with self.subTest(stop=level):
                self.assertEqual(r.bars["exit_reason"].iat[2], want)
                self.assertEqual(r.bars["exit_price"].iat[2], px)

    def test_initial_margin_cuts(self):
        """percent_of_equity(100) at initial 1 with 0.1% commission: cut to E / (px * 1.001), not counted;
        initial 0.5 with a request of 3x: cut to E / (px * 0.501), counted; a fixed $10,000 into a sleeve
        with $1,800 at initial 1/3: $5,400 of notional less the commission term."""
        c = Costs(commission_pct=0.1)
        _, _, r = hand([bar(100, sig=1), bar(100)], size=percent_of_equity(100), margin=M(1.0, 0.1), costs=c)
        self.assertEqual(r.bars["entry_qty"].iat[1], 10_000.0 / (100.0 * (1.0 + 0.001)))
        self.assertEqual(r.bars["margin_capped"].iat[1], 0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error", WeirWarning)
            hand([bar(100, sig=1), bar(100)], size=percent_of_equity(100), margin=M(1.0, 0.1), costs=c)
        _, _, r = hand([bar(100, sig=1), bar(100)], size=percent_of_equity(300), margin=M(0.5, 0.1), costs=c)
        self.assertEqual(r.bars["entry_qty"].iat[1], 10_000.0 / (100.0 * (0.5 + 0.001)))
        self.assertEqual(r.bars["margin_capped"].iat[1], 1.0)
        self.assertEqual(r.margin["capped"], 1)
        with self.assertWarnsRegex(WeirWarning, "W0914.*1 entry"):
            s, df, _ = hand([bar(100, sig=1), bar(100)], size=percent_of_equity(300), margin=M(0.5, 0.1), costs=c)
            s.backtest(df, engine="python")
        _, _, r = hand([bar(100, sig=1), bar(100)], size=notional(10_000), capital=1_800.0, margin=M(1 / 3, 0.1),
                       costs=c)
        q = r.bars["entry_qty"].iat[1]
        self.assertEqual(q, 1_800.0 / (100.0 * (1 / 3 + 0.001)))
        self.assertAlmostEqual(q * 100.0 * (1 / 3) + 0.001 * q * 100.0, 1_800.0, places=9)
        self.assertLess(q * 100.0, 5_400.0)
        # an entry on an equity at or below 0 places nothing, counted
        _, _, r = hand([bar(100, sig=-1), bar(100), bar(250, 260, 240, 250), bar(250, sig=1), bar(250)],
                       margin=M(0.5, 0.1))
        self.assertLess(r.bars["cash"].iat[3], 0.0)
        self.assertTrue(np.isnan(r.bars["entry_price"].iat[4]))
        self.assertEqual(r.bars["margin_capped"].iat[4], 1.0)

    def test_an_entry_at_a_price_at_or_below_zero_places_nothing(self):
        """No initial margin is defined at a price at or below 0, or where the notional underflows to 0: the entry
        places nothing and is counted (W0914), on both engines (LUC-110's review: Python divided by 0, Rust traded).
        An open of 0; a short whose open equals its slippage; a limit at 0 on a bar whose low is 0; an open of 0 on
        a tick grid; a negative price with a per-unit commission that zeroes the divisor, and one without; a
        subnormal price."""
        cases = [
            ("open of 0", [bar(100, sig=1), bar(0.0, 1.0, 0.0, 0.5)], {}),
            ("short at its slippage", [bar(100, sig=-1), bar(0.5, 1.0, 0.5, 0.75)], {"costs": Costs(slippage=0.5)}),
            ("limit at 0", [bar(100, sig=1, lim_=0.0), bar(1.0, 1.0, 0.0, 0.5)], {}),
            ("open of 0 on a grid", [bar(100, sig=1), bar(0.0, 1.0, 0.0, 0.5)], {"tick": 0.25}),
            ("negative, zero divisor", [bar(100, sig=1), bar(-1.0, -1.0, -1.0, -1.0)],
             {"costs": Costs(commission_per_unit=0.5)}),
            ("negative long", [bar(100, sig=1), bar(-1.0, -1.0, -1.0, -1.0)], {}),
            ("subnormal", [bar(100, sig=1), bar(5e-324, 5e-324, 5e-324, 5e-324)], {}),
        ]
        for what, rows, kw in cases:
            with self.subTest(case=what):
                _, _, r = hand(rows, margin=M(0.5, 0.1), **kw)
                b = r.bars
                self.assertTrue(np.isnan(b["entry_price"].iat[1]))
                self.assertEqual(b["position"].iat[1], 0.0)
                self.assertEqual(b["margin_capped"].iat[1], 1.0)
                self.assertEqual(r.margin["capped"], 1)
                self.assertEqual(b["cash"].iat[1], 10_000.0)

    def test_a_subnormal_position_has_no_level(self):
        """A long of 5e-324 units at maintenance 0.5: the level's divisor ``w * (1 - m)`` rounds to 0, so there
        is no level (Python divided by 0 there; LUC-110's review), on both engines."""
        _, _, r = hand([bar(100, sig=1), bar(100, 110, 90, 100), bar(100)], size=units(5e-324), margin=M(0.5, 0.5))
        b = r.bars
        self.assertEqual(b["position"].iat[1], 5e-324)
        self.assertTrue(b["liq_price"].iloc[1:].isna().all())
        self.assertNotIn("liquidation", list(r.trades["reason"]))

    def test_the_cut_after_a_reversals_close(self):
        """A reversal's entry is cut on the cash after its close leg (§3.3), not the equity before it."""
        rows = [bar(100, sig=1), bar(100), bar(120, sig=-1), bar(120), bar(120)]
        _, _, r = hand(rows, size=percent_of_equity(300), margin=M(0.5, 0.1), policy="reverse")
        cash_after_close = 10_000.0 / 100.0 / 0.5 * 0 + 10_000.0 + (10_000.0 / (100.0 * 0.5)) * 20.0
        self.assertEqual(r.bars["entry_qty"].iat[3], -cash_after_close / (120.0 * 0.5))

    def test_funding_from_events(self):
        """Long 2 units, three settlements in the bar of +0.0001, +0.0002, -0.00005 at marks 50,000, 49,000 and
        51,000: G = 5 + 9.8 - 2.55 = 12.25 per unit: the long pays 24.50, a short receives 24.50; without marks
        each mark is the close (50,000): G = 12.5, 25.00."""
        day = pd.Timestamp("2024-01-02")
        ev = pd.DataFrame({"known_at": [day + pd.Timedelta(h, "h") for h in (8, 16, 24)],
                           "rate": [0.0001, 0.0002, -0.00005], "mark": [50_000.0, 49_000.0, 51_000.0]})
        rows = [bar(50_000, sig=1), bar(50_000, c=50_000.0), bar(50_000)]
        frame = pd.DataFrame({"close": [50_000.0] * 3}, index=pd.date_range("2024-01-01", periods=3, freq="1D"))
        g = funding_per_bar(ev, frame, bar="1D")
        self.assertEqual(list(g), [0.0, 12.25, 0.0])
        g0 = funding_per_bar(ev.drop(columns="mark"), frame, bar="1D")
        self.assertEqual(list(g0), [0.0, 12.5, 0.0])
        for sig, want in ((1, 24.5), (-1, -24.5)):
            rs = [dict(r, fund_=v) for r, v in zip(rows, g)]
            rs[0]["sig"] = sig
            _, _, r = hand(rs, size=units(2), capital=1e6, bar="1D")
            self.assertAlmostEqual(r.bars["funding"].iat[1], want, places=12)
            self.assertAlmostEqual(r.bars["cash"].iat[1], 1e6 - want, places=9)

    def test_funding_boundaries(self):
        """A settlement exactly at the bar's end is charged on this bar's position, before the next open's
        fills; one 1 ms later on the next bar; one exactly at t on the bar before; a NaN rate is skipped."""
        idx = pd.date_range("2024-01-01", periods=4, freq="1D")
        frame = pd.DataFrame({"close": [100.0] * 4}, index=idx)
        end = idx[1] + pd.Timedelta("1D")
        ev = pd.DataFrame({"known_at": [end, end + pd.Timedelta(1, "ms"), idx[1], idx[1] + pd.Timedelta("6h")],
                           "rate": [0.01, 0.02, 0.04, math.nan], "mark": [100.0, 100.0, 100.0, 100.0]})
        g = funding_per_bar(ev, frame, bar="1D")
        self.assertEqual(list(g), [4.0, 1.0, 2.0, 0.0])
        # long 1 from bar 1; a reversal to short at bar 2's open: bar 1's settlement at its end is the long's
        rows = [bar(100, sig=1), bar(100, sig=-1), bar(100), bar(100)]
        rs = [dict(r, fund_=v) for r, v in zip(rows, g)]
        _, _, r = hand(rs, size=units(1), policy="reverse", bar="1D")
        self.assertEqual(list(np.diff(np.r_[0.0, r.bars["funding"].to_numpy()])), [0.0, 1.0, -2.0, 0.0])

    def test_who_pays_a_bars_funding(self):
        """The position after the open's fills pays: opened at the open, it pays; closed in the bar by a stop,
        a liquidation or a market-on-close, it pays too; closed at the open, it pays none."""
        f = 1.0
        cases = {
            "opened": ([bar(100, sig=1), bar(100, fund_=f), bar(100)], {}, 1, 1.0),
            "stop": ([bar(100, sig=1), bar(100), bar(100, 101, 90, 95, fund_=f), bar(95)],
                     {"stop": from_entry(-0.05)}, 2, 1.0),
            "liquidation": ([bar(100, sig=1), bar(100), bar(100, 101, 40, 45, fund_=f), bar(45)],
                            {"margin": M(0.5, 0.5), "capital": 60.0}, 2, 1.0),
            "close": ([bar(100, sig=1), bar(100, moc_=1.0), bar(100, fund_=f), bar(100)], {"moc": True}, 2, 1.0),
            "at the open": ([bar(100, sig=1), bar(100, ex=1.0), bar(100, fund_=f), bar(100)], {}, 2, 0.0),
        }
        for name, (rows, kw, j, want) in cases.items():
            _, _, r = hand(rows, size=units(1), bar="1D", **kw)
            with self.subTest(name):
                self.assertEqual(r.bars["funding"].iat[j] - (r.bars["funding"].iat[j - 1] if j else 0.0), want)
                if want and name != "opened":
                    pnl = r.trades["pnl"].iat[0]
                    gross = r.trades["exit_price"].iat[0] - 100.0
                    fee = 0.01 * r.trades["exit_price"].iat[0] if name == "liquidation" else 0.0
                    self.assertAlmostEqual(pnl, gross - fee - want, places=9)  # the funding is in the trade's P&L
        _, _, r = hand([bar(100, sig=1), bar(100, fund_=math.nan), bar(100)], size=units(1), bar="1D")
        self.assertEqual(r.bars["funding"].iat[1], 0.0)

    def test_borrow(self):
        """Short 100 at 50, 10% a year, one day: 0.1 * (1 / 365.25) * 5,000 = 1.36893...; a NaN borrow rate
        refuses a short entry and leaves a long entry alone."""
        _, _, r = hand([bar(50, sig=-1), bar(50), bar(50), bar(50)], borrow_pct=10.0)
        day = r.bars["borrow"].iat[2] - r.bars["borrow"].iat[1]
        self.assertEqual(day, 0.1 * 86_400_000_000.0 / (365.25 * 86_400_000_000.0) * 5_000.0)
        self.assertAlmostEqual(day, 1.3689253935660506, places=12)
        # the fill bar accrues too: the short is held at its close, for the time since the previous close
        self.assertEqual(r.bars["borrow"].iat[1], day)
        self.assertEqual(r.bars["borrow"].iat[0], 0.0)
        _, _, r = hand([bar(50, sig=-1, brw_=math.nan), bar(50), bar(50)], borrow_pct=10.0)
        self.assertTrue(np.isnan(r.bars["entry_price"].iat[1]))
        self.assertEqual(r.bars["borrow_refused"].iat[0], 1.0)
        self.assertEqual(r.margin["refused"], 1)
        _, _, r = hand([bar(50, sig=1, brw_=math.nan), bar(50), bar(50)], borrow_pct=10.0)
        self.assertEqual(r.bars["entry_price"].iat[1], 50.0)
        # a short already open accrues at the constant where the series is NaN
        _, _, r = hand([bar(50, sig=-1, brw_=20.0), bar(50, brw_=math.nan), bar(50, brw_=math.nan), bar(50)],
                       borrow_pct=10.0)
        self.assertEqual(r.bars["borrow"].iat[2] - r.bars["borrow"].iat[1],
                         0.1 * 86_400_000_000.0 / (365.25 * 86_400_000_000.0) * 5_000.0)

    def test_carry(self):
        """cash_pct on a long's borrowed cash: max(0, notional - equity)."""
        _, _, r = hand([bar(100, sig=1), bar(100), bar(100), bar(100)], size=units(300), cash_pct=10.0)
        first = r.bars["carry"].iat[1]
        self.assertEqual(first, ((0.1 * 86_400_000_000.0) / (365.25 * 86_400_000_000.0)) * (30_000.0 - 10_000.0))
        # the next day's on the equity before that day's charge, which the first carry lowered
        second = r.bars["carry"].iat[2] - first
        self.assertAlmostEqual(second, 0.1 / 365.25 * (30_000.0 - (10_000.0 - first)), places=10)

    def test_impact_past_the_initial_margin(self):
        """initial 0.5, equity 10,000, no commission, 300 units asked at an open of 100: cut to 200 (W0914). With
        impact 2% the fill is at 102 (tolerated, not cut again); L = (200 * 102 - 10,000) / (200 * 0.9) = 57.78
        from the post-impact average, active on the fill bar: a low of 57.70 liquidates, 57.80 doesn't."""
        cap = Capacity(max_participation=1.0, impact=0.02)
        for low, liq in ((57.70, True), (57.80, False)):
            _, _, r = hand([bar(100, sig=1, volume=200.0), bar(100, 105, low, 90, volume=math.inf), bar(90)],
                           size=units(300), margin=M(0.5, 0.1), capacity=cap)
            b = r.bars
            with self.subTest(low=low):
                self.assertEqual(b["entry_req"].iat[1], 200.0)
                self.assertEqual(b["margin_capped"].iat[1], 1.0)
                self.assertEqual(b["entry_qty"].iat[1], 200.0)
                self.assertEqual(b["entry_price"].iat[1], 102.0)
                self.assertEqual(b["exit_reason"].iat[1], LIQ if liq else 0.0)
                if liq:
                    self.assertAlmostEqual(b["exit_price"].iat[1], (200 * 102 - 10_000) / (200 * 0.9), places=10)

    def test_out_of_range_series_values_fall_back_to_the_constants(self):
        """A maintenance series value above `initial`, one of 1.5, and an initial of -0.5 are out of range: the
        bar uses the constants (here 0.5 and 0.1, so the level is the constants' level) and is counted (W0916),
        not as a tick overflow."""
        rows = [bar(100, sig=-1), bar(100, mm_=0.7), bar(100, mm_=1.5), bar(100, im_=-0.5), bar(100, mm_=0.2),
                bar(100)]
        s, df, r = hand(rows, margin=M(0.5, 0.1), tick=0.01)
        b = r.bars
        self.assertEqual(list(b["margin_clamped"]), [0.0, 1.0, 1.0, 1.0, 0.0, 0.0])
        self.assertEqual(r.margin["clamped"], 3)
        constants = b["liq_price"].iat[1]
        self.assertEqual((b["liq_price"].iat[2], b["liq_price"].iat[3]), (constants, constants))
        self.assertEqual(b["maintenance"].iat[2], 0.1 * 100.0 * 100.0)   # the constant 0.1, not a clamp to 0.5
        self.assertEqual(b["maintenance"].iat[4], 0.2 * 100.0 * 100.0)   # 0.2 is in range: the series applies
        with self.assertWarnsRegex(WeirWarning, "W0916.*3 bar"):
            s.backtest(df, engine="python")
        live = s.live(engine="python")
        for row in live_rows(s, df):
            live.update(**row)
        self.assertEqual((live.clamped, live.overflowed), (3, 0))
        # an initial series value below 1e-6 no longer means a million times leverage: the cut uses 0.5
        _, _, r = hand([bar(100, sig=1, im_=0.0), bar(100), bar(100)], size=units(1_000), margin=M(0.5, 0.1))
        self.assertEqual(r.bars["entry_qty"].iat[1], 10_000.0 / (100.0 * 0.5))
        self.assertEqual(r.bars["margin_clamped"].iat[0], 1.0)

    def test_explicit_short_constants_win_over_a_series(self):
        """A series applies to longs; to shorts only where no explicit short constant is given."""
        kw = dict(size=units(150))
        rows = [bar(100, sig=1, im_=0.4, mm_=0.3), bar(100, im_=0.4, mm_=0.3), bar(100)]
        # a long: the series' 0.4 cuts the entry (10,000 / (100 * 0.4) = 250 allowed: 150 fill) and its 0.3 is
        # the maintenance
        _, _, r = hand(rows, margin=M(0.5, 0.1, initial_short=0.9, maintenance_short=0.2), **kw)
        self.assertEqual(r.bars["maintenance"].iat[1], 0.3 * 150.0 * 100.0)
        # a short with explicit short constants: those win (0.9 cuts 150 to 10,000 / 90 = 111.1, maintenance 0.2)
        rows_s = [dict(r_, sig=-r_.get("sig", 0.0)) for r_ in rows]
        _, _, r = hand(rows_s, margin=M(0.5, 0.1, initial_short=0.9, maintenance_short=0.2), **kw)
        self.assertEqual(r.bars["entry_qty"].iat[1], -10_000.0 / (100.0 * 0.9))
        self.assertAlmostEqual(r.bars["maintenance"].iat[1], 0.2 * (10_000.0 / 90.0) * 100.0, places=9)
        # a short without them: the series applies (0.4 allows 250, so 150 fill; maintenance 0.3)
        _, _, r = hand(rows_s, margin=M(0.5, 0.1), **kw)
        self.assertEqual(r.bars["entry_qty"].iat[1], -150.0)
        self.assertEqual(r.bars["maintenance"].iat[1], 0.3 * 150.0 * 100.0)
        # one explicit short constant: it wins for its own rate, the series gives the other
        _, _, r = hand(rows_s, margin=M(0.5, 0.1, maintenance_short=0.25), **kw)
        self.assertEqual(r.bars["entry_qty"].iat[1], -150.0)
        self.assertEqual(r.bars["maintenance"].iat[1], 0.25 * 150.0 * 100.0)

    def test_a_liquidation_over_the_volume_cap(self):
        """With design 0021: a liquidation on a bar whose volume is a tenth of the position fills in full, with
        impact at a participation of 10, counted in over_cap."""
        cap = Capacity(max_participation=0.1, impact=0.01)
        _, _, r = hand([bar(100, sig=-1, volume=math.inf), bar(100, volume=math.inf),
                        bar(150, 190, 150, 170, volume=10.0), bar(170, volume=1e9)], margin=M(), capacity=cap)
        b = r.bars
        L = (10_000.0 + 100.0 * 100.0) / (100.0 * (1.0 + 0.1))
        self.assertEqual(b["exit_reason"].iat[2], LIQ)
        self.assertEqual(b["exit_qty"].iat[2], 100.0)
        self.assertAlmostEqual(b["exit_price"].iat[2], L + L * 0.01 * math.sqrt(10.0), places=9)
        self.assertEqual(b["position"].iat[2], 0.0)
        self.assertEqual(r.capacity["over_cap"], 1)

    def test_the_margin_cut_comes_before_the_volume_cap(self):
        """300 asked, margin allows 200, the volume cap 250: 200 fill (cap then cut would also give 200, so use
        a cap of 150: margin 200 -> cap 150; the other order (cap 150 then a cut at 150) differs in the
        impact: participation 150 / 1500 either way, but entry_req is the cut 200, not the 300 asked."""
        cap = Capacity(max_participation=0.1, impact=0.0)
        _, _, r = hand([bar(100, sig=1, volume=1_500.0), bar(100, volume=1e9), bar(100)], size=units(300),
                       margin=M(0.5, 0.1), capacity=cap)
        b = r.bars
        self.assertEqual((b["entry_req"].iat[1], b["entry_qty"].iat[1]), (200.0, 150.0))
        # percent_of_equity sized on cash: a cut on the price before impact; with impact on, the same quantity
        cap = Capacity(max_participation=1.0, impact=0.05)
        _, _, r = hand([bar(100, sig=1, volume=400.0), bar(100, volume=1e9), bar(100)], size=units(300),
                       margin=M(0.5, 0.1), capacity=cap)
        self.assertEqual(r.bars["entry_qty"].iat[1], 200.0)  # 10,000 / (100 * 0.5): before impact

    def test_constant_funding_on_a_grid(self):
        """15-minute bars and settlements every 8 h: every 32nd bar is charged; daily bars hold three."""
        rows = [bar(100, sig=1)] + [bar(100) for _ in range(99)]
        _, _, r = hand(rows, size=units(1), funding_pct=0.01, funding_every="8h", bar="15min", freq="15min")
        d = np.diff(np.r_[0.0, r.bars["funding"].to_numpy()])
        charged = np.flatnonzero(d != 0.0)
        self.assertEqual(list(charged), [31, 63, 95])  # bars ending at 08:00, 16:00, 24:00
        self.assertTrue(np.allclose(d[charged], 0.0001 * 100.0, rtol=1e-15, atol=0))
        _, _, r = hand([bar(100, sig=1), bar(100), bar(100)], size=units(1), funding_pct=0.01, funding_every="8h",
                       bar="1D")
        self.assertAlmostEqual(r.bars["funding"].iat[1], 3 * 0.0001 * 100.0, places=15)

    def test_a_bar_mismatch_warns(self):
        """Funding reads `bar=`: a mismatch with the data warns W0951; a strategy without funding doesn't."""
        s, df, _ = hand([bar(100, fund_=0.0), bar(100)], bar="1h")
        with self.assertWarnsRegex(WeirWarning, orders.BAR_SPACING_CODE):
            s.backtest(df, engine="python")
        s, df, _ = hand([bar(100), bar(100)], bar="1h", borrow_pct=5.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error", WeirWarning)
            s.backtest(df, engine="python")

    def test_live_steps(self):
        """Step.margin, an expected fill of kind liquidation, and live().capped."""
        s, df, r = hand([bar(100, sig=-1), bar(100), bar(150, 190, 150, 170), bar(170)], margin=M())
        live = s.live(engine="python")
        steps = [live.update(**row) for row in live_rows(s, df)]
        m1 = steps[1].margin
        self.assertEqual(m1["level"], (10_000.0 + 100.0 * 100.0) / (100.0 * (1.0 + 0.1)))
        self.assertEqual(m1["maintenance"], 1000.0)
        self.assertEqual(m1["ratio"], 10.0)
        self.assertEqual([f["kind"] for f in steps[2].expected_fills], ["liquidation"])
        self.assertEqual(live.liquidations, 1)


# --- the corpus checks ---------------------------------------------------------------------------
def corpus_counts():
    c = {"liquidations": 0, "on fill bars": 0, "after reversals": 0, "past bankruptcy": 0, "capped": 0,
         "clamped": 0, "refused": 0, "forgiven": 0, "funding bars": 0, "borrow bars": 0}
    for sp, s, df, res in single_corpus() + panel_corpus():
        b = res.bars
        liq1, liq2 = b["exit_reason"] == LIQ, b["exit2_reason"] == LIQ
        c["liquidations"] += int(liq1.sum() + liq2.sum())
        c["on fill bars"] += int(((liq1 | liq2) & b["entry_price"].notna()).sum())
        c["after reversals"] += int(liq2.sum())
        c["past bankruptcy"] += int(((liq1 | liq2) & ((b["cash"] < 0) | (b["forgiven"] > 0))).sum())
        c["capped"] += int((b["margin_capped"] != 0).sum())
        c["clamped"] += int((b["margin_clamped"] != 0).sum())
        c["refused"] += int((b["borrow_refused"] != 0).sum())
        c["forgiven"] += int((b["forgiven"] > 0).sum())
        c["funding bars"] += int((b["funding"].diff().fillna(0) != 0).sum())
        c["borrow bars"] += int((b["borrow"].diff().fillna(0) != 0).sum())
    return c


class Corpus(unittest.TestCase):
    def test_the_corpus_is_not_vacuous(self):
        c = corpus_counts()
        print(f"\nmargin corpus: {c}")
        self.assertGreaterEqual(c["liquidations"], 300)
        for k in ("on fill bars", "after reversals", "past bankruptcy", "forgiven"):
            self.assertGreaterEqual(c[k], 10, k)
        for k in ("capped", "clamped", "refused"):
            self.assertGreaterEqual(c[k], 30, k)
        self.assertGreaterEqual(c["funding bars"], 300)
        self.assertGreaterEqual(c["borrow bars"], 300)

    def test_the_reference(self):
        ties = bars = 0
        for sp, s, df, res in single_corpus() + panel_corpus():
            with self.subTest(seed=sp["seed"]):
                self.assertEqual(reference_failures(sp, s, df, res), [])
            ties += reference_failures.ties
            bars += len(df)
        print(f"\nreference: {bars} bars, {ties} ties floats can't resolve (each followed the broker's way)")
        self.assertLess(ties, 30)  # followed, not skipped: the bound only says they stay rare

    def test_invariants(self):
        for sp, s, df, res in single_corpus():
            with self.subTest(seed=sp["seed"]):
                self.assertEqual(invariant_failures(sp, s, res, df), [])
        for sp, s, df, res in panel_corpus():
            for name in res.instruments:
                with self.subTest(seed=sp["seed"], name=name):
                    one = df.iloc[res._rows[name]].droplevel(1)
                    self.assertEqual(invariant_failures(sp, s, res[name], one), [])

    def test_a_long_and_a_short_pay_opposite_funding(self):
        """Σ funding over a long and a short of the same notional on the same bars is zero."""
        for sp, _, df, _ in single_corpus()[:12]:
            # funding only, a fixed size and no costs, so the long's and the short's fills mirror each other
            sp = dict(sp, margin=None, im=False, mm=False, borrow_pct=None, brw=False, cash_pct=None, fund=True,
                      bar="1h", size=("units", 10.0), stop=None, rate=0.0, unit=0.0, order=0.0, slip=0.0, tick=None,
                      policy="reverse", use_exit=False, use_moc=False, limit=False, capacity=None, pv=1.0)
            d = single_data(sp)
            t = np.arange(len(d))
            d["sig"] = np.where(t % 17 == 0, np.where(t % 34, 1.0, -1.0), 0.0)
            long_ = quiet(build(sp).backtest, d, engine="python").bars["funding"].iat[-1]
            short = quiet(build(sp).backtest, d.assign(sig=-d["sig"]), engine="python").bars["funding"].iat[-1]
            with self.subTest(seed=sp["seed"]):
                self.assertNotEqual(long_, 0.0)
                self.assertEqual(long_ + short, 0.0)


class Guarantees(unittest.TestCase):
    def test_batch_equals_live(self):
        for sp, s, df, res in single_corpus()[:16]:
            _, _, live = quiet(live_bars, s, df)
            with self.subTest(seed=sp["seed"]):
                self.assertTrue(same(live, matrix(res)))

    def test_live_panels_and_the_log(self):
        cases = [(sp["seed"], s, df) for sp, s, df, _ in panel_corpus()[:8]]
        self.assertEqual(quiet(check_live, cases, "python"), [])

    def test_the_assembler_with_late_ticks(self):
        cases = [(sp["seed"], s, df) for sp, s, df, _ in panel_corpus()[:6]]
        self.assertEqual(quiet(check_assembler, cases, "python", **LATE), [])

    def test_the_row_schedule(self):
        for sp, s, df, res in panel_corpus()[:8]:
            with self.subTest(seed=sp["seed"]):
                # the hidden clock as a column of µs, which the helper lays out like any input
                timed = df.assign(_t=times_us(df.index.get_level_values(0)).astype(float))
                self.assertTrue(same(res.bars[list(s.output_names)].to_numpy().T, quiet(row_schedule, s, timed)))

    def test_snapshots_split_anywhere(self):
        """Split at random bars, at a bar right after a liquidation, and mid-trade with financing accrued."""
        rng = np.random.default_rng(3)
        n_after_liq = n_mid = 0
        for sp, s, df, res in single_corpus()[:20]:
            b = res.bars
            liq = np.flatnonzero(((b["exit_reason"] == LIQ) | (b["exit2_reason"] == LIQ)).to_numpy())
            held = np.flatnonzero((b["position"] != 0).to_numpy() & ((b["funding"] != 0) | (b["borrow"] != 0)
                                                                      | (b["carry"] != 0)).to_numpy())
            ks = {int(rng.integers(1, len(df)))}
            if len(liq) and liq[0] + 1 < len(df):
                ks.add(int(liq[0]) + 1)
                n_after_liq += 1
            if len(held) and held[0] + 1 < len(df):
                ks.add(int(held[len(held) // 2]) + 1)
                n_mid += 1
            for k in ks:
                live = s.live(engine="python")
                quiet(live.warmup, df.iloc[:k])
                again = load_state(s, live.state_bytes(), engine="python")
                rest = quiet(again.warmup, df.iloc[k:])
                with self.subTest(seed=sp["seed"], k=k):
                    self.assertTrue(same(matrix(rest), matrix(res)[k:]))
        self.assertGreater(n_after_liq, 5)
        self.assertGreater(n_mid, 5)

    def test_causality(self):
        rng = np.random.default_rng(4)
        for sp, s, df, res in single_corpus()[:24]:
            cut = int(rng.integers(0, len(df)))
            noisy = perturb(df, np.arange(len(df)) > cut, np.random.default_rng(sp["seed"]), sp["tick"])
            with self.subTest(seed=sp["seed"]):
                self.assertTrue(same(matrix(quiet(s.backtest, noisy, engine="python"))[: cut + 1],
                                     matrix(res)[: cut + 1]))

    def test_the_replay(self):
        checked = ticked = limits = 0
        for sp, s, df, res in single_corpus():
            if sp["capacity"] is not None:
                continue
            _, steps, _ = quiet(live_bars, s, df)
            with self.subTest(seed=sp["seed"]):
                self.assertEqual(replay_failures(sp, s, df, steps), [])
            checked, ticked, limits = checked + 1, ticked + bool(sp["tick"]), limits + sp["limit"]
        self.assertGreater(checked, 30)
        self.assertGreaterEqual(ticked, 5)
        self.assertGreaterEqual(limits, 5)

    def test_sleeves_alone(self):
        """A sleeve with no delisting equals its instrument run alone (each sleeve is its own account, D2)."""
        checked = 0
        for sp, s, df, res in panel_corpus()[:8]:
            flags = delist_flags(panel.grid(panel.from_long(df, {})))
            alone = build(dict(sp, sleeves=None, capital=s.sleeve))
            for name in res.instruments:
                rows = res._rows[name]
                if flags[rows].any():
                    continue
                with self.subTest(seed=sp["seed"], name=name):
                    other = quiet(alone.backtest, df.iloc[rows].droplevel(1), engine="python").bars
                    cols = list(engine_py.BROKER_OUTPUTS)
                    self.assertTrue(same(res[name].bars[cols].to_numpy(), other[cols].to_numpy()))
                checked += 1
        self.assertGreater(checked, 4)

    def test_sweeps(self):
        from weir import sweep
        sp, s, df, res = single_corpus()[0]
        self.assertEqual(sp, draw(0))  # what the module-level factory builds
        # process workers started by spawn (Windows' default) on every platform: the factory must pickle
        sw = quiet(sweep, sweep_make, df, grid={"capital": [10_000.0, 20_000.0]}, engine="python", workers=2,
                   start_method="spawn")
        with self.subTest("capital 10,000"):
            self.assertTrue(np.allclose(sw.curve(0).to_numpy(), res.equity.to_numpy(), equal_nan=True, rtol=0,
                                        atol=0))


def sweep_make(capital):
    """``test_sweeps``' factory: at module level, so process workers started by spawn can unpickle it."""
    return build(dict(draw(0), capital=capital))


class FundingPerBar(unittest.TestCase):
    """``funding_per_bar`` against a loop over the events in Fractions (§8.4)."""

    @staticmethod
    def oracle(ev, frame, bar_us, inst=None):
        t = times_us(frame.index)
        close = frame["close"].to_numpy()
        out = [[] for _ in t]
        k = times_us(ev["known_at"])
        order = sorted(range(len(ev)), key=lambda i: (k[i], i))
        for i in order:
            if inst is not None and ev["instrument"].iat[i] != inst:
                continue
            for j in range(len(t)):
                if t[j] + bar_us >= k[i] and (j == 0 or t[j - 1] + bar_us < k[i]):
                    if "mark" not in ev:  # no price to mark at on a NaN close: the next row with one
                        while j < len(t) and close[j] != close[j]:
                            j += 1
                        if j == len(t):
                            break
                    mark = ev["mark"].iat[i] if "mark" in ev else close[j]
                    x = ev["rate"].iat[i] * mark if "mark" in ev else ev["rate"].iat[i] * close[j]
                    if x == x:
                        out[j].append(Fraction(float(x)))
                    break
        return [float(sum(xs, Fraction(0))) if xs else 0.0 for xs in out]

    def test_random_tables(self):
        rng = np.random.default_rng(5)
        for case in range(60):
            T = int(rng.integers(5, 40))
            freq = ["1h", "1D", "15min"][case % 3]
            bar_us = orders._duration_us(freq, "bar")
            idx = pd.date_range("2024-01-01", periods=T, freq=freq)
            keep = rng.random(T) > 0.15
            keep[0] = True
            idx = idx[keep]
            frame = pd.DataFrame({"close": rng.integers(90, 110, len(idx)).astype(float)}, index=idx)
            frame.loc[rng.random(len(idx)) < 0.15, "close"] = np.nan  # bars without a price
            n = int(rng.integers(0, 60))
            span = (idx[-1] - idx[0]) + pd.Timedelta(freq) * 2
            known = idx[0] - pd.Timedelta(freq) + pd.to_timedelta(rng.integers(0, int(span / pd.Timedelta("1ms")), n),
                                                                     "ms")
            on_end = rng.random(n) < 0.2
            ends = idx[rng.integers(0, len(idx), n)] + pd.Timedelta(freq)
            known = np.where(on_end, ends, known)
            ev = pd.DataFrame({"known_at": pd.to_datetime(known), "rate": rng.integers(-50, 50, n) / 1e5})
            ev.loc[rng.random(n) < 0.1, "rate"] = np.nan
            if case % 2:
                ev["mark"] = rng.integers(90, 110, n).astype(float)
                ev.loc[rng.random(n) < 0.05, "mark"] = np.nan
            got = funding_per_bar(ev, frame, bar=freq)
            want = self.oracle(ev, frame, bar_us)
            with self.subTest(case=case):
                for a, b in zip(got, want):
                    self.assertLessEqual(abs(a - b), 1e-15 * max(1.0, abs(b)))

    def test_a_nan_close_carries_its_settlements(self):
        """Without marks, a settlement on a bar whose close is NaN is charged on the next bar with a close."""
        idx = pd.date_range("2024-01-01", periods=4, freq="1D")
        frame = pd.DataFrame({"close": [10.0, math.nan, math.nan, 20.0]}, index=idx)
        ev = pd.DataFrame({"known_at": [idx[1] + pd.Timedelta("1D")], "rate": [0.1]})
        self.assertEqual(list(funding_per_bar(ev, frame, bar="1D")), [0.0, 0.0, 0.0, 2.0])

    def test_neumaier_in_event_order(self):
        self.assertEqual(neumaier([1e16, 1.0, -1e16]), 1.0)
        self.assertTrue(math.isnan(neumaier([math.nan])))

    def test_a_panel(self):
        idx = pd.MultiIndex.from_product([pd.date_range("2024-01-01", periods=3, freq="1D"), ["A", "B"]])
        frame = pd.DataFrame({"close": [10.0, 20.0, 11.0, 21.0, 12.0, 22.0]}, index=idx)
        ev = pd.DataFrame({"known_at": [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-02"),
                                        pd.Timestamp("2024-01-03 12:00")],
                           "rate": [0.1, 0.2, 0.3], "instrument": ["A", "B", "A"]})
        got = funding_per_bar(ev, frame, bar="1D")
        self.assertEqual(list(got), [1.0, 4.0, 0.0, 0.0, 0.3 * 12.0, 0.0])


class Refusals(unittest.TestCase):
    def strat(self, **kw):
        return hand([bar(100), bar(100)], margin=M(), **kw)[0]

    def test_routing(self):
        """Phase 2 (LUC-110): margin and financing programs run on either engine (``auto`` picks Rust when it is
        built), and save and print as IR 16."""
        s = self.strat()
        auto = weir.compiler._engine("auto", s.ir)
        self.assertEqual(auto is not None, weir.engine() == "rust")
        self.assertTrue(s.saved_ir().startswith(f"weir-ir {weir.compiler.MARGIN_IR_VERSION}\n"))
        self.assertEqual(weir.compiler.MARGIN_IR_VERSION, 16)
        self.assertTrue(s.ir.to_text().startswith("weir-ir 16\n"))
        f = hand([bar(100), bar(100)], borrow_pct=3.0)[0]
        self.assertTrue(f.ir.margin)
        self.assertTrue(f.saved_ir().startswith("weir-ir 16\n"))
        f.save(os.devnull)
        # a program with neither keeps its version
        self.assertFalse(hand([bar(100), bar(100)])[0].ir.margin)
        self.assertTrue(hand([bar(100), bar(100)])[0].saved_ir().startswith("weir-ir 7\n"))

    def test_capacity_and_margin_together(self):
        """Capacity with margin saves as IR 16 (cumulative: the flag word holds both bits) and runs on either
        engine."""
        s, df, _ = hand([bar(100, sig=1, volume=1e6), bar(100, volume=1e6), bar(100, volume=1e6)], margin=M(),
                        capacity=Capacity(0.5, impact=0.01))
        self.assertTrue(s.ir.margin and s.ir.capacity)
        text = s.saved_ir()
        self.assertTrue(text.startswith("weir-ir 16\n"))
        line = next(ln for ln in text.splitlines() if ln.startswith("broker "))
        tok = line.split()
        first = 3 + int(tok[1])
        self.assertEqual(tok[first + 17], "5")  # the flag word: capacity (1) and margin (4)
        self.assertEqual(quiet(s.backtest, df, engine="python").bars["entry_qty"].iat[1], 100.0)

    def test_bad_settings(self):
        for kw in (dict(initial=0.0, maintenance=0.0), dict(initial=0.5, maintenance=0.6),
                   dict(initial=2.0, maintenance=1.0), dict(initial=0.5, maintenance=0.1, deficit="x"),
                   dict(initial=0.5, maintenance=0.1, liquidation_fee_pct=-1.0),
                   dict(initial=0.5, maintenance=0.1, initial_short=0.1, maintenance_short=0.2)):
            kw.setdefault("liquidation_fee_pct", 1.0)
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                Margin(**kw).params()
        with self.assertRaisesRegex(ValueError, "bar="):
            hand([bar(100)], funding_pct=0.01, funding_every="8h")
        with self.assertRaisesRegex(ValueError, "go together"):
            hand([bar(100)], funding_pct=0.01, bar="1D")

    def test_durations_below_2_53_microseconds(self):
        """A saved program must load: a bar or funding interval at 2^53 µs or more (``"105000D"``) is refused
        with W0405 when the strategy is made, not by the engine that runs the saved file (LUC-110's review)."""
        for kw in (dict(bar="105000D"), dict(funding_every=f"{2 ** 53}us", bar="1D"), dict(funding_every="105000D", bar="1D")):
            with self.subTest(kw=kw), self.assertRaises(WeirError) as e:
                hand([bar(100)], funding_pct=0.01, **{"funding_every": "8h", **kw})
            self.assertIn("W0405", str(e.exception))
            self.assertIn("2^53", str(e.exception))
        s, df, _ = hand([bar(100), bar(100)], funding_pct=0.01, funding_every=f"{2 ** 53 - 1}us",
                        bar=f"{2 ** 53 - 1}us")
        self.assertTrue(s.saved_ir().startswith("weir-ir 16\n"))
        quiet(s.backtest, df, engine="auto")

    def test_fields_need_their_settings(self):
        def rules(open: Price, high: Price, low: Price, close: Price, x: Ratio, f: Price) -> Orders:
            return Orders(entry=x, **field)
        for field, msg in (({"initial_margin": 0.5}, "need `margin=`"), ({"borrow": 5.0}, "borrow_pct"),
                           ({"funding": 1.0}, "bar=")):
            with self.subTest(field=field), self.assertRaisesRegex(WeirError, msg):
                Strategy(rules, "f").ir

    def test_bar_alone_does_nothing(self):
        """`bar=` without funding charges nothing: no financing block, no hidden clock, saveable."""
        def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0)
        plain, with_bar = Strategy(rules, "p"), Strategy(rules, "p", bar="1D")
        self.assertFalse(with_bar.ir.margin)
        self.assertEqual(with_bar.inputs, plain.inputs)
        self.assertEqual(with_bar.ir.to_text(), plain.ir.to_text())

        def funded(open: Price, high: Price, low: Price, close: Price, f: Price) -> Orders:
            return Orders(entry=1.0, funding=f)
        self.assertTrue(Strategy(funded, "f", bar="1D").ir.margin)

    def test_an_input_named_t(self):
        """A strategy whose own input is called `t` (not a Time) keeps it: `t=` in `update` is that input."""
        def rules(open: Price, high: Price, low: Price, close: Price, t: Ratio) -> Orders:
            return Orders(entry=where(t > 0.0, 1.0, 0.0))
        s = Strategy(rules, "t", borrow_pct=3.0)
        self.assertIn(("_t", weir.Time), s.inputs)
        live = s.live(engine="python")
        step = live.update(open=100.0, high=100.0, low=100.0, close=100.0, t=1.0,
                           _t=pd.Timestamp("2024-01-01"))
        self.assertEqual(step.values["next_entry"], 1.0)

    def test_the_missing_clock_names_what_the_user_wrote(self):
        s, df, _ = hand([bar(100), bar(100)], borrow_pct=3.0)
        with self.assertRaises(KeyError) as e:
            s.backtest(df.reset_index(drop=True), engine="python")
        self.assertIn("borrow_pct=", str(e.exception))
        self.assertNotIn("`_t`", str(e.exception))

    def test_the_hidden_clock(self):
        """Financing reads the frame's DatetimeIndex (a hidden `_t`), or the strategy's own Time input."""
        s = hand([bar(100)], borrow_pct=3.0)[0]
        self.assertIn(("_t", weir.Time), s.inputs)
        from weir import Time

        def rules(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0)
        own = Strategy(rules, "own", borrow_pct=3.0)
        self.assertNotIn("_t", [n for n, _ in own.inputs])


class Compatibility(unittest.TestCase):
    def test_programs_without_margin_are_unchanged(self):
        """The fixture's programs without margin keep every digest; phase 1's margin strategies (``phase1``, added
        by LUC-110 on main before its change) now have IR 16 texts, and keep phase 1's fingerprint, outputs,
        trades and snapshot on both engines."""
        import margin_compat
        with open(os.path.join(HERE, "fixtures", "margin_compat.json")) as f:
            fixture = json.load(f)
        now = margin_compat.digests()
        # every case the fixture recorded still exists (design 0021's compatibility cases, which this one
        # includes, gained more since: they are checked by its own fixture)
        self.assertEqual(sorted(set(fixture) - set(now)), [])
        engines = ["python", "rust"] if weir.engine() == "rust" else ["python"]
        phase1 = 0
        for name, d in fixture.items():
            if d.get("phase1"):
                phase1 += 1
                self.assertIsNone(d["text"])
                self.assertTrue(now[name]["text"] and now[name]["saved"], name)
                for key in ("fingerprint", *(f"{what}_{e}" for what in ("bars", "trades", "snapshot") for e in engines)):
                    want = d.get(key.replace("_rust", "_python"))
                    if want is not None:
                        with self.subTest(case=name, key=key):
                            self.assertEqual(now[name].get(key), want, f"{name}: `{key}` differs from phase 1's")
                continue
            for key, value in d.items():
                if key.endswith("_rust") and weir.engine() != "rust":
                    continue
                if value is None:
                    # recorded when the program had no IR text (a capacity strategy before design 0021's phase 2,
                    # #138): its saved text and to_text() are new, and its outputs, fingerprint, trades and
                    # snapshots are still checked
                    continue
                with self.subTest(case=name, key=key):
                    self.assertEqual(now[name].get(key), value)
        self.assertGreaterEqual(phase1, 18)

    def test_bars_have_one_schema(self):
        plain = hand([bar(100), bar(100)])[0]
        self.assertEqual(plain.bar_columns[:len(engine_py.BROKER_OUTPUTS)], list(engine_py.BROKER_OUTPUTS))
        _, _, r = hand([bar(100), bar(100)])
        self.assertTrue(np.isnan(r.bars["liq_price"]).all())
        self.assertTrue((r.bars[["funding", "borrow", "carry", "margin_capped", "forgiven"]] == 0).all().all())
        self.assertIsNone(r.margin)


# --- planted bugs (§8.5), each caught, then reverted -------------------------------------------
def all_failures(n_single=12, n_panel=3) -> dict:
    out = {"reference": [], "invariants": [], "hand": [], "funding_per_bar": [], "replay": [], "compat": []}
    for seed in range(n_single):
        sp = draw(seed)
        s = build(sp)
        df = single_data(sp)
        try:
            res = quiet(s.backtest, df, engine="python")
            out["reference"] += reference_failures(sp, s, df, res)[:1]
            out["invariants"] += invariant_failures(sp, s, res, df)[:1]
            if sp["capacity"] is None:  # the matcher doesn't model 0021's impact
                _, steps, _ = quiet(live_bars, s, df)
                out["replay"] += replay_failures(sp, s, df, steps)[:1]
        except Exception as e:  # a broken broker can break the readers: a catch too
            out["reference"].append(f"{type(e).__name__}: {e}")
    for seed in range(100, 100 + n_panel):
        sp0 = draw(seed)
        df = panel_data(sp0)
        sp = draw(seed, sleeves=df.index.get_level_values(1).nunique(), capital=10_000.0 * 6)
        try:
            res = quiet(build(sp).backtest, df, engine="python")
            out["reference"] += reference_failures(sp, build(sp), df, res)[:1]
        except Exception as e:
            out["reference"].append(f"{type(e).__name__}: {e}")
    for cls, key in ((Hand, "hand"), (FundingPerBar, "funding_per_bar")):
        case = cls()
        case.failureException = AssertionError
        for name in [n for n in dir(cls) if n.startswith("test_")]:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    getattr(case, name)()
            except Exception as e:
                out[key].append(f"{name}: {str(e)[:160]}")
    return {k: v for k, v in out.items() if v}


B = engine_py.Broker
_orig = {n: getattr(B, n) for n in ("_liq_level", "_with_level", "_financing", "_margin_cut", "_close", "step",
                                     "_rates", "_settlements", "_liquidate")}


class PlantedBugs(unittest.TestCase):
    def test_the_checks_pass_without_a_bug(self):
        self.assertEqual(all_failures(), {})

    def caught(self, patch, by):
        with patch:
            found = all_failures()
        self.assertTrue(found, "the bug went unnoticed")
        self.assertTrue(set(by) & set(found), f"caught only by {sorted(found)}")
        return found

    def test_the_liquidation_checked_on_the_close(self):
        """Breaches looked for at the close (liquidated at the next open) instead of on the bar's extreme."""
        def with_level(self, side, stop):
            return stop, False

        def step(self, args):
            out = _orig["step"](self, args)
            if self.margin and self.qty != 0.0 and not math.isnan(args[3]):
                m = self.m_l if self.qty > 0 else self.m_s
                eq = self.cash + self._money_move(self.qty, args[3])
                if eq <= m * abs(self.qty) * self._price(args[3]) * self.pv:
                    self.pend_exit = True
            return out
        with mock.patch.object(B, "_with_level", with_level):
            self.caught(mock.patch.object(B, "step", step), {"hand", "reference"})

    def test_the_level_with_the_maintenance_on_the_entry_price(self):
        """L from the requirement m * |q| * avg (the entry price) instead of m * |q| * p: equity(p) = cash +
        q * (p - avg) = m * |q| * avg gives p = (q * avg - cash + m * |q| * avg) / q."""
        def liq_level(self, m_l, m_s):
            if self.qty == 0.0 or not self.margin:
                return _orig["_liq_level"](self, m_l, m_s)
            avg = self._price(self.avg)
            m = m_l if self.qty > 0 else m_s
            level = (self.qty * avg - self.cash + m * abs(self.qty) * avg) / self.qty
            return level if level > 0 else math.nan
        self.caught(mock.patch.object(B, "_liq_level", liq_level), {"hand", "reference"})

    def test_the_level_rounded_with_the_trader(self):
        """A long's level rounded down and a short's up: liquidated a tick late."""
        def liq_level(self, m_l, m_s):
            n = _orig["_liq_level"](self, m_l, m_s)
            if not self.tick or self.qty == 0.0 or n != n:
                return n
            return n - 1 if self.qty > 0 else n + 1
        self.caught(mock.patch.object(B, "_liq_level", liq_level), {"hand"})

    def test_the_level_inactive_on_the_fill_bar(self):
        def liquidate(self, px, out, W):
            if not math.isnan(out[4]):  # an entry filled on this bar
                return
            _orig["_liquidate"](self, px, out, W)
        self.caught(mock.patch.object(B, "_liquidate", liquidate), {"hand", "reference"})

    def test_the_funding_sign_flipped(self):
        def financing(self, t, u_open, c, b, f, out):
            return _orig["_financing"](self, t, -u_open, c, b, f, out)
        self.caught(mock.patch.object(B, "_financing", financing), {"hand", "reference"})

    def test_funding_on_the_position_at_the_close(self):
        """A market-on-close (or any exit inside the bar) escapes the bar's funding."""
        def financing(self, t, u_open, c, b, f, out):
            return _orig["_financing"](self, t, self.qty, c, b, f, out)
        self.caught(mock.patch.object(B, "_financing", financing), {"hand", "reference"})

    def test_a_settlement_on_the_bars_end_charged_after_the_next_open(self):
        """Funding charged at the next bar on its position after the open: the settlement on the end of bar t
        given to bar t + 1 (on the helper's side: `>` instead of `>=`)."""
        orig = np.searchsorted

        def searchsorted(a, v, side="left", sorter=None):
            return orig(a, v, side="right", sorter=sorter)
        self.caught(mock.patch("weir.margin.np.searchsorted", searchsorted), {"hand", "funding_per_bar"})

    def test_the_close_as_the_mark_when_events_carry_one(self):
        import weir.margin as wm
        orig = wm._one

        def one(t_us, close, known, products, has_mark, bar_us):
            return orig(t_us, np.full(len(t_us), 50_000.0), known, products, False, bar_us) if has_mark else orig(
                t_us, close, known, products, has_mark, bar_us)
        self.caught(mock.patch.object(wm, "_one", one), {"hand", "funding_per_bar"})

    def test_a_nan_product_propagated(self):
        import weir.margin as wm

        def neum(values):
            values = list(values)
            return math.nan if any(x != x for x in values) else neumaier(values)
        self.caught(mock.patch.object(wm, "neumaier", neum), {"hand", "funding_per_bar"})

    def test_event_times_rounded_before_the_visibility_test(self):
        import weir.margin as wm
        orig = wm._us

        def us(values):
            x = orig(values)
            return (x // 1_000_000) * 1_000_000 if len(x) and np.any(x % 1_000_000) else x
        self.caught(mock.patch.object(wm, "_us", us), {"funding_per_bar", "hand"})

    def test_a_nan_funding_rate_propagated_into_cash(self):
        def financing(self, t, u_open, c, b, f, out):
            if f != f:
                self.cash = self.cash - u_open * f if u_open else self.cash
            return _orig["_financing"](self, t, u_open, c, b, f, out)
        self.caught(mock.patch.object(B, "_financing", financing), {"hand", "reference"})

    def test_funding_on_the_position_after_the_next_opens_fills(self):
        """The bar's funding held back and charged at the next bar, on that bar's position after its open."""
        def financing(self, t, u_open, c, b, f, out):
            held = getattr(self, "_held", 0.0)
            self._held = 0.0 if f != f else f
            return _orig["_financing"](self, t, u_open, c, b, held, out)
        self.caught(mock.patch.object(B, "_financing", financing), {"hand", "reference"})

    def test_borrow_charged_on_longs(self):
        """A long accrues the borrow rate on its notional too, like a short."""
        def financing(self, t, u_open, c, b, f, out):
            t_prev = self.t_prev
            _orig["_financing"](self, t, u_open, c, b, f, out)
            if self.qty > 0 and t_prev == t_prev:
                rate = self.b_rate if b != b else b / 100.0
                self.cash -= ((rate * (t - t_prev)) / engine_py.YEAR_US_BROKER) * (self.qty * self._price(c))
        self.caught(mock.patch.object(B, "_financing", financing), {"reference", "invariants", "hand"})

    def test_financing_left_out_of_the_trades(self):
        def close(self, px, reason, out, W=math.nan, forced=False):
            self.fin = 0.0
            return _orig["_close"](self, px, reason, out, W, forced)
        self.caught(mock.patch.object(B, "_close", close), {"reference", "invariants", "hand"})

    def test_the_initial_margin_checked_before_a_reversals_close(self):
        def margin_cut(self, q, px, out):
            cash = self.cash
            self.cash = getattr(self, "_equity_before", cash)
            try:
                return _orig["_margin_cut"](self, q, px, out)
            finally:
                self.cash = cash

        def step(self, args):
            if self.qty != 0.0 and not math.isnan(args[0]):
                self._equity_before = self.cash + self._money_move(self.qty, args[0])
            else:
                self._equity_before = self.cash
            return _orig["step"](self, args)
        with mock.patch.object(B, "_margin_cut", margin_cut):
            self.caught(mock.patch.object(B, "step", step), {"hand", "reference"})

    def test_owe_floored_at_zero(self):
        def close(self, px, reason, out, W=math.nan, forced=False):
            ok = _orig["_close"](self, px, reason, out, W, forced)
            if reason == LIQ and self.cash < 0.0:
                self.cash = 0.0
            return ok
        self.caught(mock.patch.object(B, "_close", close), {"hand", "reference"})

    def test_a_liquidation_placed_before_the_entry(self):
        """The trade table's order of a bar's fills with 0016's rule only (a close after the entry)."""
        with mock.patch.object(engine_py, "after_entry", lambda r: r == CLOSE):
            self.caught(mock.patch.object(engine_py, "after_entry_mask",
                                          lambda a: np.asarray(a, dtype=float) == CLOSE), {"hand"})

    def test_a_liquidation_capped_by_the_participation_limit(self):
        def liquidate(self, px, out, W):
            self._close(px, LIQ, out, *((W,) if self.capacity else ()))
            self.liquidated, self.pend_exit = True, False
        self.caught(mock.patch.object(B, "_liquidate", liquidate), {"hand"})

    def test_the_margin_cut_at_the_price_after_impact(self):
        def margin_cut(self, q, px, out):
            if self.capacity:
                px = px * 1.02
            return _orig["_margin_cut"](self, q, px, out)
        self.caught(mock.patch.object(B, "_margin_cut", margin_cut), {"hand"})

    def test_a_commission_only_cut_counted(self):
        def margin_cut(self, q, px, out):
            r = _orig["_margin_cut"](self, q, px, out)
            if r != q:
                out[self.o_capped] = 1.0
            return r
        self.caught(mock.patch.object(B, "_margin_cut", margin_cut), {"hand", "reference"})

    def test_a_limits_level_read_from_the_open(self):
        """The level's path started at the open for a limit filled inside the bar (the finding of LUC-106's
        review): a gap "through" the level before the position existed."""
        orig, opens = engine_py.tv_exit_fill, {}

        def step(self, args):
            opens["o"] = args[0]
            return _orig["step"](self, args)

        def tv(side, o, h, l, stop, target, ticked=False):
            return orig(side, opens.get("o", o), h, l, stop, target, ticked)
        with mock.patch.object(engine_py, "tv_exit_fill", tv):
            self.caught(mock.patch.object(B, "step", step), {"hand", "reference"})

    def test_no_forgiveness_after_the_bars_funding(self):
        def financing(self, t, u_open, c, b, f, out):
            forgive = getattr(self, "forgive", False)
            self.forgive = False
            try:
                return _orig["_financing"](self, t, u_open, c, b, f, out)
            finally:
                self.forgive = forgive
        self.caught(mock.patch.object(B, "_financing", financing), {"hand"})

    def test_a_resting_short_limit_kept_when_unborrowable(self):
        def step(self, args):
            pend, lim = self.pend, self.pend_limit
            out = _orig["step"](self, args)
            if (self.financing and pend < 0.0 and lim == lim and self.pend == 0.0 and self.qty == 0.0
                    and math.isnan(out[4]) and out[self.o_funding + 3] == 1.0):
                self.pend, self.pend_limit, out[self.o_funding + 3] = pend, lim, 0.0
            return out
        self.caught(mock.patch.object(B, "step", step), {"hand", "reference"})

    def test_an_out_of_range_value_clamped(self):
        """§3.1's first rule: clamped into range (initial to 1e-6, maintenance to the initial) instead of the
        constant (the owner's decision on LUC-106)."""
        def rates(self, i_series, m_series, out):
            i_l = self.c_i if i_series != i_series else i_series
            i_s = self.c_is if i_series != i_series else i_series
            m_l = self.c_m if m_series != m_series else m_series
            m_s = self.c_ms if m_series != m_series else m_series
            res, bad = [], False
            for i, m in ((i_l, m_l), (i_s, m_s)):
                ci = max(i, engine_py.MIN_INITIAL)
                cm = 0.0 if not m >= 0.0 else min(m, ci, engine_py.MAX_MAINTENANCE)
                bad = bad or ci != i or cm != m
                res += [ci, cm]
            self.i_l, self.m_l, self.i_s, self.m_s = res
            if bad:
                out[self.o_clamped] = 1.0
        self.caught(mock.patch.object(B, "_rates", rates), {"hand", "reference"})

    def test_a_series_over_explicit_short_constants(self):
        def rates(self, i_series, m_series, out):
            own = self.own_is, self.own_ms
            self.own_is = self.own_ms = False
            try:
                return _orig["_rates"](self, i_series, m_series, out)
            finally:
                self.own_is, self.own_ms = own
        self.caught(mock.patch.object(B, "_rates", rates), {"hand", "reference"})

    def test_a_rounding_residue_as_a_long_level(self):
        """A fully funded long's level of a few ulps above 0 kept, so a tick grid rounds it up to a tick."""
        self.caught(mock.patch.object(engine_py, "NO_LONG_LEVEL", 0.0), {"hand"})

    def test_a_clamp_counted_as_a_tick_overflow(self):
        def rates(self, i, m, out):
            before = out[self.o_clamped]
            _orig["_rates"](self, i, m, out)
            if out[self.o_clamped] != before and self.overflow is not None:
                self.overflow.record()
                out[self.o_clamped] = before
        self.caught(mock.patch.object(B, "_rates", rates), {"hand", "reference"})


if __name__ == "__main__":
    unittest.main()
