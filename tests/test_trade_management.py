"""Design 0036, phase 2: trade management in the broker (the management bit, IR 22): brackets on the fill bar
(D6), ``trail()`` (D7) and ``Breakeven(moves="stop")`` (D8).

- Compatibility: programs that don't use them keep their IR version, text,
  fingerprint, outputs, trades and snapshots (``trade_management_compat.py``,
  a fixture written on main before LUC-138).
- An independent reference of §3.4, §3.5 and D6-D8 (``reference``), written
  from the design alone with none of the broker's code: the intrabar path,
  each entry's fill point on it, the brackets acting on the rest of the fill
  bar's path, the best price since the fill, the trail's ratchet and its
  activation, the breakeven floor and today's target pin, levels on a tick
  grid in exact arithmetic. Compared with the broker on a random corpus biased
  to make every rule fire (asserted): fill-bar stops and targets, levels
  already passed at an intrabar fill, entries filled inside the bar, both
  extremes first, ratchets that hold, activations, floors that bind, NaN
  distances, bars without prices in a trade, coarse tick grids.
- Rust == Python on every output, on that corpus and a wider one ("reverse"
  with two exit slots, margin, capacity, percent costs, stop-limits, sleeves on
  panels with delistings); batch == live (the Python and Rust streams, the
  live panel, ``backtest(live.log)``); causality; snapshots split at random
  bars and in the middle of a trade.
- §3.4's hand cases, the liquidation rule on a fill bar, the trade table, the
  intents, ``res.costs()``, the compile-time checks (W0232, W0405), IR 22, the
  goldens, and the planted bugs of §8 that phase 2 can hold, each caught, then
  reverted (Rust's are in ``engine/src/broker.rs``).
"""

import functools
import json
import math
import os
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

from test_guarantees import same  # noqa: E402
from test_live_panel import check_live  # noqa: E402
from test_margin import F, live_rows, matrix, on_grid, quiet  # noqa: E402
from entry_orders_golden_program import _prices  # noqa: E402
import weir  # noqa: E402
from weir import (Breakeven, Capacity, Costs, Margin, Orders, Price, Ratio, Volume, WeirError, engine_py,  # noqa: E402
                  from_entry, lag, limit, load_state, percent_of_equity, risk, stop, stop_limit, trail, units)
from weir.orders import FILL_BAR_COSTS, Strategy  # noqa: E402

N_SINGLE = int(os.environ.get("WEIR_TRADE_MANAGEMENT_SINGLE", "60"))
N_WIDE = int(os.environ.get("WEIR_TRADE_MANAGEMENT_WIDE", "40"))
N_PANEL = int(os.environ.get("WEIR_TRADE_MANAGEMENT_PANEL", "12"))
ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
STOP, TARGET = engine_py.STOP, engine_py.TARGET
nan = math.nan


# --- the reference corpus ----------------------------------------------------------------------
def draw(seed):
    """A random strategy's settings, as plain data (the reference reads these, never the Strategy)."""
    rng = np.random.default_rng(seed)
    sp = {"seed": seed}
    sp["tick"] = [None, None, 0.25, 1.0][int(rng.integers(4))]  # a whole-unit grid makes ties and gaps common
    sp["entry"] = ["market", "stop", "limit"][int(rng.choice(3, p=[0.4, 0.4, 0.2]))]
    sp["sides"] = ["long", "short", "both"][int(rng.integers(3))]
    sp["fill_bar"] = rng.random() < 0.7
    sp["stop"] = ["trail_frac", "trail_price", "fixed", None][int(rng.choice(4, p=[0.35, 0.3, 0.25, 0.1]))]
    sp["r_stop"] = float(rng.choice([0.004, 0.01, 0.025]))
    sp["activate"] = float(rng.choice([0.002, 0.006])) if sp["stop"] in ("trail_frac", "trail_price") and \
        rng.random() < 0.35 else None
    sp["frozen"] = bool(rng.integers(2))
    sp["target"] = float(rng.choice([0.006, 0.02])) if rng.random() < 0.6 else None
    sp["breakeven"] = ["stop", "stop", "pin", None][int(rng.integers(4))]
    if sp["breakeven"] == "pin" and sp["target"] is None:
        sp["target"] = 0.02  # the pin moves a target
    if sp["breakeven"] is None and sp["stop"] is None:
        sp["breakeven"] = "stop"
    sp["r_be"] = float(rng.choice([0.002, 0.006]))
    sp["offset"] = [None, "price", "frac"][int(rng.integers(3))] if sp["breakeven"] == "stop" else None
    sp["slip"] = bool(rng.integers(2))
    if sp["stop"] not in ("trail_frac", "trail_price") and sp["breakeven"] != "stop":
        sp["fill_bar"] = True  # every strategy here has the management bit
    return sp


def _offset(sp):
    return {None: 0.0, "price": 0.05 if sp["tick"] is None else sp["tick"], "frac": from_entry(0.001)}[sp["offset"]]


def build(sp, *, name=None):
    tick = sp["tick"]
    P = Price if tick is None else Price(tick=tick)

    def rules(open: P, high: P, low: P, close: P, sig: Ratio, stp: Price, lim: Price, dist: Price) -> Orders:
        kw = {}
        if sp["entry"] == "stop":
            kw.update(entry_type=stop(stp), expire=1)
        elif sp["entry"] == "limit":
            kw.update(entry_type=limit(lim), expire=2)
        act = from_entry(sp["activate"]) if sp["activate"] else None
        st = {"trail_frac": lambda: trail(from_entry(sp["r_stop"]), activate=act),
              "trail_price": lambda: trail(dist, activate=act), "fixed": lambda: from_entry(-sp["r_stop"]),
              None: lambda: None}[sp["stop"]]()
        if sp["breakeven"] == "stop":
            kw["breakeven"] = Breakeven(from_entry(sp["r_be"]), offset=_offset(sp))
        elif sp["breakeven"] == "pin":
            kw["breakeven"] = from_entry(-sp["r_be"])
        return Orders(entry=sig, stop=st, target=from_entry(sp["target"]) if sp["target"] else None,
                      frozen=sp["frozen"], exits_on_fill_bar=sp["fill_bar"], **kw)

    costs = (Costs(commission_pct=0.04, slippage_ticks=int(sp["slip"])) if tick
             else Costs(commission_pct=0.04, slippage=0.01 * sp["slip"]))
    return Strategy(rules, name or f"m{sp['seed']}", size=units(100), costs=costs, capital=10_000.0)


def columns(rng, T, sp, high, low):
    """Signals; a stop entry's level just beyond this bar's extreme on the entry's side, a limit's just inside the
    other one, both off any grid; a trailing distance (a price) that varies, NaN or negative now and then."""
    side = {"long": 1.0, "short": -1.0}.get(sp["sides"])
    sig = np.where(rng.random(T) < 0.4, side if side else rng.choice([1.0, -1.0], T), 0.0)
    buy = sig >= 0.0
    u = rng.choice([0.0, 0.0005, 0.002], T) + rng.integers(0, 97, T) / 100_000.0
    stp = np.where(buy, high * (1.0 + u), low * (1.0 - u))
    lim = np.where(buy, low * (1.0 + u), high * (1.0 - u))
    dist = (high - low) * rng.choice([0.3, 0.8, 1.5], T) + rng.integers(0, 50, T) / 1000.0
    dist[rng.random(T) < 0.04] = np.nan
    dist[rng.random(T) < 0.03] = -1.0
    return {"sig": sig, "stp": stp, "lim": lim, "dist": dist}


def single_data(sp, T=300):
    rng = np.random.default_rng(60_000 + sp["seed"])
    o, h, lo, c = _prices(rng, T, tick=sp["tick"])
    nan_rows = rng.random(T) < 0.03
    for x in (o, h, lo, c):
        x[nan_rows] = np.nan
    df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c},
                      index=pd.date_range("2024-01-01", periods=T, freq="1h"))
    return df.assign(**columns(rng, T, sp, h, lo))


@functools.lru_cache(maxsize=None)
def single_corpus():
    out = []
    for seed in range(N_SINGLE):
        sp = draw(seed)
        s, df = build(sp), single_data(sp)
        out.append((sp, s, df, quiet(s.backtest, df, engine="python")))
    return out


# --- the reference: §3.4, §3.5 and D6-D8 from the design alone ----------------------------------
def _grid(x, tick, up):
    """A float level on the grid (0002 §4.4, exact), as a float price; unticked: the level itself."""
    if tick is None or x != x:
        return x
    return float(on_grid(F(x), F(tick), up))


def _path(o, h, lo, c):
    """§3.4: open, the extreme nearer the open (the high only when strictly nearer), the other, the close."""
    return [o, h, lo, c] if h - o < o - lo else [o, lo, h, c]


def _first_reach(path, x):
    for k in range(3):
        if min(path[k], path[k + 1]) <= x <= max(path[k], path[k + 1]):
            return k
    raise AssertionError("an entry filled where its bar never went")


def _scan(side, pts, stop_, target):
    """The first level the points reach: one already passed at the first point fills there, a stop first; else
    the first segment that crosses one fills at it. (price, reason) or None."""
    ok = lambda v: v == v and abs(v) != math.inf  # noqa: E731
    against = (lambda p, v: p <= v) if side > 0 else (lambda p, v: p >= v)
    favour = (lambda p, v: p >= v) if side > 0 else (lambda p, v: p <= v)
    if ok(stop_) and against(pts[0], stop_):
        return pts[0], STOP
    if ok(target) and favour(pts[0], target):
        return pts[0], TARGET
    for a, b in zip(pts, pts[1:]):
        if ok(stop_) and against(b, stop_) and not against(a, stop_):
            return stop_, STOP
        if ok(target) and favour(b, target) and not favour(a, target):
            return target, TARGET
    return None


def _tighter(side, a, b):
    if a != a:
        return b
    if b != b:
        return a
    return max(a, b) if side > 0 else min(a, b)


def reference(sp, d):
    """Per bar, what the design says: the entry and exit fills before slippage, the exit's reason, the position,
    the stop and target in force for the next bar, the best price since the fill and the breakeven floor; and a
    count of the events the corpus asserts."""
    tick = sp["tick"]
    adv = (tick if sp["slip"] else 0.0) if tick else 0.01 * sp["slip"]
    o, h, lo, c = (d[k] for k in ("open", "high", "low", "close"))
    trailing = sp["stop"] in ("trail_frac", "trail_price")
    ev = dict.fromkeys(("fb_stop", "fb_target", "passed", "intrabar_fb", "high_first", "low_first", "held",
                        "activated", "floors", "binding", "pins", "nan_dist", "nan_in_trade", "trail_exit"), 0)
    rows = []
    side = 0.0
    avg = stop_ = target = best = floor = trail_d = nan
    trail_on = pinned = False
    pend = None  # (side, kind, level, stop value, target value, age)

    def dist_of(v, ref):
        """The trail's distance from the stop value ``v``: a price, or a fraction of ``ref`` (the fill)."""
        if not (v == v and 0.0 <= v < math.inf):
            return nan
        return v if sp["stop"] == "trail_price" else ref * v

    def trail_level(anchor, v, s):
        dd = dist_of(v, avg)
        return nan if dd != dd else _grid(anchor - s * dd, tick, s < 0)

    def stop_value(t):
        return d["dist"][t] if sp["stop"] == "trail_price" else sp["r_stop"] if trailing else -sp["r_stop"]

    for t in range(len(o)):
        bar = {"entry": nan, "exit": nan, "reason": 0.0}
        if any(x != x for x in (o[t], h[t], lo[t], c[t])):
            ev["nan_in_trade"] += side != 0.0
            bar.update(position=side, stop=stop_, target=target, best=best, floor=floor)
            rows.append(bar)
            continue
        path = _path(o[t], h[t], lo[t], c[t])
        seg, start = None, None
        if pend is not None and side == 0.0:
            p_side, kind, level, v_stop, v_target, _ = pend
            raw = nan
            if kind == "market":
                raw = o[t]
            elif kind == "stop":
                if (o[t] >= level) if p_side > 0 else (o[t] <= level):
                    raw = o[t]
                elif (h[t] >= level) if p_side > 0 else (lo[t] <= level):
                    raw = level
            elif (o[t] <= level) if p_side > 0 else (o[t] >= level):
                raw = o[t]
            elif (lo[t] <= level) if p_side > 0 else (h[t] >= level):
                raw = level
            if raw == raw:
                side, pend = p_side, None
                avg = raw + side * adv
                bar["entry"] = raw
                best, floor, trail_d, pinned = nan, nan, v_stop, False
                trail_on = trailing and not sp["activate"]
                stop_ = target = nan
                if sp["frozen"] or sp["fill_bar"]:  # the levels decided with the entry, priced from the fill
                    if trailing:
                        stop_ = trail_level(raw, v_stop, side) if sp["fill_bar"] and trail_on else nan
                    elif sp["stop"] == "fixed":
                        stop_ = _grid(avg * (1.0 + side * v_stop), tick, side < 0)
                    if sp["target"]:
                        target = _grid(avg * (1.0 + side * v_target), tick, side > 0)
                seg = 0 if raw == o[t] else _first_reach(path, raw)
                start = raw
                ev["high_first" if path[1] == h[t] else "low_first"] += 1
                if sp["fill_bar"]:
                    hit = _scan(side, [start] + path[seg + 1:], stop_, target)
                    ev["intrabar_fb"] += seg > 0 or raw != o[t]
                    if hit is not None:
                        bar["exit"], bar["reason"] = hit
                        ev["fb_stop" if hit[1] == STOP else "fb_target"] += 1
                        ev["passed"] += hit[0] == start and raw != o[t]
                        side, avg, stop_, target, best, floor, trail_on = 0.0, nan, nan, nan, nan, nan, False
        elif side != 0.0:  # a position from an earlier bar: the brackets along the whole path
            hit = _scan(side, path, stop_, target)
            if hit is not None:
                bar["exit"], bar["reason"] = hit
                ev["trail_exit"] += trailing and hit[1] == STOP
                side, avg, stop_, target, best, floor, trail_on = 0.0, nan, nan, nan, nan, nan, False
        # the close: the best price, the trail's activation, the levels, the floor, the pin
        if side != 0.0:
            pts = [start] + path[seg + 1:] if seg is not None else path[1:3]
            bar_best = max(pts) if side > 0 else min(pts)
            best = _tighter(side, best, bar_best)
            if trailing and not trail_on:
                act = _grid(avg * (1.0 + side * sp["activate"]), tick, side > 0)
                if (bar_best > act) if side > 0 else (bar_best < act):
                    trail_on = True
                    ev["activated"] += 1
            v_stop, v_target = stop_value(t), sp["target"] if sp["target"] else nan
            if not sp["frozen"]:
                missing = (sp["stop"] is not None and v_stop != v_stop) or (sp["target"] is not None and
                                                                             v_target != v_target)
                ev["nan_dist"] += missing
                if not missing:
                    if trailing and trail_on:
                        cand = trail_level(best, v_stop, side)
                        ev["held"] += cand == cand and stop_ == stop_ and _tighter(side, stop_, cand) != cand
                        stop_ = _tighter(side, stop_, cand)
                    elif sp["stop"] == "fixed":
                        stop_ = _grid(avg * (1.0 + side * v_stop), tick, side < 0)
                    if sp["target"] and not pinned:
                        target = _grid(avg * (1.0 + side * v_target), tick, side > 0)
            elif trailing and trail_on:
                stop_ = _tighter(side, stop_, trail_level(best, trail_d, side))
            if sp["breakeven"] == "stop":
                if floor != floor:
                    trig = _grid(avg * (1.0 + side * sp["r_be"]), tick, side > 0)
                    if (bar_best > trig) if side > 0 else (bar_best < trig):
                        off = sp["offset"]
                        if off is None:
                            floor = avg
                        elif off == "price":
                            floor = _grid(avg + side * _offset(sp), tick, side < 0)
                        else:
                            floor = _grid(avg * (1.0 + side * 0.001), tick, side < 0)
                        ev["floors"] += 1
                ev["binding"] += floor == floor and _tighter(side, stop_, floor) == floor and stop_ != floor
                stop_ = _tighter(side, stop_, floor)
            elif sp["breakeven"] == "pin" and not pinned:
                trig = _grid(avg * (1.0 - side * sp["r_be"]), tick, side < 0)
                if (lo[t] < trig) if side > 0 else (h[t] > trig):
                    target, pinned = avg, True
                    ev["pins"] += 1
        # resting entries age; this close's request
        if pend is not None and pend[1] != "market":
            age = pend[5] + 1
            pend = None if age >= {"stop": 1, "limit": 2}[pend[1]] else pend[:5] + (age,)
        want = d["sig"][t]
        if want == want and want != 0.0:
            new = 1.0 if want > 0 else -1.0
            v = (stop_value(t), sp["target"] if sp["target"] else nan)
            if sp["entry"] == "market":
                if side == 0.0:
                    pend = (new, "market", nan) + v + (0,)
            else:
                raw_level = d["stp"][t] if sp["entry"] == "stop" else d["lim"][t]
                up = (new > 0) if sp["entry"] == "stop" else (new < 0)
                pend = (new, sp["entry"], _grid(raw_level, tick, up)) + v + (0,)
        bar.update(position=side, stop=stop_, target=target, best=best, floor=floor)
        rows.append(bar)
    return rows, ev


def _same(a, b):
    return (a != a and b != b) or a == b


def compare(sp, bars, rows) -> list:
    """The broker's columns against the reference, bar by bar (fills before slippage)."""
    adv = (sp["tick"] if sp["slip"] else 0.0) if sp["tick"] else 0.01 * sp["slip"]
    col = {k: bars[k].to_numpy() for k in ("entry_price", "exit_price", "exit_reason", "position", "stop", "target",
                                           "best_price", "stop_floor", "entry_qty")}
    for t, r in enumerate(rows):
        side = math.copysign(1.0, col["entry_qty"][t]) if col["entry_qty"][t] == col["entry_qty"][t] else 0.0
        entry = col["entry_price"][t] - side * adv
        held = col["position"][t]
        x_side = side if side else (1.0 if t and rows[t - 1]["position"] > 0 else -1.0)
        exit_ = col["exit_price"][t] + x_side * adv
        for what, got, want in (("entry", entry, r["entry"]), ("exit", exit_, r["exit"])):
            if not (_same(got, want) or abs(got - want) <= 1e-9 * max(1.0, abs(want))):
                return [f"seed {sp['seed']} bar {t}: {what} {got} != {want}"]
        for what, got, want in (("reason", col["exit_reason"][t], r["reason"]),
                                ("position", math.copysign(1.0, held) if held else 0.0, r["position"]),
                                ("stop", col["stop"][t], r["stop"]), ("target", col["target"][t], r["target"]),
                                ("best", col["best_price"][t], r["best"]), ("floor", col["stop_floor"][t], r["floor"])):
            if not _same(got, want):
                return [f"seed {sp['seed']} bar {t}: {what} {got} != {want}"]
    return []


def reference_failures(sp, res, df) -> tuple:
    rows, ev = reference(sp, {k: df[k].to_numpy() for k in df.columns})
    return compare(sp, res.bars, rows), ev


def corpus_events() -> dict:
    total: dict = {}
    for sp, s, df, res in single_corpus():
        for k, v in reference_failures(sp, res, df)[1].items():
            total[k] = total.get(k, 0) + v
    return total


# --- §8's invariants, from the outputs alone ---------------------------------------------------
def invariant_failures(sp, res, df) -> list:
    """Within a trade, a trailing stop never loosens and a breakeven floor never drops (and is never looser
    than the stop); every exit inside its bar's range or at its open; exits per bar within the slots."""
    out = []
    b = res.bars
    pos, stp, flo = (b[k].to_numpy() for k in ("position", "stop", "stop_floor"))
    ep, xp = b["entry_price"].to_numpy(), b["exit_price"].to_numpy()
    o, h, lo = (df[k].to_numpy() for k in ("open", "high", "low"))
    adv = (sp["tick"] if sp["slip"] else 0.0) if sp["tick"] else 0.01 * sp["slip"]
    trailing = sp["stop"] in ("trail_frac", "trail_price")
    for t in range(1, len(b)):
        same_trade = pos[t] != 0 and pos[t - 1] != 0 and ep[t] != ep[t] and xp[t] != xp[t]
        if not same_trade or o[t] != o[t]:
            continue
        s = 1.0 if pos[t] > 0 else -1.0
        if trailing and stp[t - 1] == stp[t - 1] and not (s * (stp[t] - stp[t - 1]) >= 0):
            out.append(f"bar {t}: the trailing stop loosened")
        if flo[t - 1] == flo[t - 1] and flo[t] != flo[t - 1]:
            out.append(f"bar {t}: the floor moved")
        if flo[t] == flo[t] and not s * (stp[t] - flo[t]) >= 0:
            out.append(f"bar {t}: a stop looser than its floor")
    for t in np.flatnonzero(~np.isnan(xp)):
        raw = [xp[t] + adv, xp[t] - adv]
        if not any(r == o[t] or lo[t] - 1e-9 <= r <= h[t] + 1e-9 for r in raw):
            out.append(f"bar {t}: an exit outside its bar")
    return out


# --- a wider corpus: Rust == Python and batch == live with every other block ---------------------
def wide(seed, *, sleeves=None):
    """A strategy with trade management and the other blocks: "reverse" (two exit slots), margin, capacity,
    percent costs, stop-limits, a market-on-close rule, sizes by equity and risk."""
    rng = np.random.default_rng(seed)
    tick = [None, 0.25, 0.01][int(rng.integers(3))]
    P = Price if tick is None else Price(tick=tick)
    policy = ["ignore", "reverse"][int(rng.integers(2))]
    entry = "market" if policy == "reverse" else ["market", "stop", "stop_limit", "limit"][int(rng.integers(4))]
    block = [None, "margin", "capacity", "percent"][int(rng.integers(4))]
    if block == "capacity" and policy == "reverse":
        block = "margin"
    st = int(rng.integers(4))
    frozen, fb, moc = bool(rng.integers(2)), rng.random() < 0.8, rng.random() < 0.4
    be = int(rng.integers(3))
    if st in (0, 3) and be != 1:
        fb = True  # every strategy here has the management bit
    act = from_entry(0.003) if rng.random() < 0.3 else None
    size = [units(40), percent_of_equity(150), risk(150.0)][int(rng.integers(3))]
    if st == 0 or (st in (1, 2) and act is not None):
        size = units(40)  # risk() needs a stop from the fill
    if block == "margin":
        size = percent_of_equity(950)  # leveraged: a liquidation level about 1% away

    def rules(open: P, high: P, low: P, close: P, sig: Ratio, stp: Price, lim: Price, dist: Price,
              flag: Ratio) -> Orders:
        kw = {}
        if entry == "stop":
            kw.update(entry_type=stop(stp), expire=2)
        elif entry == "stop_limit":
            kw.update(entry_type=stop_limit(stp, stp * (1.0 + 0.002 * sig)), expire=3)
        elif entry == "limit":
            kw.update(entry_type=limit(lim), expire=2)
        if moc:
            kw["exit_on_close"] = lag(flag, 1) > 0.5
        stop_ = [None, trail(from_entry(0.008), activate=act), trail(dist, activate=act), from_entry(-0.01)][st]
        kw["breakeven"] = [None, Breakeven(from_entry(0.004), offset=from_entry(0.0005)), from_entry(-0.003)][be]
        if kw["breakeven"] is None and stop_ is None:
            kw["breakeven"] = Breakeven(from_entry(0.004))
        return Orders(entry=sig, stop=stop_, target=from_entry(0.02), frozen=frozen, exits_on_fill_bar=fb,
                      when_in_position=policy, **kw)

    fn = rules
    if block == "capacity":
        def rules_v(open: P, high: P, low: P, close: P, volume: Volume, sig: Ratio, stp: Price, lim: Price,
                    dist: Price, flag: Ratio) -> Orders:
            return rules(open, high, low, close, sig, stp, lim, dist, flag)
        fn = rules_v
    if block == "percent":
        costs = Costs(commission_pct=0.03, slippage_pct=0.02, half_spread_pct=0.01)
    elif tick:
        costs = Costs(commission_pct=0.04, slippage_ticks=1)
    else:
        costs = Costs(commission_pct=0.04, slippage=0.01)
    s = Strategy(fn, f"w{seed}", size=size, costs=costs, capital=10_000.0 * (sleeves or 1), sleeves=sleeves,
                 margin=Margin(0.1, 0.095, 0.5) if block == "margin" else None,
                 capacity=Capacity(0.3, impact=0.02) if block == "capacity" else None)
    return s, tick



def wide_frame(rng, T, tick, n_lanes=None):
    o, h, lo, c = _prices(rng, T, tick=tick)
    nan_rows = rng.random(T) < 0.02
    for x in (o, h, lo, c):
        x[nan_rows] = np.nan
    sig = np.where(rng.random(T) < 0.35, rng.choice([1.0, -1.0], T), 0.0)
    buy = sig >= 0.0
    u = rng.integers(0, 97, T) / 100_000.0
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": rng.integers(50, 5_000, T) * 1.0,
                         "sig": sig, "stp": np.where(buy, h * (1.0 + u), lo * (1.0 - u)),
                         "lim": np.where(buy, lo * (1.0 + u), h * (1.0 - u)),
                         "dist": (h - lo) * rng.choice([0.3, 1.0, 2.0], T),
                         "flag": (rng.random(T) < 0.15).astype(float)})


@functools.lru_cache(maxsize=None)
def wide_corpus():
    out = []
    for seed in range(1_000, 1_000 + N_WIDE):
        s, tick = wide(seed)
        df = wide_frame(np.random.default_rng(seed + 7), 250, tick)
        df.index = pd.date_range("2024-01-01", periods=len(df), freq="1h")
        if s.capacity is None:
            df = df.drop(columns="volume")
        out.append((seed, s, df, quiet(s.backtest, df, engine="python")))
    return out


@functools.lru_cache(maxsize=None)
def panel_corpus():
    out = []
    for seed in range(2_000, 2_000 + N_PANEL):
        rng = np.random.default_rng(seed)
        n, T = int(rng.integers(2, 6)), 160
        _, tick = wide(seed)
        times = pd.date_range("2024-01-01", periods=T, freq="1h")
        parts = []
        for j in range(n):
            a = 0 if rng.random() < 0.5 else int(rng.integers(0, T // 2))
            b = T if rng.random() < 0.5 else int(rng.integers(a + 10, T + 1))
            part = wide_frame(rng, b - a, tick)
            keep = rng.random(b - a) >= 0.08
            keep[0] = True
            part = part[keep]
            part.index = pd.MultiIndex.from_arrays([times[a:b][keep], [f"X{j}"] * int(keep.sum())],
                                                   names=["t", "inst"])
            parts.append(part)
        df = pd.concat(parts).sort_index(level=0, kind="stable")
        s, _ = wide(seed, sleeves=n)
        if s.capacity is None:
            df = df.drop(columns="volume")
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
    for col in [x for x in ("sig", "stp", "lim", "dist", "flag") if x in noisy]:
        noisy.loc[rows, col] = rng.permutation(noisy.loc[rows, col].to_numpy())
    if tick:
        for col in ("open", "high", "low", "close"):
            noisy[col] = np.round(noisy[col] / tick) * tick
        noisy["high"] = noisy[["open", "high", "close"]].max(axis=1)
        noisy["low"] = noisy[["open", "low", "close"]].min(axis=1)
    return noisy


# --- hand cases ---------------------------------------------------------------------------------
def hand(rows, *, tick=None, policy="ignore", size=None, margin=None, costs=None, **kw):
    """A strategy over hand-written bars (o, h, l, c, sig, stp, lvl, d) and its Python and Rust results: ``stp`` is
    a stop entry's level (used when ``entry_type="stop"``), ``lvl`` a stop level and ``d`` a trail distance."""
    P = Price if tick is None else Price(tick=tick)
    opts = dict(kw)
    entry_type = opts.pop("entry_type", "market")

    def rules(open: P, high: P, low: P, close: P, sig: Ratio, stp: Price, lvl: Price, d: Price) -> Orders:
        extra = {k: (v(lvl, d) if callable(v) else v) for k, v in opts.items()}
        if entry_type == "stop":
            extra["entry_type"] = stop(stp)
        elif entry_type == "limit":
            extra["entry_type"] = limit(stp)
        return Orders(entry=sig, when_in_position=policy, **extra)

    s = Strategy(rules, "hand", size=size or units(100), costs=costs or Costs(), margin=margin)
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "sig", "stp", "lvl", "d"], dtype=float)
    out = [quiet(s.backtest, df, engine=e) for e in ENGINES]
    for r in out[1:]:
        assert same(r.bars.to_numpy(dtype=float), out[0].bars.to_numpy(dtype=float)), "Rust != Python"
    return s, out[0]


def flat(px, sig=0.0, stp=nan, lvl=nan, d=nan):
    return [px, px, px, px, sig, stp, lvl, d]


class Hand(unittest.TestCase):
    """§3.4's and D6-D8's cases on both engines (``hand`` checks they agree)."""

    def test_the_two_worked_bars_of_section_3_4(self):
        """A buy stop at 10.00 with a stop at 9.90: on 9.95 / 10.20 / 9.85 the low comes first, the entry fills at
        10.00 after it, and the trade survives; on 9.95 / 10.05 / 9.80 it fills on the way up and is stopped at
        9.90 on the way down, in the same bar. Without fill-bar brackets the trade survives that bar."""
        for bar, fb, exit_ in (([9.95, 10.20, 9.85, 10.10], True, nan), ([9.95, 10.05, 9.80, 9.90], True, 9.90),
                               ([9.95, 10.05, 9.80, 9.90], False, nan)):
            _, r = hand([flat(9.95, 1.0, 10.0, 9.90), bar + [0, nan, 9.90, nan]], entry_type="stop",
                        stop=lambda lvl, d: lvl, exits_on_fill_bar=fb)
            b = r.bars
            with self.subTest(bar=bar, fill_bar=fb):
                self.assertEqual(b["entry_price"].iat[1], 10.0)
                self.assertTrue(same(b["exit_price"].iat[1], exit_))
                self.assertEqual(b["position"].iat[1], 0.0 if exit_ == exit_ else 100.0)
                if exit_ == exit_:  # one entry and one exit on the bar, in that order
                    self.assertEqual(r.trades[["entry_bar", "exit_bar", "reason"]].values.tolist(), [[1, 1, "stop"]])

    def test_a_stop_already_passed_at_an_intrabar_fill(self):
        """§3.4: a buy stop at 10 filled on the way up from the low, with a stop at 10.05 decided with it: the
        stop is passed at the fill point, and fills there (at 10), as a gap through a level fills at the open."""
        _, r = hand([flat(9.9, 1.0, 10.0, 10.05), [9.9, 10.2, 9.8, 10.1, 0, nan, 10.05, nan]], entry_type="stop",
                    stop=lambda lvl, d: lvl, exits_on_fill_bar=True)
        self.assertEqual((r.bars["entry_price"].iat[1], r.bars["exit_price"].iat[1]), (10.0, 10.0))

    def test_a_market_entry_checks_the_whole_bar(self):
        """An entry at the open: the fill bar is checked as a later bar is (``tv_exit_fill``): a target and a stop
        both inside the bar fill by the nearer extreme."""
        for bar, want in (([100, 103, 97, 101], (98.0, STOP)), ([100, 101, 97, 101], (98.0, STOP)),
                          ([100, 102.5, 99, 101], (102.0, TARGET))):
            _, r = hand([flat(100, 1.0), bar + [0, nan, nan, nan]], stop=from_entry(-0.02), target=from_entry(0.02),
                        exits_on_fill_bar=True)
            with self.subTest(bar=bar):
                self.assertEqual((r.bars["exit_price"].iat[1], r.bars["exit_reason"].iat[1]), want)

    def test_a_non_frozen_stop_on_its_fill_bar(self):
        """The fill bar's stop is the one decided with the entry (95, priced from it); at that bar's close the
        rules' stop (97) replaces it, as on any bar (D6)."""
        _, r = hand([flat(100, 1.0, lvl=95.0), [100, 101, 96, 100, 0, nan, 97.0, nan],
                     [100, 100.5, 96.5, 99, 0, nan, 97.0, nan]], stop=lambda lvl, d: lvl, exits_on_fill_bar=True)
        b = r.bars
        self.assertEqual(b["position"].iat[1], 100.0)  # the low of 96 is above the decided 95
        self.assertEqual(b["stop"].iat[1], 97.0)
        self.assertEqual((b["exit_price"].iat[2], b["exit_reason"].iat[2]), (97.0, STOP))

    def test_the_trail_never_loosens(self):
        """A trail of a varying distance from the best price: 102 - 1 = 101; a wider distance on the next bar
        (2) would put it at 100, so it stays at 101; a NaN or negative distance leaves it too."""
        _, r = hand([flat(100, 1.0, d=1.0), [100, 102, 99.5, 101.5, 0, nan, nan, 1.0],
                     [101.4, 101.6, 101.2, 101.3, 0, nan, nan, 2.0], [101.3, 101.5, 101.2, 101.4, 0, nan, nan, nan],
                     [101.3, 101.9, 101.2, 101.8, 0, nan, nan, -1.0], [101.8, 101.9, 100.5, 101.0, 0, nan, nan, 1.0]],
                    stop=lambda lvl, d: trail(d))
        b = r.bars
        self.assertEqual(b["best_price"].tolist()[1:5], [102.0, 102.0, 102.0, 102.0])
        self.assertEqual(b["stop"].tolist()[1:5], [101.0, 101.0, 101.0, 101.0])
        self.assertEqual((b["exit_price"].iat[5], b["exit_reason"].iat[5]), (101.0, STOP))

    def test_a_trail_from_the_fill_on_its_fill_bar(self):
        """With fill-bar brackets a trail acts on the fill bar's path from ``fill - distance``: a long filled at
        the open of 100 with a distance of 1 is stopped at 99 by a fall to 98.5 in that bar."""
        _, r = hand([flat(100, 1.0, d=1.0), [100, 100.5, 98.5, 99, 0, nan, nan, 1.0]], stop=lambda lvl, d: trail(d),
                    exits_on_fill_bar=True)
        self.assertEqual((r.bars["exit_price"].iat[1], r.bars["exit_reason"].iat[1]), (99.0, STOP))
        _, r = hand([flat(100, 1.0, d=1.0), [100, 100.5, 98.5, 99, 0, nan, nan, 1.0]], stop=lambda lvl, d: trail(d))
        self.assertEqual(r.bars["position"].iat[1], 100.0)

    def test_the_trail_is_anchored_at_the_fill_point_not_the_cost(self):
        """§3.5 / D7: the trail reads the best price, which starts at the fill point on the bar's path, not at the
        fill price after costs (a price no bar traded). A buy at the open of 10.00 with 0.05 of slippage and a trail
        of 0.10: from its fill bar's close the stop is 10.02 - 0.10 = 9.92 with fill-bar brackets or without, and a
        low of 9.93 two bars later doesn't stop it."""
        rows = [flat(10.0, 1.0, d=0.10), [10.0, 10.02, 9.97, 10.0, 0, nan, nan, 0.10],
                [10.0, 10.01, 9.96, 9.98, 0, nan, nan, 0.10], [9.98, 10.0, 9.93, 9.95, 0, nan, nan, 0.10]]
        got = []
        for fb in (True, False):
            _, r = hand(rows, stop=lambda lvl, d: trail(d), exits_on_fill_bar=fb, costs=Costs(slippage=0.05))
            got.append(r.bars)
        for b in got:
            self.assertEqual(b["best_price"].iat[1], 10.02)
            self.assertAlmostEqual(b["stop"].iat[1], 9.92, places=12)
            self.assertEqual(b["position"].iat[3], 100.0)
        self.assertTrue(same(got[0]["stop"].to_numpy()[1:], got[1]["stop"].to_numpy()[1:]))

    def test_the_trail_waits_for_its_activation_level(self):
        """``trail(1, activate=101)``: no stop until a bar trades beyond 101; then 1 behind the best price."""
        _, r = hand([flat(100, 1.0, d=1.0), [100, 100.8, 99, 100.5, 0, nan, nan, 1.0],
                     [100.5, 101.5, 100.2, 101, 0, nan, nan, 1.0]],
                    stop=lambda lvl, d: trail(d, activate=101.0))
        self.assertTrue(np.isnan(r.bars["stop"].iat[1]))
        self.assertEqual(r.bars["stop"].iat[2], 100.5)

    def test_the_floor_holds_against_a_looser_stop(self):
        """``Breakeven(101, moves="stop")``: a bar through 101 floors the stop at the entry price; the rules' stop
        of 95, then 90, can't lower it; the trade is then stopped at 100."""
        _, r = hand([flat(100, 1.0, lvl=95.0), [100, 101.5, 99, 101, 0, nan, 95.0, nan],
                     [101, 101.2, 100.5, 101, 0, nan, 90.0, nan], [101, 101.1, 99.5, 100, 0, nan, 90.0, nan]],
                    stop=lambda lvl, d: lvl, breakeven=Breakeven(101.0))
        b = r.bars
        self.assertEqual(b["stop_floor"].tolist()[1:3], [100.0, 100.0])
        self.assertEqual(b["stop"].tolist()[1:3], [100.0, 100.0])
        self.assertEqual((b["exit_price"].iat[3], b["exit_reason"].iat[3]), (100.0, STOP))

    def test_the_floor_with_an_offset_and_no_stop(self):
        """With no ``stop=`` the floor becomes the stop; an offset of 0.5 puts it above the entry (a short: below)."""
        for side, bar, floor in ((1.0, [100, 102, 99.5, 101], 100.5), (-1.0, [100, 100.5, 98, 99], 99.5)):
            _, r = hand([flat(100, side), bar + [0, nan, nan, nan]],
                        breakeven=Breakeven(from_entry(0.01), offset=0.5))
            with self.subTest(side=side):
                self.assertEqual((r.bars["stop_floor"].iat[1], r.bars["stop"].iat[1]), (floor, floor))

    def test_the_trigger_counts_the_path_after_the_fill(self):
        """On a fill bar the trigger is checked on the path after the fill: a buy stop at 10 filled on the way up
        from the low to 10.3: a trigger at 10.2 fires, one at 10.4 doesn't."""
        for trig, fired in ((10.2, True), (10.4, False)):
            _, r = hand([flat(9.9, 1.0, 10.0), [9.9, 10.3, 9.8, 10.1, 0, nan, nan, nan]], entry_type="stop",
                        breakeven=Breakeven(trig))
            with self.subTest(trigger=trig):
                self.assertEqual(r.bars["stop_floor"].iat[1] == 10.0, fired)
        # a buy limit at 10 filled on the way down from a high of 10.8 (the high first): 10.8 came before it
        _, r = hand([flat(10.5, 1.0, 10.0), [10.5, 10.8, 9.8, 9.9, 0, nan, nan, nan]], entry_type="limit",
                    breakeven=Breakeven(10.5))
        self.assertEqual(r.bars["entry_price"].iat[1], 10.0)
        self.assertTrue(np.isnan(r.bars["stop_floor"].iat[1]))
        self.assertEqual(r.bars["best_price"].iat[1], 10.0)

    def test_breakeven_level_keeps_its_meaning(self):
        """``breakeven=level`` pins the target (TASC's rule), and ``Breakeven(level, moves="target")`` is the same
        program: the same IR text and fingerprint, no management bit."""
        def a(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0, target=from_entry(0.05), breakeven=from_entry(-0.01))

        def b(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0, target=from_entry(0.05), breakeven=Breakeven(from_entry(-0.01), moves="target"))
        sa, sb = Strategy(a, "x"), Strategy(b, "x")
        self.assertEqual(sa.ir.to_text(), sb.ir.to_text())
        self.assertFalse(sa.saved_ir().startswith("weir-ir 22\n"))
        self.assertNotIn("best_price", sa.bar_columns)

    def test_reverse_with_fill_bar_brackets_has_two_slots(self):
        """A reversal at the open (slot 1), then a stop of the new position on the same bar (slot 2)."""
        _, r = hand([flat(100, 1.0), [100, 100, 100, 100, -1, nan, nan, nan], [100, 102.5, 99.5, 101, 0, nan, nan, nan]],
                    policy="reverse", stop=from_entry(-0.02), exits_on_fill_bar=True)
        b = r.bars
        self.assertEqual((b["exit_reason"].iat[2], b["exit2_reason"].iat[2]), (engine_py.REVERSE, STOP))
        self.assertEqual(b["exit2_price"].iat[2], 102.0)
        self.assertEqual(r.trades["reason"].tolist(), ["reverse", "stop"])

    def test_the_liquidation_rule_on_a_fill_bar(self):
        """§3.4: design 0022's liquidation level keeps its rule on the fill bar (from the fill, both extremes count).
        A buy stop at 100 filled after a low that is below the liquidation level is liquidated, even though its
        own stop, reached later on the path, is nearer; with the low after the fill the stop fills first."""
        size, margin = percent_of_equity(1000), Margin(0.1, 0.095, 0.5)  # a liquidation level of 99.45
        _, r = hand([flat(99.9, 1.0, 100.0, 99.5), [99.9, 101.0, 99.0, 100.5, 0, nan, 99.5, nan]], entry_type="stop",
                    stop=lambda lvl, d: lvl, exits_on_fill_bar=True, size=size, margin=margin)
        liq = r.bars["exit_reason"].iat[1]
        self.assertEqual(liq, engine_py.LIQUIDATION)  # the low of 99.0 came before the fill
        _, r = hand([flat(99.9, 1.0, 100.0, 99.5), [99.9, 100.2, 99.0, 99.2, 0, nan, 99.5, nan]], entry_type="stop",
                    stop=lambda lvl, d: lvl, exits_on_fill_bar=True, size=size, margin=margin)
        self.assertEqual((r.bars["exit_price"].iat[1], r.bars["exit_reason"].iat[1]), (99.5, STOP))

    def test_trade_state_survives_a_bar_without_prices(self):
        _, r = hand([flat(100, 1.0, d=1.0), [100, 102, 99.5, 101.5, 0, nan, nan, 1.0], [nan] * 4 + [0, nan, nan, 1.0],
                     [101.5, 101.6, 100.8, 101, 0, nan, nan, 1.0]], stop=lambda lvl, d: trail(d))
        self.assertEqual(r.bars["best_price"].iat[2], 102.0)
        self.assertEqual((r.bars["exit_price"].iat[3], r.bars["exit_reason"].iat[3]), (101.0, STOP))

    def test_a_tick_grid(self):
        """On a 0.25 grid a trail rounds the way a stop does (a long's down) and a floor's offset too."""
        _, r = hand([flat(100, 1.0, d=0.6), [100, 101.1 - 0.1, 99.5, 100.75, 0, nan, nan, 0.6]], tick=0.25,
                    stop=lambda lvl, d: trail(d))
        self.assertEqual(r.bars["stop"].iat[1], 100.25)  # 101.0 - 0.6 = 100.4, down to 100.25

    def test_intents_follow_the_trail(self):
        s, _ = hand([flat(100, 1.0, d=1.0)], stop=lambda lvl, d: trail(d))
        live = s.live(engine="python")
        live.update(open=100.0, high=100.0, low=100.0, close=100.0, sig=1.0, stp=nan, lvl=nan, d=1.0)
        step = live.update(open=100.0, high=102.0, low=99.5, close=101.5, sig=0.0, stp=nan, lvl=nan, d=1.0)
        self.assertIn({"type": "stop", "side": -1, "price": 101.0, "qty": 100.0, "reason": "stop"}, step.intents)
        step = live.update(open=101.5, high=103.0, low=101.2, close=102.5, sig=0.0, stp=nan, lvl=nan, d=1.0)
        self.assertIn({"type": "stop", "side": -1, "price": 102.0, "qty": 100.0, "reason": "stop"}, step.intents)

    def test_fills_put_a_fill_bar_exit_after_its_entry(self):
        s, _ = hand([flat(9.95, 1.0, 10.0, 9.90)], entry_type="stop", stop=lambda lvl, d: lvl, exits_on_fill_bar=True)
        live = s.live(engine="python")
        live.update(open=9.95, high=9.95, low=9.95, close=9.95, sig=1.0, stp=10.0, lvl=9.90, d=nan)
        step = live.update(open=9.95, high=10.05, low=9.80, close=9.90, sig=0.0, stp=nan, lvl=9.90, d=nan)
        self.assertEqual([f["kind"] for f in step.expected_fills], ["entry", "stop"])


def old_tv_exit_fill(side, o, h, l, stop, target, ticked=False):
    """``engine_py.tv_exit_fill`` as it was on main before LUC-138, frozen here as the oracle for the one bracket
    scan (``path_exit``) that replaced it."""
    has_s, has_t = not (math.isnan(stop) or math.isinf(stop)), not (math.isnan(target) or math.isinf(target))
    if side > 0:
        if has_s and o <= stop:
            return o, STOP
        if has_t and o >= target:
            return o, TARGET
        hit_s, hit_t = has_s and l <= stop, has_t and h >= target
    else:
        if has_s and o >= stop:
            return o, STOP
        if has_t and o <= target:
            return o, TARGET
        hit_s, hit_t = has_s and h >= stop, has_t and l <= target
    if hit_s and hit_t:
        high_first = (int(h) - int(o) < int(o) - int(l)) if ticked else (h - o) < (o - l)
        if side > 0:
            return (target, TARGET) if high_first else (stop, STOP)
        return (stop, STOP) if high_first else (target, TARGET)
    if hit_s:
        return stop, STOP
    if hit_t:
        return target, TARGET
    return None, 0.0


def old_gap(reason, side, o, level):
    """``orders._raw_price``'s gap rule for an exit at a level, as it was on main before LUC-138."""
    long = side < 0.0
    against = reason != TARGET
    gap = (o <= level if long else o >= level) if against else (o >= level if long else o <= level)
    return o if gap else level


class OneBracketScan(unittest.TestCase):
    """``tv_exit_fill`` is ``path_exit`` from the open, and ``res.costs()``'s gap rule uses it too: both give
    exactly the old results, on random bars that include a high below the low, an open outside the bar, NaN,
    infinite and equal levels, and tick counts."""

    def test_tv_exit_fill_is_the_old_rule(self):
        rng = np.random.default_rng(138)
        inverted = 0
        for _ in range(200_000):
            ticked = rng.random() < 0.3
            pick = (lambda: float(rng.integers(90, 111))) if ticked else (lambda: float(rng.choice(
                [rng.uniform(90, 110), 100.0, 99.5, 100.5])))
            o, a, b = pick(), pick(), pick()
            h, l = (max(a, b), min(a, b)) if rng.random() < 0.7 else (a, b)  # inverted bars now and then
            inverted += h < l
            levels = [pick() for _ in range(2)] + [nan, math.inf, -math.inf, o, h, l]
            stop_, target = (levels[int(rng.integers(len(levels)))] for _ in range(2))
            side = 1.0 if rng.random() < 0.5 else -1.0
            want = old_tv_exit_fill(side, o, h, l, stop_, target, ticked)
            self.assertEqual(engine_py.tv_exit_fill(side, o, h, l, stop_, target, ticked), want,
                             (side, o, h, l, stop_, target, ticked))
        self.assertGreater(inverted, 20_000)

    def test_the_close_after_an_intrabar_fill(self):
        """A buy filled at 103.75 on the way up from the low (101.25 / 100.00 / 104.25 / 100.00): the close comes
        back down through a stop at 102.75, though the bar's low came before the fill (§3.4: the path ends at the
        close)."""
        path = engine_py.tv_path(101.25, 104.25, 100.0, 100.0)
        self.assertEqual(path, (101.25, 100.0, 104.25, 100.0))
        self.assertEqual(engine_py.path_exit(1.0, path, 1, 103.75, 102.75, 107.25, 2), (102.75, STOP))
        self.assertEqual(engine_py.path_exit(1.0, path, 1, 103.75, 99.0, 107.25, 2), (None, 0.0))

    def test_the_inverted_bar_of_the_review(self):
        """A long with a stop at 98 and a target at 100.5 on a bar 99 / 96 / 100 (its high below its low): held,
        as on main."""
        self.assertEqual(engine_py.tv_exit_fill(1.0, 99.0, 96.0, 100.0, 98.0, 100.5), (None, 0.0))

    def test_the_costs_gap_rule(self):
        """``_raw_price`` for an exit at a level reached at or past the open; an infinite level is left out: no
        fill happens at one (``tv_exit_fill`` ignores it)."""
        from weir.orders import _raw_price
        rng = np.random.default_rng(139)
        for _ in range(50_000):
            reason = [STOP, TARGET, engine_py.LIQUIDATION][int(rng.integers(3))]
            o = float(rng.choice([rng.uniform(90, 110), 100.0]))
            level = float(rng.choice([rng.uniform(90, 110), 100.0, o, nan]))
            side = 1.0 if rng.random() < 0.5 else -1.0
            lv = [nan] * 5
            lv[{STOP: 0, TARGET: 1, engine_py.LIQUIDATION: 4}[reason]] = level
            got = _raw_price(0, reason, side, o, o, lv)
            want = nan if level != level else old_gap(reason, side, o, level)
            self.assertTrue(_same(got, want), (reason, side, o, level, got, want))


class Checks(unittest.TestCase):
    def codes(self, fn, **kw):
        with self.assertRaises(WeirError) as e:
            Strategy(fn, "x", **kw)
        return e.exception.codes

    def test_w0232(self):
        def fb(v):
            def f(open: Price, high: Price, low: Price, close: Price) -> Orders:
                return Orders(entry=1.0, stop=from_entry(-0.01), exits_on_fill_bar=v)
            return f

        def neg(d):
            def f(open: Price, high: Price, low: Price, close: Price) -> Orders:
                return Orders(entry=1.0, stop=trail(d))
            return f

        def be(**kw):
            def f(open: Price, high: Price, low: Price, close: Price) -> Orders:
                return Orders(entry=1.0, target=from_entry(0.05), breakeven=Breakeven(from_entry(0.01), **kw))
            return f
        for fn in (fb(1), fb("yes"), neg(-1.0), neg(from_entry(-0.01)), be(moves="limit"),
                   be(moves="target", offset=0.5)):
            with self.subTest(fn=fn):
                self.assertEqual(self.codes(fn), ["W0232"])
        for fn in (fb(True), fb(False), neg(0.0), neg(from_entry(0.01)), be(), be(moves="target", offset=0.0)):
            Strategy(fn, "ok")
        self.assertIn("exits_on_fill_bar", weir.explain_error("W0232"))

    def test_w0405(self):
        def trail_target(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0, target=trail(1.0))

        def risk_activate(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0, stop=trail(1.0, activate=from_entry(0.01)))

        def reverse_fb(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
            return Orders(entry=1.0, stop=from_entry(-0.01), when_in_position="reverse", exits_on_fill_bar=True)
        self.assertEqual(self.codes(trail_target), ["W0405"])
        self.assertEqual(self.codes(risk_activate, size=risk(100.0)), ["W0405"])
        self.assertEqual(self.codes(reverse_fb, capacity=Capacity(0.5)), ["W0405"])
        base = [1.0, 0.0, 1.0, 1.0, 10_000.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        with self.assertRaisesRegex(ValueError, "fill-bar brackets"):
            engine_py.Broker(base + [0, 0, 512 + 1, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])

    def test_ir_22(self):
        s, _ = hand([flat(100, 1.0, d=1.0)], stop=lambda lvl, d: trail(d, activate=from_entry(0.01)),
                    breakeven=Breakeven(from_entry(0.01), offset=from_entry(0.001)), exits_on_fill_bar=True)
        text = s.saved_ir()
        self.assertTrue(text.startswith("weir-ir 22\n"))
        self.assertIn(" 512 1.0 1.0 2.0 1.0 2.0\n", text)  # the flag word and the block's five params
        self.assertTrue(s.ir.to_text().startswith("weir-ir 22\n"))
        self.assertIn("output 15 best_price Price", text)
        self.assertIn("output 16 stop_floor Price", text)
        if "rust" in ENGINES:
            from weir import engine_rust
            with self.assertRaisesRegex(Exception, "needs IR 22"):
                engine_rust.RustProgram(s.ir, text.replace("weir-ir 22\n", "weir-ir 21\n"))

    def test_with_event_inputs(self):
        """An event strategy (design 0023) with trade management saves as IR 22, with its event lines, and runs on
        both engines alike."""
        from weir import Events, Time

        def rules(t: Time, open: Price, high: Price, low: Price, close: Price,
                  ev: Events(v=Ratio, bar="1h")) -> Orders:
            return Orders(entry=ev.v > 0.0, stop=trail(from_entry(0.01)), breakeven=Breakeven(from_entry(0.005)),
                          exits_on_fill_bar=True)
        s = Strategy(rules, "ev22", size=units(1))
        text = s.saved_ir()
        self.assertTrue(text.startswith("weir-ir 22\n"), text[:12])
        self.assertIn("\nevent 0 ev scope instrument", text)
        n, t0, hour = 60, 1_704_067_200_000_000.0, 3_600_000_000.0
        t = t0 + hour * np.arange(n)
        ev = pd.DataFrame({"known_at": t0 + hour * np.arange(0, n, 4) + 7.0,
                           "v": np.sin(np.arange(0, n, 4, dtype=float) * 0.7)})
        c = 100.0 + np.cumsum(np.random.default_rng(22).normal(0, 1, n))
        bars = pd.DataFrame({"t": t, "open": c, "high": c + 1.5, "low": c - 1.5, "close": c + 0.2})
        res = [quiet(s.backtest, bars, ev=ev, engine=e) for e in ENGINES]
        self.assertTrue(all(same(r.bars.to_numpy(dtype=float), res[0].bars.to_numpy(dtype=float)) for r in res))
        self.assertGreater(len(res[0].trades), 0)

    def test_only_brokers_with_the_bit_have_its_columns(self):
        _, r = hand([flat(100, 1.0)], stop=from_entry(-0.01), exits_on_fill_bar=True)
        self.assertEqual(list(r.bars.columns[len(engine_py.BROKER_OUTPUTS):][:2]), ["best_price", "stop_floor"])
        _, r = hand([flat(100, 1.0)], stop=from_entry(-0.01))
        self.assertNotIn("best_price", r.bars.columns)
        _, r = hand([flat(100, 1.0)], stop=from_entry(-0.01), exits_on_fill_bar=False)
        self.assertFalse(r.strategy.saved_ir().startswith("weir-ir 22\n"))


class Costs_(unittest.TestCase):
    """``res.costs()`` of fill-bar exits: from the bars with percent costs; refused, naming why, for capacity
    without them (the level's price before costs isn't in the bars)."""

    def test_percent_costs(self):
        _, r = hand([flat(9.95, 1.0, 10.0, 9.90), [9.95, 10.05, 9.80, 9.90, 0, nan, 9.90, nan]], entry_type="stop",
                    stop=lambda lvl, d: lvl, exits_on_fill_bar=True, costs=Costs(slippage_pct=0.1))
        c = r.costs()
        self.assertEqual(len(c), 1)
        self.assertAlmostEqual(float(c["slippage"].iat[0]), 100 * (10.0 + 9.90) * 0.001, places=9)

    def test_capacity_without_percent_costs(self):
        def rules(open: Price, high: Price, low: Price, close: Price, volume: Volume, sig: Ratio, stp: Price,
                  lvl: Price) -> Orders:
            return Orders(entry=sig, entry_type=stop(stp), stop=lvl, exits_on_fill_bar=True)
        s = Strategy(rules, "cap", size=units(100), capacity=Capacity(None, impact=0.01))
        df = pd.DataFrame([[9.95] * 4 + [1000.0, 1.0, 10.0, 9.90], [9.95, 10.05, 9.80, 9.90, 1000.0, 0, nan, 9.90]],
                          columns=["open", "high", "low", "close", "volume", "sig", "stp", "lvl"])
        r = quiet(s.backtest, df, engine="python")
        self.assertEqual(r.bars["exit_reason"].iat[1], STOP)
        with self.assertRaisesRegex(ValueError, "exits_on_fill_bar"):
            r.costs()
        self.assertIn("percent costs", FILL_BAR_COSTS)


class SnapshotState(unittest.TestCase):
    def broker(self, trail_flag):
        p = [0.0, 0.0, 100.0, 1.0, 10_000.0] + [0.0] * 4 + [2.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        return engine_py.Broker(p + [0, 0, 512, 0.0, trail_flag, 0.0, 1.0, 0.0])

    def test_a_trail_on_a_broker_without_one_is_refused(self):
        from weir.snapshot import CorruptSnapshotError, Reader, Writer
        for trail_flag, bad in ((1.0, False), (0.0, True)):
            b = self.broker(trail_flag)
            b.trail_on = True
            w = Writer()
            b.save(w)
            fresh = self.broker(trail_flag)
            with self.subTest(trail=trail_flag):
                if bad:
                    with self.assertRaises(CorruptSnapshotError):
                        fresh.load(Reader(bytes(w.out), 0))
                else:
                    fresh.load(Reader(bytes(w.out), 0))
                    self.assertTrue(fresh.trail_on)


class Compatibility(unittest.TestCase):
    def test_programs_without_trade_management_are_unchanged(self):
        """Every digest recorded on main before LUC-138 (``trade_management_compat.py``): IR versions, texts,
        fingerprints, outputs, trades and snapshots of programs without phase 2's options."""
        import calendar_fields_compat
        import trade_management_compat
        with open(os.path.join(HERE, "fixtures", "trade_management_compat.json")) as f:
            fixture = json.load(f)
        now = trade_management_compat.digests()
        self.assertEqual(sorted(set(fixture) - set(now)), [])
        for name, d in fixture.items():
            for key, value in d.items():
                if key.endswith("_rust") and weir.engine() != "rust":
                    continue
                with self.subTest(case=name, key=key):
                    if calendar_fields_compat.newly_saved(self, name, key, value, now[name]):
                        continue  # LUC-119: a strategy with calendar fields saves as IR 24
                    self.assertEqual(now[name].get(key), value)


# --- the corpus -----------------------------------------------------------------------------
class Corpus(unittest.TestCase):
    def test_the_corpus_is_not_vacuous(self):
        """§8: each rule fires often."""
        ev = corpus_events()
        for k, least in (("fb_stop", 40), ("fb_target", 20), ("passed", 5), ("intrabar_fb", 100),
                         ("high_first", 100), ("low_first", 100), ("held", 15), ("activated", 20), ("floors", 50),
                         ("binding", 20), ("pins", 10), ("nan_dist", 10), ("nan_in_trade", 10), ("trail_exit", 50)):
            with self.subTest(event=k):
                self.assertGreaterEqual(ev[k], least, ev)

    def test_the_reference(self):
        for sp, s, df, res in single_corpus():
            with self.subTest(seed=sp["seed"]):
                self.assertEqual(reference_failures(sp, res, df)[0], [])

    def test_invariants(self):
        for sp, s, df, res in single_corpus():
            with self.subTest(seed=sp["seed"]):
                self.assertEqual(invariant_failures(sp, res, df), [])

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
        blocks = {"two_exits": 0, "margin": 0, "capacity": 0, "percent": 0, "fill_bar_exit": 0, "liquidation": 0}
        for _, s, df, res in list(wide_corpus()) + list(panel_corpus()):
            b = res.bars
            blocks["two_exits"] += int(b["exit2_price"].notna().sum())
            blocks["margin"] += s.margin is not None
            blocks["capacity"] += s.capacity is not None
            blocks["percent"] += s.ir.percent_costs
            blocks["fill_bar_exit"] += int((b["entry_price"].notna() & b["exit_reason"].isin([STOP, TARGET])).sum())
            blocks["liquidation"] += int((b["exit_reason"] == engine_py.LIQUIDATION).sum())
        for k, v in blocks.items():
            with self.subTest(block=k):
                self.assertGreaterEqual(v, 5, blocks)


class Guarantees(unittest.TestCase):
    def test_batch_equals_live(self):
        cases = [(sp["seed"], s, df, res) for sp, s, df, res in single_corpus()[:12]] + list(wide_corpus())[:12]
        for seed, s, df, res in cases:
            for engine in ENGINES:
                _, _, live = quiet(live_bars, s, df, engine)
                with self.subTest(seed=seed, engine=engine):
                    self.assertTrue(same(live, matrix(res)))

    def test_live_panels_and_the_log(self):
        cases = [(seed, s, df) for seed, s, df, _ in panel_corpus()[:6]]
        for engine in ENGINES:
            self.assertEqual(quiet(check_live, cases, engine), [])

    def test_snapshots_split_mid_trade(self):
        """Split at random bars and in the middle of a trade (with a trail or floor in force)."""
        rng = np.random.default_rng(3)
        mid = 0
        cases = [(sp["seed"], s, df, res) for sp, s, df, res in single_corpus()[:16]] + list(wide_corpus())[:8]
        for seed, s, df, res in cases:
            b = res.bars
            held = np.flatnonzero(((b["position"] != 0) & b["best_price"].notna()).to_numpy())
            ks = {int(rng.integers(1, len(df)))}
            if len(held) and held[len(held) // 2] + 1 < len(df):
                ks.add(int(held[len(held) // 2]) + 1)
                mid += 1
            for k in ks:
                for engine in ENGINES:
                    live = s.live(engine=engine)
                    quiet(live.warmup, df.iloc[:k])
                    again = load_state(s, live.state_bytes(), engine=engine)
                    rest = quiet(again.warmup, df.iloc[k:])
                    with self.subTest(seed=seed, k=k, engine=engine):
                        self.assertTrue(same(matrix(rest), matrix(res)[k:]))
        self.assertGreater(mid, 15)

    def test_causality(self):
        rng = np.random.default_rng(4)
        cases = [(sp["seed"], s, df, res, sp["tick"]) for sp, s, df, res in single_corpus()[:16]]
        cases += [(seed, s, df, res, wide(seed)[1]) for seed, s, df, res in wide_corpus()[:8]]
        for seed, s, df, res, tick in cases:
            cut = int(rng.integers(0, len(df)))
            noisy = perturb(df, np.arange(len(df)) > cut, np.random.default_rng(seed), tick)
            for engine in ENGINES:
                with self.subTest(seed=seed, engine=engine):
                    self.assertTrue(same(matrix(quiet(s.backtest, noisy, engine=engine))[: cut + 1],
                                         matrix(res)[: cut + 1]))


class Goldens(unittest.TestCase):
    """``tests/golden/v22_trade_management*`` (IR 22) were written once from ``trade_management_golden_program``
    by the Python engine: its programs and data still match them. (``cargo test`` checks that Rust reproduces
    them, split by snapshots too, and that Rust's planted bugs are caught by them.)"""

    def lines(self, name):
        with open(os.path.join(HERE, "golden", name), encoding="utf-8") as f:
            return [ln for ln in f if not ln.startswith("#")]

    def strip(self, text):
        return [ln for ln in text.splitlines() if not ln.startswith(("#", "writer "))]

    def test_one_instrument(self):
        import trade_management_golden_program as g
        from test_margin_rust import _unhex
        s, cols = g.columns()
        with open(os.path.join(HERE, "golden", "v22_trade_management.weir-ir"), encoding="utf-8") as f:
            self.assertEqual(self.strip(f.read()), self.strip(s.saved_ir()))
        out = np.asarray(quiet(s._program(None).batch, cols))
        golden = self.lines("v22_trade_management.golden")
        self.assertEqual(len(golden), g.ROWS)
        for i, line in enumerate(golden):
            ins, outs = line.split("->")
            self.assertTrue(same(np.array([_unhex(v) for v in ins.split()]), np.array([c[i] for c in cols])), i)
            self.assertTrue(same(np.array([_unhex(v) for v in outs.split()]), out[:, i]), i)
        b = quiet(s.backtest, g.frame(), engine="python").bars
        self.assertGreaterEqual(int((b["entry_price"].notna() & b["exit_reason"].isin([STOP, TARGET])).sum()), 10)
        self.assertGreaterEqual(int((b["stop_floor"].notna() & b["stop_floor"].shift().isna()).sum()), 10)

    def test_panel(self):
        import trade_management_golden_program as g
        from test_margin_rust import _unhex
        s, grids, presence = g.panel_columns()
        with open(os.path.join(HERE, "golden", "v22_trade_management_panel.weir-ir"), encoding="utf-8") as f:
            self.assertEqual(self.strip(f.read()), self.strip(s.saved_ir()))
        cube = np.asarray(quiet(s._program(None).batch_panel, grids, presence))
        golden = self.lines("v22_trade_management_panel.panel-golden")
        self.assertEqual(golden[0].split(), ["lanes", str(g.LANES), "rows", str(presence.shape[0])])
        self.assertEqual(len(golden) - 1, int(presence.sum()))
        for line in golden[1:]:
            at, rest = line.split(":")
            r, lane = map(int, at.split())
            outs = rest.split("->")[1]
            self.assertTrue(same(np.array([_unhex(x) for x in outs.split()]), cube[:, r, lane]))
        res = quiet(s.backtest, g.panel_frame(), engine="python")
        self.assertGreaterEqual(int(res.bars["exit2_price"].notna().sum()), 3)
        self.assertGreaterEqual(int((res.bars["exit_reason"] == engine_py.LIQUIDATION).sum()), 10)


# --- planted bugs (§8), each caught, then reverted -------------------------------------------
def all_failures(n_single=20) -> dict:
    out = {"reference": [], "invariants": [], "hand": []}
    for seed in range(n_single):
        sp = draw(seed)
        s, df = build(sp), single_data(sp)
        try:
            res = quiet(s.backtest, df, engine="python")
            out["reference"] += reference_failures(sp, res, df)[0][:1]
            out["invariants"] += invariant_failures(sp, res, df)[:1]
        except Exception as e:  # a broken broker can break the readers: a catch too
            out["reference"].append(f"{type(e).__name__}: {e}")
    case = Hand()
    case.failureException = AssertionError
    for name in [n for n in dir(Hand) if n.startswith("test_")]:
        try:
            with mock.patch("test_trade_management.ENGINES", ["python"]):
                getattr(case, name)()
        except Exception as e:
            out["hand"].append(f"{name}: {str(e)[:160]}")
    return {k: v for k, v in out.items() if v}


B = engine_py.Broker
_orig = {n: getattr(B, n) for n in ("_trailed", "_fill_bar_exits", "_floored")}


class PlantedBugs(unittest.TestCase):
    def test_the_checks_pass_without_a_bug(self):
        self.assertEqual(all_failures(), {})

    def caught(self, patch, by):
        with patch:
            found = all_failures()
        self.assertTrue(found, "the bug went unnoticed")
        self.assertTrue(set(by) & set(found), f"caught only by {sorted(found)}")

    def test_the_path_started_at_the_open_for_an_intrabar_fill(self):
        def fill_bar_exits(self, path, seg, start, o, *rest):
            return _orig["_fill_bar_exits"](self, path, 0, o, o, *rest)
        self.caught(mock.patch.object(B, "_fill_bar_exits", fill_bar_exits), {"reference", "hand"})

    def test_the_near_extreme_chosen_the_wrong_way(self):
        def tv_path(o, h, l, c, ticked=False):
            return (o, l, h, c) if (h - o) < (o - l) else (o, h, l, c)
        self.caught(mock.patch.object(engine_py, "tv_path", tv_path), {"reference", "hand"})

    def test_a_trail_that_loosens(self):
        def trailed(self, side, d):
            if not self.trail_on:
                return self.stop
            level = self._trail_level(self.best, d, side, self.avg)
            return level if level == level else self.stop
        self.caught(mock.patch.object(B, "_trailed", trailed), {"reference", "invariants", "hand"})

    def test_the_floor_lost_on_a_later_stop_update(self):
        floor_level, step = B._floor_level, B.step

        def fired(self, off, side):
            self._fresh = True
            return floor_level(self, off, side)

        def stepped(self, args):
            self._fresh = False
            return step(self, args)

        def floored(self, side):
            return _orig["_floored"](self, side) if self._fresh else self.stop  # applied only on the close it fired
        with mock.patch.object(B, "_floor_level", fired), mock.patch.object(B, "step", stepped):
            self.caught(mock.patch.object(B, "_floored", floored), {"reference", "invariants", "hand"})

    def test_the_best_price_counting_the_bar_before_the_fill(self):
        def path_best(side, path, seg, start):
            return max(path) if side > 0 else min(path)
        self.caught(mock.patch.object(engine_py, "path_best", path_best), {"reference", "hand"})


if __name__ == "__main__":
    unittest.main()
