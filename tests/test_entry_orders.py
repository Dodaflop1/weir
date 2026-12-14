"""Design 0036, phase 1: stop and stop-limit entries, expiry and cancel (the entry-orders bit, IR 19).

- Compatibility: programs that don't use them keep their IR version, text,
  fingerprint, outputs, trades and snapshots (``entry_orders_compat.py``, a
  fixture written on main before LUC-131).
- An independent reference of §3.2–§3.3 (``reference``), written from the
  design alone with none of the broker's code: the resting entry's state
  machine (placement, rounding in exact arithmetic, the wrong-side rule,
  expiry, cancel, the fill table), given the position the broker held at each
  open. Compared with the broker on a random corpus biased to make every rule
  fire (asserted): stops filled at the open and at the level, stop-limits
  filled between their levels, gapped past their cap and filled at it, resting
  as limits and filled later, expiries, cancels, entries refused for a limit
  on the wrong side, limits that cross their stop only by rounding, NaN levels,
  bars without prices while an entry rests, entries waiting for a position to
  close, coarse tick grids, sleeves on panels with delistings.
- Rust == Python on every output, single and panel; batch == live (the Python
  and Rust streams, the live panel, ``backtest(live.log)``, the Assembler with
  late ticks, the independent row schedule); causality; snapshots split at
  random bars and while an entry rests; the replay of the live intents
  through a matcher written from §3.2 alone.
- §3's hand cases, the compile-time checks (W0232, W0405), the runtime count
  (W0955), the intents, IR 19, and the planted bugs of §8 that phase 1 can
  hold, each caught, then reverted (Rust's are in ``engine/src/broker.rs``).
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
from test_live_panel import LATE, check_assembler, check_live  # noqa: E402
from test_margin import F, live_rows, matrix, on_grid, quiet  # noqa: E402
from test_panel_strategies import row_schedule  # noqa: E402
from entry_orders_golden_program import _prices  # noqa: E402
import weir  # noqa: E402
from weir import (Bool, Capacity, Costs, Margin, Orders, Price, Ratio, Volume, WeirError, WeirWarning,  # noqa: E402
                  engine_py, from_entry, lag, limit, load_state, panel, percent_of_equity, stop, stop_limit, units,
                  where)
from weir.orders import Strategy, delist_flags  # noqa: E402

N_SINGLE = int(os.environ.get("WEIR_ENTRY_ORDERS_SINGLE", "60"))
N_PANEL = int(os.environ.get("WEIR_ENTRY_ORDERS_PANEL", "16"))
ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]


# --- the corpus --------------------------------------------------------------------------------
def draw(seed, *, sleeves=None, capital=10_000.0):
    """A random strategy's settings, as plain data (the reference reads these, never the Strategy)."""
    rng = np.random.default_rng(seed)
    sp = {"seed": seed, "sleeves": sleeves, "capital": capital}
    sp["kind"] = ["stop", "stop_limit", "limit"][int(rng.choice(3, p=[0.45, 0.4, 0.15]))]
    sp["sides"] = ["long", "short", "both"][int(rng.integers(3))]
    sp["expire"] = [None, 1, 2, 5][int(rng.integers(4))]
    sp["cancel"] = rng.random() < 0.4
    sp["tick"] = [None, None, 0.25, 1.0][int(rng.integers(4))]  # a whole-unit grid makes ties and gaps common
    sp["slip"] = bool(rng.integers(2))
    sp["stop"] = float(rng.choice([-0.01, -0.03])) if rng.random() < 0.6 else None
    sp["target"] = float(rng.choice([0.01, 0.03])) if rng.random() < 0.5 else None
    sp["exit"] = rng.random() < 0.3
    sp["moc"] = rng.random() < 0.3
    sp["size"] = ["units", "percent"][int(rng.integers(2))]
    sp["block"] = [None, None, None, "capacity", "margin"][int(rng.integers(5))]  # another bit beside bit 7
    if sp["expire"] is None and not sp["cancel"] and sp["kind"] == "limit":
        sp["cancel"] = True  # a plain limit needs expire= or cancel= to be this design's
    return sp


def build(sp, *, name=None):
    """The Strategy for settings ``sp``."""
    tick = sp["tick"]
    P = Price if tick is None else Price(tick=tick)
    kind = sp["kind"]

    def rules(open: P, high: P, low: P, close: P, sig: Ratio, stp: Price, lim: Price, cxl: Bool, ex: Bool,
              flag: Bool) -> Orders:
        et = {"stop": lambda: stop(stp), "stop_limit": lambda: stop_limit(stp, lim), "limit": lambda: limit(lim)}
        kw = {}
        if sp["expire"] is not None:
            kw["expire"] = sp["expire"]
        if sp["cancel"]:
            kw["cancel"] = cxl
        if sp["stop"] is not None:
            kw["stop"] = from_entry(sp["stop"])
        if sp["target"] is not None:
            kw["target"] = from_entry(sp["target"])
        if sp["exit"]:
            kw["exit"] = ex
        if sp["moc"]:
            kw["exit_on_close"] = lag(flag, 1)
        return Orders(entry=sig, entry_type=et[kind](), **kw)

    fn = rules
    if sp["block"] == "capacity":
        def rules_v(open: P, high: P, low: P, close: P, volume: Volume, sig: Ratio, stp: Price, lim: Price,
                    cxl: Bool, ex: Bool, flag: Bool) -> Orders:
            return rules(open, high, low, close, sig, stp, lim, cxl, ex, flag)
        fn = rules_v
    size = units(100) if sp["size"] == "units" else percent_of_equity(80)
    costs = (Costs(commission_pct=0.04, slippage_ticks=int(sp["slip"])) if tick
             else Costs(commission_pct=0.04, slippage=0.01 * sp["slip"]))
    return Strategy(fn, name or f"e{sp['seed']}", size=size, costs=costs, capital=sp["capital"], sleeves=sp["sleeves"],
                    capacity=Capacity(None, impact=0.02) if sp["block"] == "capacity" else None,
                    margin=Margin(0.5, 0.2, 0.5) if sp["block"] == "margin" else None)


def columns(rng, T, sp, high, low):
    """Signals, the stop and limit levels, cancels, exits and market-on-close flags, and a volume. A stop sits
    just beyond this bar's extreme on the entry's side (a breakout of it), off any grid; the limit beyond the
    stop by a random distance: on the wrong side (W0955), equal before rounding (it may cross by rounding), near,
    or far. A limit order (``kind="limit"``) rests just inside the extreme. Now and then a level is NaN."""
    side = {"long": 1.0, "short": -1.0}.get(sp["sides"])
    sig = np.where(rng.random(T) < 0.45, side if side else rng.choice([1.0, -1.0], T), 0.0)
    buy = sig >= 0.0
    u = rng.choice([0.0, 0.0005, 0.002, 0.006], T) + rng.integers(0, 97, T) / 100_000.0
    stp = np.where(buy, high * (1.0 + u), low * (1.0 - u))
    v = rng.choice([-0.003, 0.0, 0.0005, 0.002, 0.01, 1.0], T, p=[0.07, 0.13, 0.15, 0.3, 0.25, 0.1])
    lim = np.where(buy, stp * (1.0 + v), stp * (1.0 - np.minimum(v, 0.9)))
    if sp["kind"] == "limit":
        lim = np.where(buy, low * (1.0 + u), high * (1.0 - u))
    stp[rng.random(T) < 0.03] = np.nan
    lim[rng.random(T) < 0.03] = np.nan
    return {"sig": sig, "stp": stp, "lim": lim, "cxl": (rng.random(T) < 0.1).astype(float),
            "ex": (rng.random(T) < 0.1).astype(float), "flag": (rng.random(T) < 0.15).astype(float),
            "volume": rng.integers(50, 5_000, T).astype(float)}


def single_data(sp, T=300):
    rng = np.random.default_rng(30_000 + sp["seed"])
    o, h, lo, c = _prices(rng, T, tick=sp["tick"])
    nan = rng.random(T) < 0.03
    for x in (o, h, lo, c):
        x[nan] = np.nan
    df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c},
                      index=pd.date_range("2024-01-01", periods=T, freq="1h"))
    df = df.assign(**columns(rng, T, sp, h, lo))
    return df if sp["block"] == "capacity" else df.drop(columns="volume")


def panel_data(sp):
    """A long panel of 2 to 6 instruments listing and delisting at random hours, with missing rows."""
    rng = np.random.default_rng(40_000 + sp["seed"])
    n, T = int(rng.integers(2, 7)), 160
    times = pd.date_range("2024-01-01", periods=T, freq="1h")
    parts = []
    for j in range(n):
        a = 0 if rng.random() < 0.5 else int(rng.integers(0, T // 2))
        b = T if rng.random() < 0.5 else int(rng.integers(a + 10, T + 1))
        o, h, lo, c = _prices(rng, b - a, tick=sp["tick"])
        nan = rng.random(b - a) < 0.02
        for x in (o, h, lo, c):
            x[nan] = np.nan
        df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c}).assign(**columns(rng, b - a, sp, h, lo))
        keep = rng.random(b - a) >= 0.08
        keep[0] = True
        df = df[keep]
        df.index = pd.MultiIndex.from_arrays([times[a:b][keep], [f"X{j}"] * int(keep.sum())], names=["t", "inst"])
        parts.append(df)
    out = pd.concat(parts).sort_index(level=0, kind="stable")
    return out if sp["block"] == "capacity" else out.drop(columns="volume")


@functools.lru_cache(maxsize=None)
def single_corpus():
    out = []
    for seed in range(N_SINGLE):
        sp = draw(seed)
        s, df = build(sp), single_data(sp)
        out.append((sp, s, df, quiet(s.backtest, df, engine="python")))
    return out


@functools.lru_cache(maxsize=None)
def panel_corpus():
    out = []
    for seed in range(500, 500 + N_PANEL):
        sp0 = draw(seed)
        df = panel_data(sp0)
        n = df.index.get_level_values(1).nunique()
        sp = dict(sp0, sleeves=n, capital=10_000.0 * n)
        s = build(sp)
        out.append((sp, s, df, quiet(s.backtest, df, engine="python")))
    return out


# --- the reference: §3.2-§3.3 from the design alone ---------------------------------------------
def _grid(x, tick, up):
    """A float level on the grid (0002 §4.4, exact), as a float price; unticked: the level itself."""
    if tick is None or x != x:
        return x
    return float(on_grid(F(x), F(tick), up))


def reference(sp, d, pos_before):
    """Per bar, what §3.2-§3.3 say the resting entry does: ``entry`` (the fill price before slippage, NaN for
    none), the order resting after the close (``side``, ``stop``, ``limit``, ``left``: the bars it may still
    fill on) and ``refused``; and a count of the events the corpus asserts. ``pos_before[t]`` is the position
    the broker held at bar t's open (an entry rests while it is not 0)."""
    tick, kind, expire = sp["tick"], sp["kind"], sp["expire"]
    o, h, lo, c = (d[k] for k in ("open", "high", "low", "close"))
    T = len(o)
    rows = []
    ev = dict.fromkeys(("stop_open", "stop_level", "between", "capped", "rest_limit", "limit_later", "expired",
                        "cancelled", "refused", "crossed", "nan_rest", "blocked"), 0)
    side, s_lvl, l_lvl, age, triggered = 0.0, math.nan, math.nan, 0, False
    for t in range(T):
        bar = {"entry": math.nan, "refused": 0.0}
        if any(x != x for x in (o[t], h[t], lo[t], c[t])):
            ev["nan_rest"] += side != 0.0
            bar.update(side=side, stop=s_lvl, limit=l_lvl, left=expire - age if (expire and side) else math.nan)
            rows.append(bar)
            continue
        # the open: a resting entry fills only while flat (§3.2's table; a sell mirrors a buy)
        if side and pos_before[t] != 0.0:
            ev["blocked"] += 1
        if side and pos_before[t] == 0.0:
            buy = side > 0
            gap_past = (lambda a, b: a > b) if buy else (lambda a, b: a < b)    # beyond, the way the order is reached
            reach = (lambda a, b: a >= b) if buy else (lambda a, b: a <= b)
            ext, back = (h[t], lo[t]) if buy else (lo[t], h[t])
            raw = math.nan
            if s_lvl == s_lvl and l_lvl == l_lvl and gap_past(o[t], l_lvl):     # a stop-limit gapped past its cap
                s_lvl, triggered = math.nan, True
                if reach(l_lvl, back):
                    raw = l_lvl
                    ev["capped"] += 1
                else:
                    ev["rest_limit"] += 1
            elif s_lvl == s_lvl:                                                # a stop, or an untriggered stop-limit
                if reach(o[t], s_lvl):
                    raw = o[t]
                    ev["between" if l_lvl == l_lvl else "stop_open"] += 1
                elif reach(ext, s_lvl):
                    raw = s_lvl
                    ev["stop_level"] += 1
            else:                                                               # a limit (or a triggered stop-limit)
                if reach(l_lvl, o[t]):
                    raw = o[t]
                elif reach(l_lvl, back):
                    raw = l_lvl
                if raw == raw and triggered:
                    ev["limit_later"] += 1
            if raw == raw:
                bar["entry"] = raw
                side, s_lvl, l_lvl, triggered = 0.0, math.nan, math.nan, False
        # the close: expiry, then cancel, then this close's request
        if side and expire:
            age += 1
            if age >= expire:
                side, s_lvl, l_lvl, triggered = 0.0, math.nan, math.nan, False
                ev["expired"] += 1
        if side and sp["cancel"] and d["cxl"][t] == d["cxl"][t] and d["cxl"][t] != 0.0:
            side, s_lvl, l_lvl, triggered = 0.0, math.nan, math.nan, False
            ev["cancelled"] += 1
        want = d["sig"][t]
        if want == want and want != 0.0:
            new = 1.0 if want > 0 else -1.0
            s_raw = d["stp"][t] if kind != "limit" else math.nan
            l_raw = d["lim"][t] if kind != "stop" else math.nan
            s_new = _grid(s_raw, tick, new > 0)               # a buy stop is reached by a rise: up
            l_new = _grid(l_raw, tick, new < 0)               # a buy limit by a fall: down
            ok = (kind == "limit" or s_raw == s_raw) and (kind == "stop" or l_raw == l_raw)
            if ok and kind == "stop_limit" and ((l_raw < s_raw) if new > 0 else (l_raw > s_raw)):
                bar["refused"] = 1.0
                ev["refused"] += 1
                ok = False
            if ok and kind == "stop_limit" and ((l_new < s_new) if new > 0 else (l_new > s_new)):
                l_new = s_new
                ev["crossed"] += 1
            if ok:
                side, s_lvl, l_lvl, age, triggered = new, s_new, l_new, 0, False
        bar.update(side=side, stop=s_lvl, limit=l_lvl, left=expire - age if (expire and side) else math.nan)
        rows.append(bar)
    return rows, ev


def _close(a, b):
    return (a != a and b != b) or a == b


def compare(sp, bars, rows, label="") -> list:
    """The broker's columns against the reference, bar by bar (the fill before slippage: the entry price minus
    the adverse move, without 0021's impact)."""
    out = []
    adv = (sp["tick"] if sp["slip"] else 0.0) if sp["tick"] else 0.01 * sp["slip"]
    ep, nxt = bars["entry_price"].to_numpy(), bars["next_entry"].to_numpy()
    es, el = bars["entry_stop"].to_numpy(), bars["entry_limit"].to_numpy()
    left, ref = bars["entry_bars_left"].to_numpy(), bars["stop_limit_refused"].to_numpy()
    q = bars["entry_qty"].to_numpy()
    for t, r in enumerate(rows):
        side = math.copysign(1.0, q[t]) if q[t] == q[t] and q[t] != 0 else 0.0
        raw = ep[t] - side * adv if ep[t] == ep[t] else math.nan
        if sp["block"] == "capacity" or sp["size"] == "percent":
            # impact moves the price, and a size can be NaN (no equity): only whether it filled, and where it rested
            got_fill, want_fill = ep[t] == ep[t], r["entry"] == r["entry"]
            if got_fill and not want_fill:
                out.append(f"{label} bar {t}: filled at {ep[t]}, the reference didn't")
                break
        elif not (_close(raw, r["entry"]) or abs(raw - r["entry"]) <= 1e-9 * abs(r["entry"])):
            out.append(f"{label} bar {t}: fill {raw} != {r['entry']}")
            break
        for what, got, want in (("side", nxt[t], r["side"]), ("stop", es[t], r["stop"]),
                                ("limit", el[t] if r["side"] else math.nan, r["limit"]), ("left", left[t], r["left"]),
                                ("refused", ref[t], r["refused"])):
            if not _close(got, want):
                out.append(f"{label} bar {t}: {what} {got} != {want}")
                return out
    return out


def pos_before(bars):
    """The position at each bar's open: the last close's (a bar without prices keeps it)."""
    pos = bars["position"].to_numpy()
    return np.r_[0.0, pos[:-1]]


def reference_failures(sp, res, df) -> tuple:
    """(failures, events) of the reference on one strategy's result, single or panel."""
    events: dict = {}
    if "inst" not in (df.index.names or []):
        d = {k: df[k].to_numpy() for k in df.columns}
        rows, ev = reference(sp, d, pos_before(res.bars))
        return compare(sp, res.bars, rows), ev
    out = []
    for name in res.instruments:
        one = res[name].bars
        part = df.iloc[res._rows[name]]
        rows, ev = reference(sp, {k: part[k].to_numpy() for k in part.columns}, pos_before(one))
        out += compare(sp, one, rows, name)
        for k, v in ev.items():
            events[k] = events.get(k, 0) + v
    return out, events


def corpus_events() -> dict:
    total: dict = {}
    for corpus in (single_corpus(), panel_corpus()):
        for sp, s, df, res in corpus:
            for k, v in reference_failures(sp, res, df)[1].items():
                total[k] = total.get(k, 0) + v
    return total


# --- §8's invariants, from the outputs alone ---------------------------------------------------
def invariant_failures(sp, res, df) -> list:
    """Every entry inside its bar's range or at the open; a buy stop never below its level, a sell stop never
    above (the level resting at the last close); a stop-limit never beyond its limit; no fill without a resting
    entry at the last close; ``entry_bars_left`` never above ``expire``."""
    out = []
    b = res.bars
    ep, q = b["entry_price"].to_numpy(), b["entry_qty"].to_numpy()
    es, el, nxt = b["entry_stop"].to_numpy(), b["entry_limit"].to_numpy(), b["next_entry"].to_numpy()
    o, h, lo = (df[k].to_numpy() for k in ("open", "high", "low"))
    adv = (sp["tick"] if sp["slip"] else 0.0) if sp["tick"] else 0.01 * sp["slip"]
    capped = sp["block"] == "capacity"
    for t in np.flatnonzero(~np.isnan(ep)):
        side = 1.0 if q[t] > 0 else -1.0
        prev = t - 1
        while prev >= 0 and np.isnan(o[prev]):
            prev -= 1
        if prev < 0 or nxt[prev] != side:
            out.append(f"bar {t}: a fill with no resting entry on its side")
            continue
        if capped:
            continue
        raw = ep[t] - side * adv
        if not (raw == o[t] or lo[t] <= raw <= h[t]):
            out.append(f"bar {t}: a fill outside the bar")
        s_, l_ = es[prev], el[prev]
        if s_ == s_ and l_ != l_ and (raw < s_ if side > 0 else raw > s_):
            out.append(f"bar {t}: a stop filled on the wrong side of its level")
        if l_ == l_ and (raw > l_ if side > 0 else raw < l_):
            out.append(f"bar {t}: filled beyond its limit")
    if sp["expire"] and np.nanmax(np.r_[0.0, b["entry_bars_left"].to_numpy()]) > sp["expire"]:
        out.append("bars left above expire")
    return out


# --- live, the replay -------------------------------------------------------------------------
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
    for col in ("sig", "stp", "lim", "cxl", "ex", "flag"):
        noisy.loc[rows, col] = rng.permutation(noisy.loc[rows, col].to_numpy())
    if tick:
        for col in ("open", "high", "low", "close"):
            noisy[col] = np.round(noisy[col] / tick) * tick
        noisy["high"] = noisy[["open", "high", "close"]].max(axis=1)
        noisy["low"] = noisy[["open", "low", "close"]].min(axis=1)
    return noisy


def replay_failures(sp, df, steps) -> list:
    """Each bar's entry fill from the previous step's intents, the position it reported and the bar's prices,
    by §3.2 alone: a resting ``stop`` (at the open on a gap through it, else at its price if the bar reaches
    it), ``stop_limit`` (an open beyond the limit fills at the limit if the bar comes back to it; else as the
    stop, the open being at most the limit) or ``limit`` while flat. It must match ``expected_fills``' entry."""
    out = []
    adv = (sp["tick"] if sp["slip"] else 0.0) if sp["tick"] else 0.01 * sp["slip"]
    prev = None
    for j, st in enumerate(steps):
        o, h, lo, c = (df[k].iat[j] for k in ("open", "high", "low", "close"))
        if np.isnan(o) or np.isnan(c):
            continue
        want = []
        if prev is not None and prev.values["position"] == 0.0:
            for it in prev.intents:
                if it["reason"] != "entry" or it["type"] == "market":
                    continue
                side = it["side"]
                up = side > 0
                beyond = (lambda a, b: a > b) if up else (lambda a, b: a < b)
                at_or = (lambda a, b: a >= b) if up else (lambda a, b: a <= b)
                ext, back = (h, lo) if up else (lo, h)
                raw = None
                if it["type"] == "stop_limit" and beyond(o, it["limit"]):
                    raw = it["limit"] if at_or(it["limit"], back) else None
                elif it["type"] in ("stop", "stop_limit"):
                    raw = o if at_or(o, it["price"]) else (it["price"] if at_or(ext, it["price"]) else None)
                elif it["type"] == "limit":
                    raw = o if at_or(it["price"], o) else (it["price"] if at_or(it["price"], back) else None)
                if raw is not None:
                    want.append(raw + side * adv)
        got = [f["price"] for f in st.expected_fills if f["kind"] == "entry"]
        if len(want) != len(got) or not all(abs(w - g) <= 1e-9 * max(1.0, abs(g)) for w, g in zip(want, got)):
            out.append(f"seed {sp['seed']} bar {j}: replay {want} != {got}")
            break
        prev = st
    return out


# --- hand cases ---------------------------------------------------------------------------------
def hand(rows, entry_type, *, tick=None, expire=None, cancel=False, side=1.0, slip=0.0, **kw):
    """A strategy over hand-written bars (o, h, l, c, sig, stp, lim, cxl) and its Python and Rust results."""
    P = Price if tick is None else Price(tick=tick)

    def rules(open: P, high: P, low: P, close: P, sig: Ratio, stp: Price, lim: Price, cxl: Bool) -> Orders:
        et = {"stop": stop(stp), "stop_limit": stop_limit(stp, lim), "limit": limit(lim)}[entry_type]
        extra = dict(kw)
        if expire is not None:
            extra["expire"] = expire
        if cancel:
            extra["cancel"] = cxl
        return Orders(entry=sig, entry_type=et, **extra)

    s = Strategy(rules, "hand", size=units(100), costs=Costs(slippage=slip) if tick is None else Costs())
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "sig", "stp", "lim", "cxl"], dtype=float)
    out = [quiet(s.backtest, df, engine=e).bars for e in ENGINES]
    for b in out[1:]:
        assert same(b.to_numpy(dtype=float), out[0].to_numpy(dtype=float)), "Rust != Python"
    return s, out[0]


nan = math.nan


class Hand(unittest.TestCase):
    """§3.2-§3.3's cases on both engines (``hand`` checks they agree)."""

    def test_a_buy_stop(self):
        flat = [10, 10, 10, 10, 0, nan, nan, 0]
        for bar, want in (([10.2, 10.5, 10.1, 10.3], 10.2), ([9.9, 10.1, 9.8, 10.0], 10.0), ([9.5, 9.9, 9.4, 9.8], nan)):
            _, b = hand([[10, 10, 10, 10, 1, 10.0, nan, 0], bar + [0, nan, nan, 0], flat], "stop")
            with self.subTest(bar=bar):
                self.assertTrue(same(b["entry_price"].iat[1], want))
                self.assertTrue(same(b["entry_stop"].iat[1], 10.0 if want != want else nan))

    def test_a_sell_stop(self):
        for bar, want in (([9.8, 9.9, 9.5, 9.6], 9.8), ([10.1, 10.2, 9.9, 10.0], 10.0), ([10.5, 10.6, 10.1, 10.2], nan)):
            _, b = hand([[10, 10, 10, 10, -1, 10.0, nan, 0], bar + [0, nan, nan, 0]], "stop")
            with self.subTest(bar=bar):
                self.assertTrue(same(b["entry_price"].iat[1], want))
                if want == want:
                    self.assertEqual(b["position"].iat[1], -100.0)

    def test_stop_limit_rows(self):
        """A buy stop-limit (10, 10.2): between them at the open, below the stop and reached, gapped past the cap
        and back to it, gapped past it and resting as a limit, not reached."""
        for bar, want, s_, l_ in (([10.1, 10.3, 10.0, 10.2], 10.1, nan, nan), ([9.9, 10.1, 9.8, 10.0], 10.0, nan, nan),
                                  ([10.4, 10.5, 10.15, 10.3], 10.2, nan, nan), ([10.4, 10.5, 10.3, 10.4], nan, nan, 10.2),
                                  ([9.5, 9.9, 9.4, 9.8], nan, 10.0, 10.2)):
            _, b = hand([[10, 10, 10, 10, 1, 10.0, 10.2, 0], bar + [0, nan, nan, 0]], "stop_limit")
            with self.subTest(bar=bar):
                self.assertTrue(same(b["entry_price"].iat[1], want))
                self.assertTrue(same(b["entry_stop"].iat[1], s_))
                self.assertTrue(same(b["entry_limit"].iat[1], l_))

    def test_a_stop_limit_gapped_past_its_cap_fills_two_bars_later(self):
        """§8: it rests as a limit at its cap; a bar opening below the stop fills it at the open (a stop-limit
        that forgot it triggered would have waited for the stop)."""
        _, b = hand([[10, 10, 10, 10, 1, 10.0, 10.2, 0], [10.5, 10.6, 10.4, 10.5, 0, nan, nan, 0],
                     [10.5, 10.7, 10.3, 10.6, 0, nan, nan, 0], [9.8, 9.9, 9.7, 9.8, 0, nan, nan, 0]], "stop_limit")
        self.assertEqual(list(b["entry_limit"].fillna(0))[:3], [10.2, 10.2, 10.2])
        self.assertTrue(np.isnan(b["entry_stop"].iat[1]))
        self.assertTrue(same(b["entry_price"].to_numpy(), np.array([nan, nan, nan, 9.8])))

    def test_slippage_and_the_sell_stop_limit(self):
        _, b = hand([[10, 10, 10, 10, -1, 10.0, 9.8, 0], [9.9, 10.0, 9.7, 9.8, 0, nan, nan, 0]], "stop_limit", slip=0.05)
        self.assertAlmostEqual(b["entry_price"].iat[1], 9.9 - 0.05)

    def test_rounding_on_a_cent_grid(self):
        """``stop_limit(10.005, 10.005)``: a stop of 10.01 and a limit of 10.00, so the limit is the rounded stop;
        a buy stop rounds up and a sell stop down; a limit on the wrong side before rounding places nothing."""
        _, b = hand([[10, 10, 10, 10, 1, 10.005, 10.005, 0], [10, 10, 10, 10, 1, 10.0, 9.99, 0]], "stop_limit",
                    tick=0.01)
        self.assertEqual((b["entry_stop"].iat[0], b["entry_limit"].iat[0]), (10.01, 10.01))
        self.assertEqual(b["stop_limit_refused"].tolist(), [0.0, 1.0])
        self.assertEqual(b["entry_stop"].iat[1], 10.01)  # the resting order stays
        _, b = hand([[10, 10, 10, 10, 1, 10.001, nan, 0], [10, 10, 10, 10, -1, 9.999, nan, 0]], "stop", tick=0.01)
        self.assertEqual(b["entry_stop"].tolist(), [10.01, 9.99])

    def test_infinite_levels(self):
        """An infinite stop level places nothing (it could never be reached); a stop-limit whose cap is infinite is
        a plain stop off a grid (0014's limit rule)."""
        _, b = hand([[10, 10, 10, 10, 1, math.inf, nan, 0], [12, 12, 12, 12, 0, nan, nan, 0]], "stop")
        self.assertEqual(b["next_entry"].tolist(), [0.0, 0.0])
        _, b = hand([[10, 10, 10, 10, -1, -math.inf, nan, 0]], "stop")
        self.assertEqual(b["next_entry"].iat[0], 0.0)
        _, b = hand([[10, 10, 10, 10, 1, 10.5, math.inf, 0], [11, 11.5, 10.9, 11.2, 0, nan, nan, 0]], "stop_limit")
        self.assertEqual(b["entry_price"].iat[1], 11.0)
        # an infinite stop on a stop-limit is a NaN one: nothing placed and no W0955 count, on or off a grid
        for tick in (None, 0.25):
            for side, level in ((1, math.inf), (-1, -math.inf), (1, -math.inf), (-1, math.inf), (1, nan)):
                with self.subTest(tick=tick, side=side, level=level):
                    _, b = hand([[10, 10, 10, 10, side, level, 10.5, 0]], "stop_limit", tick=tick)
                    self.assertEqual((b["next_entry"].iat[0], b["stop_limit_refused"].iat[0]), (0.0, 0.0))

    def test_expiry_counts_bars_with_prices(self):
        """``expire=2``: two chances to fill, a bar without prices isn't one; cancelled at the second's close."""
        _, b = hand([[10, 10, 10, 10, 1, 11.0, nan, 0], [nan] * 4 + [0, nan, nan, 0], [10, 10, 10, 10, 0, nan, nan, 0],
                     [10, 10, 10, 10, 0, nan, nan, 0], [12, 12, 12, 12, 0, nan, nan, 0]], "stop", expire=2)
        self.assertTrue(same(b["entry_bars_left"].to_numpy(), np.array([2.0, 2.0, 1.0, nan, nan])))
        self.assertTrue(np.isnan(b["entry_price"].iat[4]))  # it would have gapped through, but it expired

    def test_expire_1_placed_in_a_position_never_fills(self):
        """§3.3: a resting entry fills only from the bar after the position closes, so ``expire=1`` placed while
        in a position expires at the next close."""
        _, b = hand([[10, 10, 10, 10, 1, 9.0, nan, 0], [10, 10, 10, 10, 1, 9.0, nan, 0],
                     [10, 10, 10, 10, 0, nan, nan, 0]], "stop", expire=1)
        self.assertEqual(b["position"].tolist(), [0.0, 100.0, 100.0])
        self.assertEqual(b["entry_stop"].iat[1], 9.0)
        self.assertTrue(np.isnan(b["entry_stop"].iat[2]))

    def test_cancel_then_a_new_request(self):
        _, b = hand([[10, 10, 10, 10, 1, 11.0, nan, 0], [10, 10, 10, 10, 0, nan, nan, 1],
                     [10, 10, 10, 10, -1, 9.0, nan, 1]], "stop", cancel=True)
        self.assertTrue(same(b["entry_stop"].to_numpy(), np.array([11.0, nan, 9.0])))
        self.assertEqual(b["next_entry"].tolist(), [1.0, 0.0, -1.0])

    def test_a_new_request_replaces_and_resets_the_age(self):
        _, b = hand([[10, 10, 10, 10, 1, 11.0, nan, 0], [10, 10, 10, 10, 1, 11.5, nan, 0],
                     [10, 10, 10, 10, 0, nan, nan, 0]], "stop", expire=3)
        self.assertEqual(b["entry_bars_left"].tolist(), [3.0, 3.0, 2.0])
        self.assertEqual(b["entry_stop"].tolist(), [11.0, 11.5, 11.5])

    def test_a_limit_with_expiry(self):
        _, b = hand([[10, 10, 10, 10, 1, nan, 9.0, 0], [10, 10, 9.5, 10, 0, nan, nan, 0],
                     [10, 10, 8.5, 10, 0, nan, nan, 0]], "limit", expire=1)
        self.assertTrue(np.isnan(b["entry_price"]).all())

    def test_brackets_from_the_stop_fill(self):
        """The brackets are relative to the fill (here the stop's level) and act from the next bar (0014)."""
        _, b = hand([[10, 10, 10, 10, 1, 10.0, nan, 0], [9.9, 10.1, 9.0, 9.5, 0, nan, nan, 0],
                     [9.5, 9.6, 9.0, 9.2, 0, nan, nan, 0]], "stop", stop=from_entry(-0.05), frozen=True)
        self.assertEqual(b["entry_price"].iat[1], 10.0)
        self.assertEqual(b["position"].iat[1], 100.0)  # the low of 9.0 on its fill bar doesn't stop it
        self.assertEqual((b["exit_price"].iat[2], b["exit_reason"].iat[2]), (9.5, engine_py.STOP))

    def test_intents(self):
        s, _ = hand([[10, 10, 10, 10, 1, 10.5, 10.6, 0]], "stop_limit", expire=4)
        live = s.live(engine="python")
        step = live.update(open=10.0, high=10.0, low=10.0, close=10.0, sig=1.0, stp=10.5, lim=10.6, cxl=0.0)
        self.assertEqual(step.intents, [{"type": "stop_limit", "side": 1, "price": 10.5, "limit": 10.6,
                                         "expires_after": 4, "reason": "entry"}])
        step = live.update(open=10.7, high=10.8, low=10.65, close=10.7, sig=0.0, stp=nan, lim=nan, cxl=0.0)
        self.assertEqual(step.intents, [{"type": "limit", "side": 1, "price": 10.6, "expires_after": 3,
                                         "reason": "entry"}])
        s, _ = hand([[10, 10, 10, 10, -1, 9.5, nan, 0]], "stop")
        step = s.live(engine="python").update(open=10.0, high=10.0, low=10.0, close=10.0, sig=-1.0, stp=9.5, lim=nan,
                                              cxl=0.0)
        self.assertEqual(step.intents, [{"type": "stop", "side": -1, "price": 9.5, "reason": "entry"}])

    def test_the_example_of_section_4_1_compiles(self):
        """§4.1's bull flag, with the fields phase 1 has: a buy stop at this candle's high, good for one bar."""
        def bull_flag(open: Price, high: Price, low: Price, close: Price) -> Orders:
            setup = (close > lag(high, 1)) & (close > open)
            return Orders(entry=where(setup, 1.0, 0.0), entry_type=stop(high), expire=1,
                          stop=lag(low, 1), target=high * 1.05, frozen=True)
        s = Strategy(bull_flag, "bull_flag", size=units(100))
        self.assertTrue(s.saved_ir().startswith("weir-ir 19\n"))


class Checks(unittest.TestCase):
    def codes(self, fn, **kw):
        with self.assertRaises(WeirError) as e:
            Strategy(fn, "x", **kw)
        return e.exception.codes

    def test_w0232(self):
        def bad_expire(n):
            def f(open: Price, high: Price, low: Price, close: Price) -> Orders:
                return Orders(entry=1.0, entry_type=stop(high), expire=n)
            return f
        for n in (0, -1, 65_537, 1.5, True, "2"):
            with self.subTest(n=n):
                self.assertEqual(self.codes(bad_expire(n)), ["W0232"])
        for n in (1, 65_536, 3.0):
            Strategy(bad_expire(n), "ok")

        def market_expire(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0, expire=2)

        def market_cancel(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0, cancel=close > open)

        def wrong_side(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0, entry_type=stop_limit(10.0, 9.0))

        def right_side_sell(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=-1.0, entry_type=stop_limit(10.0, 9.0))
        for fn in (market_expire, market_cancel, wrong_side):
            with self.subTest(fn=fn.__name__):
                self.assertEqual(self.codes(fn), ["W0232"])
        Strategy(right_side_sell, "ok")
        self.assertIn("expire", weir.explain_error("W0232"))

    def test_w0405_reversing_stops_and_types(self):
        def rev(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0, entry_type=stop(high), when_in_position="reverse")
        with self.assertRaises(WeirError) as e:
            Strategy(rev, "x")
        self.assertIn("a reversing stop entry is not supported", str(e.exception))

        def not_a_price(open: Price, high: Price, low: Price, close: Price, r: Ratio) -> Orders:
            return Orders(entry=1.0, entry_type=stop(r))

        def a_bool_cancel(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0, entry_type=stop(high), cancel=close)
        self.assertEqual(self.codes(not_a_price), ["W0405"])
        self.assertEqual(self.codes(a_bool_cancel), ["W0405"])
        with self.assertRaisesRegex(ValueError, "reversing stop entry"):
            engine_py.Broker([1.0] + [0.0] * 16 + [128, 1.0, 0.0])

    def test_w0955(self):
        rows = [[10, 10, 10, 10, 1, 10.0, 9.0, 0], [10, 10, 10, 10, 1, 10.0, 9.5, 0]]
        s, _ = hand(rows, "stop_limit")
        df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "sig", "stp", "lim", "cxl"], dtype=float)
        for engine in ENGINES:
            with self.assertWarnsRegex(WeirWarning, "W0955.*2 stop-limit request"):
                s.backtest(df, engine=engine)
        self.assertIn("wrong side", weir.explain_error("W0955"))

    def test_ir_19(self):
        s, _ = hand([[10, 10, 10, 10, 1, 10.0, nan, 0]], "stop", expire=1)
        text = s.saved_ir()
        self.assertTrue(text.startswith("weir-ir 19\n"))
        self.assertIn(" 128 1.0 1.0\n", text)  # the flag word, the stop type and expire
        self.assertTrue(s.ir.to_text().startswith("weir-ir 19\n"))
        self.assertIn("output 15 entry_stop Price", text)
        # a limit with only cancel= is this design's too
        s, _ = hand([[10, 10, 10, 10, 1, nan, 9.0, 0]], "limit", cancel=True)
        self.assertIn(" 128 0.0 0.0\n", s.saved_ir())
        # an older engine (or file) can't have bit 7
        if "rust" in ENGINES:
            from weir import engine_rust
            with self.assertRaisesRegex(Exception, "needs IR 19"):
                engine_rust.RustProgram(s.ir, text.replace("weir-ir 19\n", "weir-ir 16\n"))

    def test_bars_have_one_schema(self):
        _, b = hand([[10, 10, 10, 10, 1, 10.0, nan, 0]], "stop", expire=2)
        self.assertEqual(list(b.columns[:34]), list(engine_py.BROKER_OUTPUTS))

        def market(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0)
        df = pd.DataFrame({"open": [10.0], "high": [10.0], "low": [10.0], "close": [10.0]})
        r = Strategy(market, "m").backtest(df)
        self.assertTrue(np.isnan(r.bars[["entry_stop", "entry_bars_left"]].to_numpy()).all())
        self.assertEqual(r.bars["stop_limit_refused"].tolist(), [0.0])


class SnapshotState(unittest.TestCase):
    """The state a broker with entry orders saves, checked on load as Rust's ``Broker::load`` checks it: an age
    from 0 to ``expire``, a whole number, and no stop level on a broker without stops."""

    def broker(self, stop_type, expire):
        return engine_py.Broker([0.0, 0.0, 100.0, 1.0, 10_000.0] + [0.0] * 10 + [0, 0, 128, stop_type, expire])

    def roundtrip(self, b, age, trigger):
        from weir.snapshot import CorruptSnapshotError, Reader, Writer
        b.age, b.pend_trigger = age, trigger
        w = Writer()
        b.save(w)
        fresh = self.broker(b.stop_type, b.expire)
        try:
            fresh.load(Reader(bytes(w.out), 0))
        except CorruptSnapshotError as e:
            return str(e)
        return None

    def test_good_state_loads(self):
        self.assertIsNone(self.roundtrip(self.broker(1.0, 4.0), 4.0, 10.0))
        self.assertIsNone(self.roundtrip(self.broker(0.0, 0.0), 0.0, nan))

    def test_bad_state_is_refused(self):
        for stop_type, expire, age, trigger in ((1.0, 4.0, 5.0, 10.0), (1.0, 4.0, -1.0, 10.0), (1.0, 4.0, 1.5, 10.0),
                                                (1.0, 0.0, 1.0, 10.0), (1.0, 4.0, nan, 10.0), (0.0, 3.0, 1.0, 10.0)):
            with self.subTest(stop_type=stop_type, expire=expire, age=age, trigger=trigger):
                self.assertIsNotNone(self.roundtrip(self.broker(stop_type, expire), age, trigger))


class Compatibility(unittest.TestCase):
    def test_programs_without_entry_orders_are_unchanged(self):
        """Every digest recorded on main before LUC-131 (``entry_orders_compat.py``): IR versions, texts,
        fingerprints, outputs, trades and snapshots of programs without stop entries, expiry or cancel."""
        import calendar_fields_compat
        import entry_orders_compat
        with open(os.path.join(HERE, "fixtures", "entry_orders_compat.json")) as f:
            fixture = json.load(f)
        now = entry_orders_compat.digests()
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
        for k, least in (("stop_open", 20), ("stop_level", 100), ("between", 10), ("capped", 10), ("rest_limit", 20),
                         ("limit_later", 5), ("expired", 100), ("cancelled", 50), ("refused", 50), ("crossed", 10),
                         ("nan_rest", 20), ("blocked", 100)):
            with self.subTest(event=k):
                self.assertGreaterEqual(ev[k], least, ev)

    def test_the_reference(self):
        for sp, s, df, res in single_corpus() + panel_corpus():
            with self.subTest(seed=sp["seed"]):
                self.assertEqual(reference_failures(sp, res, df)[0], [])

    def test_invariants(self):
        for sp, s, df, res in single_corpus():
            with self.subTest(seed=sp["seed"]):
                self.assertEqual(invariant_failures(sp, res, df), [])

    def test_rust_equals_python(self):
        if "rust" not in ENGINES:
            self.skipTest("the Rust engine isn't built")
        for sp, s, df, res in single_corpus() + panel_corpus():
            with self.subTest(seed=sp["seed"]):
                other = quiet(s.backtest, df, engine="rust")
                self.assertTrue(same(other.bars.to_numpy(dtype=float), res.bars.to_numpy(dtype=float)))


class Guarantees(unittest.TestCase):
    def test_batch_equals_live(self):
        for sp, s, df, res in single_corpus()[:16]:
            for engine in ENGINES:
                _, _, live = quiet(live_bars, s, df, engine)
                with self.subTest(seed=sp["seed"], engine=engine):
                    self.assertTrue(same(live, matrix(res)))

    def test_live_panels_and_the_log(self):
        cases = [(sp["seed"], s, df) for sp, s, df, _ in panel_corpus()[:8]]
        for engine in ENGINES:
            self.assertEqual(quiet(check_live, cases, engine), [])

    def test_the_assembler_with_late_ticks(self):
        cases = [(sp["seed"], s, df) for sp, s, df, _ in panel_corpus()[:6]]
        self.assertEqual(quiet(check_assembler, cases, "python", **LATE), [])

    def test_the_row_schedule(self):
        checked = 0
        for sp, s, df, res in panel_corpus():
            if sp["tick"] is not None:  # the helper steps float prices only
                continue
            with self.subTest(seed=sp["seed"]):
                self.assertTrue(same(res.bars[list(s.output_names)].to_numpy().T, quiet(row_schedule, s, df)))
            checked += 1
        self.assertGreaterEqual(checked, 5)

    def test_snapshots_split_anywhere(self):
        """Split at random bars and at a bar where an entry rests (mid-age, or a triggered stop-limit)."""
        rng = np.random.default_rng(3)
        resting = 0
        for sp, s, df, res in single_corpus()[:20]:
            b = res.bars
            rest = np.flatnonzero((b["next_entry"] != 0).to_numpy())
            ks = {int(rng.integers(1, len(df)))}
            if len(rest) and rest[len(rest) // 2] + 1 < len(df):
                ks.add(int(rest[len(rest) // 2]) + 1)
                resting += 1
            for k in ks:
                for engine in ENGINES:
                    live = s.live(engine=engine)
                    quiet(live.warmup, df.iloc[:k])
                    again = load_state(s, live.state_bytes(), engine=engine)
                    rest_res = quiet(again.warmup, df.iloc[k:])
                    with self.subTest(seed=sp["seed"], k=k, engine=engine):
                        self.assertTrue(same(matrix(rest_res), matrix(res)[k:]))
        self.assertGreater(resting, 10)

    def test_causality(self):
        rng = np.random.default_rng(4)
        for sp, s, df, res in single_corpus()[:24]:
            cut = int(rng.integers(0, len(df)))
            noisy = perturb(df, np.arange(len(df)) > cut, np.random.default_rng(sp["seed"]), sp["tick"])
            for engine in ENGINES:
                with self.subTest(seed=sp["seed"], engine=engine):
                    self.assertTrue(same(matrix(quiet(s.backtest, noisy, engine=engine))[: cut + 1],
                                         matrix(res)[: cut + 1]))

    def test_the_replay(self):
        checked = 0
        for sp, s, df, res in single_corpus():
            if sp["block"] == "capacity":  # the matcher doesn't model 0021's impact
                continue
            _, steps, _ = quiet(live_bars, s, df, "python")
            with self.subTest(seed=sp["seed"]):
                self.assertEqual(replay_failures(sp, df, steps), [])
            checked += 1
        self.assertGreater(checked, 30)

    def test_sleeves_alone(self):
        """A sleeve with no delisting equals its instrument run alone."""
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


class Goldens(unittest.TestCase):
    """``tests/golden/v19_entry_orders*`` (IR 19) were written once from ``entry_orders_golden_program`` by the
    Python engine: its programs and data still match them. (``cargo test`` checks that Rust reproduces them, split
    by snapshots too, and that Rust's planted bugs are caught by them.)"""

    def lines(self, name):
        with open(os.path.join(HERE, "golden", name), encoding="utf-8") as f:
            return [ln for ln in f if not ln.startswith("#")]

    def strip(self, text):
        return [ln for ln in text.splitlines() if not ln.startswith(("#", "writer "))]

    def test_one_instrument(self):
        import entry_orders_golden_program as g
        from test_margin_rust import _unhex
        s, cols = g.columns()
        with open(os.path.join(HERE, "golden", "v19_entry_orders.weir-ir"), encoding="utf-8") as f:
            self.assertEqual(self.strip(f.read()), self.strip(s.saved_ir()))
        out = np.asarray(quiet(s._program(None).batch, cols))
        golden = self.lines("v19_entry_orders.golden")
        self.assertEqual(len(golden), g.ROWS)
        for i, line in enumerate(golden):
            ins, outs = line.split("->")
            self.assertTrue(same(np.array([_unhex(v) for v in ins.split()]), np.array([c[i] for c in cols])), i)
            self.assertTrue(same(np.array([_unhex(v) for v in outs.split()]), out[:, i]), i)
        b = quiet(s.backtest, g.frame(), engine="python").bars
        self.assertGreaterEqual(int((b["stop_limit_refused"] != 0).sum()), 5)
        self.assertGreaterEqual(int((b["entry_stop"].isna() & b["entry_limit"].notna()).sum()), 5)  # triggered
        self.assertGreaterEqual(int(b["entry_price"].notna().sum()), 20)

    def test_panel(self):
        import entry_orders_golden_program as g
        from test_margin_rust import _unhex
        s, grids, presence = g.panel_columns()
        with open(os.path.join(HERE, "golden", "v19_entry_orders_panel.weir-ir"), encoding="utf-8") as f:
            self.assertEqual(self.strip(f.read()), self.strip(s.saved_ir()))
        cube = np.asarray(quiet(s._program(None).batch_panel, grids, presence))
        golden = self.lines("v19_entry_orders_panel.panel-golden")
        self.assertEqual(golden[0].split(), ["lanes", str(g.LANES), "rows", str(presence.shape[0])])
        self.assertEqual(len(golden) - 1, int(presence.sum()))
        for line in golden[1:]:
            at, rest = line.split(":")
            r, lane = map(int, at.split())
            ins, outs = rest.split("->")
            self.assertTrue(same(np.array([_unhex(x) for x in ins.split()]), np.array([c[r, lane] for c in grids])))
            self.assertTrue(same(np.array([_unhex(x) for x in outs.split()]), cube[:, r, lane]))


# --- planted bugs (§8), each caught, then reverted -------------------------------------------
def all_failures(n_single=16, n_panel=3) -> dict:
    out = {"reference": [], "invariants": [], "hand": [], "replay": []}
    for seed in range(n_single):
        sp = draw(seed)
        s, df = build(sp), single_data(sp)
        try:
            res = quiet(s.backtest, df, engine="python")
            out["reference"] += reference_failures(sp, res, df)[0][:1]
            out["invariants"] += invariant_failures(sp, res, df)[:1]
            if sp["block"] != "capacity":
                _, steps, _ = quiet(live_bars, s, df, "python")
                out["replay"] += replay_failures(sp, df, steps)[:1]
        except Exception as e:  # a broken broker can break the readers: a catch too
            out["reference"].append(f"{type(e).__name__}: {e}")
    for seed in range(500, 500 + n_panel):
        sp0 = draw(seed)
        df = panel_data(sp0)
        sp = dict(sp0, sleeves=df.index.get_level_values(1).nunique(), capital=60_000.0)
        try:
            res = quiet(build(sp).backtest, df, engine="python")
            out["reference"] += reference_failures(sp, res, df)[0][:1]
        except Exception as e:
            out["reference"].append(f"{type(e).__name__}: {e}")
    case = Hand()
    case.failureException = AssertionError
    for name in [n for n in dir(Hand) if n.startswith("test_")]:
        try:
            with mock.patch("test_entry_orders.ENGINES", ["python"]):
                getattr(case, name)()
        except Exception as e:
            out["hand"].append(f"{name}: {str(e)[:160]}")
    return {k: v for k, v in out.items() if v}


B = engine_py.Broker
_orig = {n: getattr(B, n) for n in ("_rest_fill", "_place_rest", "step")}


class PlantedBugs(unittest.TestCase):
    def test_the_checks_pass_without_a_bug(self):
        self.assertEqual(all_failures(), {})

    def caught(self, patch, by):
        with patch:
            found = all_failures()
        self.assertTrue(found, "the bug went unnoticed")
        self.assertTrue(set(by) & set(found), f"caught only by {sorted(found)}")

    def test_a_buy_stop_rounded_down(self):
        def place_rest(self, side, limit_in, args, out, stop_in, target_in):
            _orig["_place_rest"](self, side, limit_in, args, out, stop_in, target_in)
            raw = args[self.blocks[engine_py.FLAG_ENTRY_ORDERS][1]]
            if self.tick and self.stop_type == 1.0 and self.pend == side and self.age == 0.0 and raw == raw:
                self.pend_trigger = engine_py.level_to_ticks(raw, *self.tick, side < 0)
        self.caught(mock.patch.object(B, "_place_rest", place_rest), {"hand", "reference"})

    def test_a_gap_filled_at_the_level(self):
        def rest_fill(self, o, h, l):
            level = self.pend_trigger
            raw = _orig["_rest_fill"](self, o, h, l)
            return level if raw == o and level == level and math.isnan(self.pend_limit) else raw
        self.caught(mock.patch.object(B, "_rest_fill", rest_fill), {"hand", "reference", "replay"})

    def test_a_stop_limit_filled_above_its_cap(self):
        def rest_fill(self, o, h, l):
            if self.pend > 0 and self.pend_trigger == self.pend_trigger and o > self.pend_limit:
                return o
            return _orig["_rest_fill"](self, o, h, l)
        self.caught(mock.patch.object(B, "_rest_fill", rest_fill), {"hand", "reference", "invariants"})

    def test_a_stop_limit_forgetting_it_triggered(self):
        def rest_fill(self, o, h, l):
            trigger = self.pend_trigger
            raw = _orig["_rest_fill"](self, o, h, l)
            if math.isnan(raw):
                self.pend_trigger = trigger
            return raw
        self.caught(mock.patch.object(B, "_rest_fill", rest_fill), {"hand", "reference"})

    def test_expiry_counted_on_bars_without_prices(self):
        def step(self, args):
            if self.expire and self._rests() and any(math.isnan(x) for x in args[:4]) and self.age + 1 < self.expire:
                self.age += 1.0
            return _orig["step"](self, args)
        self.caught(mock.patch.object(B, "step", step), {"hand", "reference"})

    def test_expiry_off_by_one(self):
        def step(self, args):
            if self.expire and self._rests() and not any(math.isnan(x) for x in args[:4]):
                self.age += 1.0  # one bar early: the order is cancelled when it reaches expire - 1
            return _orig["step"](self, args)
        self.caught(mock.patch.object(B, "step", step), {"hand", "reference"})


if __name__ == "__main__":
    unittest.main()
