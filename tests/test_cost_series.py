"""Design 0039, phase 2: slippage and spread as series and timetables (the cost-series bit, IR 23).

- Compatibility: programs that don't use them, percent costs included, keep
  their IR version, text, fingerprint, outputs, trades, snapshots and
  walk-forward switch costs (``cost_series_compat.py``, a fixture written on
  main before LUC-139).
- An independent reference (``Ref``), written from the design alone: the latch
  (§3.3: a series read at each close with prices, held at its last valid value,
  warm-up before the first), ``max_age``, and timetables evaluated straight from
  the windows with ``zoneinfo`` at each bar's start (never through the compiled
  table), then §3.2's adverse move of every fill in exact arithmetic on a tick
  grid. Every fill of a random corpus (series laced with NaN, zeros, negatives,
  infinities and runs of invalid values; ticked and float series; timetables
  crossing midnight and DST changes in New York, London and Sydney; grids,
  capacity, margin, every entry type, two exit slots, market-on-close, a scale)
  is checked against it, the ``cost_*`` columns too, every market entry against
  the warm-up and ``max_age`` rules, and each rule is asserted to fire often.
- Rust == Python on every output, single and panel; batch == live (the Python
  and Rust streams, the live panel, ``backtest(live.log)``, the row schedule);
  causality, and a cost series changed at row t changes nothing at or before t;
  snapshots split at random bars, also while a value is held.
- Hand cases with exact values, the equalities of §8, ``res.costs()`` adding up
  (and from a continued live warmup), walk-forward's switch cost, the codes,
  the goldens, and planted bugs in the Python engine, each caught then reverted
  (Rust's are in ``engine/src/broker.rs``).
"""

import datetime as dt
import functools
import json
import math
import os
import sys
import unittest
import warnings
from fractions import Fraction
from unittest import mock
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

from test_guarantees import same  # noqa: E402
from test_live_panel import check_live  # noqa: E402
from test_margin import live_rows, matrix, quiet  # noqa: E402
from test_panel_strategies import row_schedule  # noqa: E402
from test_percent_costs import SLOTS, cost_ticks, fill_side, fills_of, perturb  # noqa: E402
from entry_orders_golden_program import _prices  # noqa: E402
import sweep_factories as SF  # noqa: E402
import weir  # noqa: E402
from weir import (Capacity, Costs, Margin, Orders, Price, Ratio, Volume, WeirError, WeirWarning, by_time,  # noqa: E402
                  engine_py, from_entry, lag, limit, load_state, percent_of_equity, portfolio, risk, stop, units,
                  Weights)
from weir.compiler import COST_SERIES_IR_VERSION  # noqa: E402
from weir.orders import COST_PARTS, Strategy  # noqa: E402

N_SINGLE = int(os.environ.get("WEIR_COST_SERIES_SINGLE", "48"))
N_PANEL = int(os.environ.get("WEIR_COST_SERIES_PANEL", "10"))
ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
FIELDS = ("slippage", "half_spread", "slippage_pct", "half_spread_pct")
DAY_US = 86_400_000_000
# (zone, a DST change to start near); UTC has none
ZONES = (("America/New_York", "2024-03-09 18:00"), ("America/New_York", "2024-11-02 20:00"),
         ("Europe/London", "2024-03-30 20:00"), ("Europe/London", "2024-10-26 21:00"),
         ("Australia/Sydney", "2024-04-06 10:00"), ("Australia/Sydney", "2024-10-05 10:00"), ("UTC", "2024-06-01"))


# --- the corpus --------------------------------------------------------------------------------
def draw_windows(rng, pct):
    """1 to 3 non-overlapping windows on a 15-minute grid (one may cross midnight), some limited to weekdays."""
    n = int(rng.integers(1, 4))
    starts = sorted(rng.choice(np.arange(0, 96), size=n, replace=False).tolist())
    out = []
    for i, a in enumerate(starts):
        room = (starts[i + 1] - a) if i + 1 < n else (96 - a + (starts[0] if rng.random() < 0.4 else 0))
        length = int(rng.integers(1, max(2, min(room, 24) + 1)))
        b = (a + length) % 96
        v = float(rng.choice([0.0, 0.02, 0.1, 0.25])) if pct else float(rng.choice([0.0, 0.01, 0.03, 0.07]))
        w = (f"{a // 4:02d}:{a % 4 * 15:02d}", f"{b // 4:02d}:{b % 4 * 15:02d}", v)
        if rng.random() < 0.3:
            w = w + (["Mon-Fri", "Sun-Thu", ("Sat", "Sun")][int(rng.integers(3))],)
        out.append(w)
    return out


def draw(seed, *, sleeves=None, capital=10_000.0):
    """A random strategy's settings, as plain data (the reference reads these, never the Strategy)."""
    rng = np.random.default_rng(10_000 + seed)
    sp = {"seed": seed, "sleeves": sleeves, "capital": capital}
    sp["tick"] = [None, None, 0.25, 1.0, 0.01][int(rng.integers(5))]
    sp["zone"], sp["start"] = ZONES[int(rng.integers(len(ZONES)))]
    sp["freq"] = ["5min", "15min", "1h"][int(rng.integers(3))]
    on = sp["tick"] is not None
    sp["kinds"] = [str(rng.choice(["constant", "series", "timetable"], p=[0.4, 0.35, 0.25])) for _ in FIELDS]
    if all(k == "constant" for k in sp["kinds"]):
        sp["kinds"][int(rng.integers(4))] = str(rng.choice(["series", "timetable"]))
    if on and sp["kinds"][0] == "series" and rng.random() < 0.5:
        sp["kinds"][0] = "ticked"  # a ticked Price series, in tick counts
    sp["windows"] = [draw_windows(rng, j >= 2) if k == "timetable" else None for j, k in enumerate(sp["kinds"])]
    sp["defaults"] = [float(rng.choice([0.0, 0.01, 0.05])) for _ in FIELDS]
    sp["bar"] = sp["freq"] if rng.random() < 0.4 else None
    # constants: the percents where a field is constant; on a grid whole ticks and, half the time, an off-grid
    # half spread (D9)
    sp["fs"] = float(rng.choice([0.0, 0.05, 0.2])) if sp["kinds"][2] == "constant" else 0.0
    sp["fh"] = float(rng.choice([0.0, 0.02])) if sp["kinds"][3] == "constant" else 0.0
    sp["slip_ticks"] = int(rng.integers(0, 3)) if on and sp["kinds"][0] == "constant" else 0
    sp["slippage"] = (float(rng.choice([0.0, 0.01, -0.002])) if not on and sp["kinds"][0] == "constant" else 0.0)
    sp["half_spread"] = 0.0
    if sp["kinds"][1] == "constant":
        sp["half_spread"] = (float(rng.choice([0.0, 0.1, sp["tick"] * 0.3])) if on
                             else float(rng.choice([0.0, 0.005])))
    series = [k in ("series", "ticked") for k in sp["kinds"]]
    sp["max_age"] = int(rng.choice([1, 3])) if any(series) and rng.random() < 0.5 else None
    sp["scale"] = 2.0 if rng.random() < 0.15 else 1.0
    sp["policy"] = ["ignore", "reverse"][int(rng.integers(2))]
    sp["entry"] = ["market", "market", "limit", "stop"][int(rng.integers(4))] if sp["policy"] == "ignore" else "market"
    sp["stop"] = float(rng.choice([-0.01, -0.03])) if rng.random() < 0.7 else None
    sp["target"] = float(rng.choice([0.01, 0.03])) if rng.random() < 0.5 else None
    sp["moc"] = rng.random() < 0.4
    sp["size"] = ["units", "percent", "risk"][int(rng.integers(3))] if sp["stop"] else "units"
    sp["block"] = [None, None, None, "capacity", "margin"][int(rng.integers(5))]
    return sp


@functools.lru_cache(maxsize=None)
def timetable(windows, default, zone, bar):
    return by_time([tuple(w) for w in windows], default, tz=zone, bar=bar)


def _tt(sp, j):
    return timetable(tuple(tuple(w) for w in sp["windows"][j]), sp["defaults"][j], sp["zone"], sp["bar"])


def build(sp, *, name=None):
    tick = sp["tick"]
    P = Price if tick is None else Price(tick=tick)

    def costs(c0, c1, c2, c3):
        given = {}
        for j, (f, col) in enumerate(zip(FIELDS, (c0, c1, c2, c3))):
            k = sp["kinds"][j]
            if k in ("series", "ticked"):
                given[f] = col
            elif k == "timetable":
                given[f] = _tt(sp, j)
        return Costs(commission_pct=0.03, commission_per_order=0.2,
                     slippage=given.get("slippage", sp["slippage"]), slippage_ticks=sp["slip_ticks"],
                     half_spread=given.get("half_spread", sp["half_spread"]),
                     slippage_pct=given.get("slippage_pct", sp["fs"]),
                     half_spread_pct=given.get("half_spread_pct", sp["fh"]), max_age=sp["max_age"])

    def orders(sig, lvl, flag, c0, c1, c2, c3) -> Orders:
        kw = {}
        if sp["entry"] == "limit":
            kw["entry_type"] = limit(lvl)
        elif sp["entry"] == "stop":
            kw["entry_type"] = stop(lvl)
        if sp["stop"] is not None:
            kw["stop"] = from_entry(sp["stop"])
        if sp["target"] is not None:
            kw["target"] = from_entry(sp["target"])
        if sp["moc"]:
            kw["exit_on_close"] = lag(flag, 1) > 0.0
        return Orders(entry=sig, when_in_position=sp["policy"], costs=costs(c0, c1, c2, c3), **kw)

    C0 = P if sp["kinds"][0] == "ticked" else Price
    if sp["block"] == "capacity":
        def rules(open: P, high: P, low: P, close: P, volume: Volume, sig: Ratio, lvl: Price, flag: Ratio,
                  c0: C0, c1: Price, c2: Ratio, c3: Ratio) -> Orders:
            return orders(sig, lvl, flag, c0, c1, c2, c3)
    else:
        def rules(open: P, high: P, low: P, close: P, sig: Ratio, lvl: Price, flag: Ratio,
                  c0: C0, c1: Price, c2: Ratio, c3: Ratio) -> Orders:
            return orders(sig, lvl, flag, c0, c1, c2, c3)
    size = {"units": units(50), "percent": percent_of_equity(150), "risk": risk(200.0)}[sp["size"]]
    return Strategy(rules, name or f"c{sp['seed']}", size=size, capital=sp["capital"], sleeves=sp["sleeves"],
                    capacity=Capacity(0.3, impact=0.03) if sp["block"] == "capacity" else None,
                    margin=Margin(0.3, 0.25, 0.5) if sp["block"] == "margin" else None, _cost_scale=sp["scale"])


def cost_column(rng, T, j, sp):
    """A cost series with every kind of invalid value: NaN (in runs too), negatives, infinities, a percent of 100
    or more, zeros; a warm-up of NaN at the start some of the time."""
    pct = j >= 2
    if sp["kinds"][j] == "ticked":
        v = rng.integers(0, 4, T).astype(float) * sp["tick"]
    else:
        v = rng.choice([0.0, 0.004, 0.01, 0.03], T) if not pct else rng.choice([0.0, 0.01, 0.05, 0.3], T)
        v = v + rng.random(T) * (0.01 if not pct else 0.05)
    u = rng.random(T)
    v[u < 0.06] = np.nan
    v[(u >= 0.06) & (u < 0.08)] = -0.01 if sp["kinds"][j] != "ticked" else -sp["tick"]
    if sp["kinds"][j] != "ticked":  # a ticked input is on its grid: no infinity
        v[(u >= 0.08) & (u < 0.09)] = np.inf
    if pct:
        v[(u >= 0.09) & (u < 0.1)] = 150.0
    for _ in range(int(rng.integers(1, 5))):  # runs of invalid values
        a = int(rng.integers(0, T))
        v[a:a + int(rng.integers(3, 11))] = np.nan
    if rng.random() < 0.5:
        v[:int(rng.integers(1, 25))] = np.nan  # a warm-up
    return v


def columns(rng, T, high, low, sp):
    sig = np.where(rng.random(T) < 0.4, rng.choice([1.0, -1.0], T), 0.0)
    buy = sig >= 0.0
    u = rng.choice([0.0, 0.001, 0.004], T) + rng.integers(0, 97, T) / 100_000.0
    lvl = (np.where(buy, high * (1.0 + u), low * (1.0 - u)) if sp["entry"] == "stop"
           else np.where(buy, low * (1.0 + u), high * (1.0 - u)))
    out = {"sig": sig, "lvl": lvl, "flag": (rng.random(T) < 0.2).astype(float),
           "volume": rng.choice([30.0, 200.0, 5_000.0], T)}
    for j in range(4):
        out[f"c{j}"] = (cost_column(rng, T, j, sp) if sp["kinds"][j] in ("series", "ticked")
                        else np.full(T, np.nan))
    return out


def single_data(sp, T=260):
    rng = np.random.default_rng(80_000 + sp["seed"])
    o, h, lo, c = _prices(rng, T, tick=sp["tick"])
    nan = rng.random(T) < 0.03
    for x in (o, h, lo, c):
        x[nan] = np.nan
    idx = pd.date_range(sp["start"], periods=T, freq=sp["freq"])
    df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c}, index=idx).assign(**columns(rng, T, h, lo, sp))
    return df if sp["block"] == "capacity" else df.drop(columns="volume")


def panel_data(sp):
    rng = np.random.default_rng(90_000 + sp["seed"])
    n, T = int(rng.integers(2, 5)), 140
    times = pd.date_range(sp["start"], periods=T, freq=sp["freq"])
    parts = []
    for j in range(n):
        a = 0 if rng.random() < 0.5 else int(rng.integers(0, T // 2))
        b = T if rng.random() < 0.5 else int(rng.integers(a + 10, T + 1))
        o, h, lo, c = _prices(rng, b - a, tick=sp["tick"])
        df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c}).assign(**columns(rng, b - a, h, lo, sp))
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
        out.append((sp, build(sp), df, quiet(build(sp).backtest, df, engine="python")))
    return out


# --- the reference: §3.2-§3.4 from the design alone ----------------------------------------------
def window_value(sp, j, us) -> tuple:
    """(value, window index or 0) of field ``j``'s timetable at the instant ``us``, straight from the windows:
    the local wall time by ``zoneinfo``; a window holds an instant whose local time is in ``[start, end)`` on a
    day its weekdays allow (judged by the local date of the window's start), the end on the next day when it is
    before the start."""
    z = ZoneInfo(sp["zone"])
    t = (dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(microseconds=int(us))).astimezone(z)
    tod = t.hour * 60 + t.minute + t.second / 60 + t.microsecond / 60e6
    for k, w in enumerate(sp["windows"][j], start=1):
        a = int(w[0][:2]) * 60 + int(w[0][3:])
        b = int(w[1][:2]) * 60 + int(w[1][3:])
        days = weir.calendars._weekdays(w[3]) if len(w) == 4 else range(7)
        if b > a:
            if a <= tod < b and t.weekday() in days:
                return w[2], k
        elif tod >= a and t.weekday() in days:
            return w[2], k
        elif tod < b and (t.weekday() - 1) % 7 in days:
            return w[2], k
    return sp["defaults"][j], 0


def series_valid(v, pct) -> bool:
    return v == v and 0.0 <= v < math.inf and (not pct or v < 100.0)


class Ref:
    """One instrument under §3.3: per row, the latched value of each series field its fills read, held counts,
    and the state after its close (seen, ages); timetables at the row's start (and end, with ``bar=``)."""

    def __init__(self, sp, d, times_us):
        T = len(d["open"])
        self.sp, self.T = sp, T
        self.stepped = ~(np.isnan(d["open"]) | np.isnan(d["high"]) | np.isnan(d["low"]) | np.isnan(d["close"]))
        self.fill_vals = np.full((T, 4), np.nan)   # what the bar's fills read (raw units: ticks, percent)
        self.held = np.zeros(T)
        self.after = []                            # (seen all, max age) after each close
        series = [j for j, k in enumerate(sp["kinds"]) if k in ("series", "ticked")]
        latched, seen, age = [math.nan] * 4, [False] * 4, [0] * 4
        for t in range(T):
            for j in series:
                self.fill_vals[t, j] = latched[j]
            if self.stepped[t]:
                for j in series:
                    v = d[f"c{j}"][t]
                    if series_valid(v, j >= 2):
                        latched[j], seen[j], age[j] = v, True, 0
                    elif seen[j]:
                        age[j] += 1
                        self.held[t] += 1
            self.after.append((all(seen[j] for j in series), max([age[j] for j in series], default=0)))
        self.window = np.zeros((T, 4), dtype=np.int64)
        self.end_vals = self.fill_vals.copy()
        bar_us = int(pd.Timedelta(sp["bar"]).value // 1000) if sp["bar"] else 0
        for j, k in enumerate(sp["kinds"]):
            if k != "timetable":
                continue
            for t in range(T):
                self.fill_vals[t, j], self.window[t, j] = window_value(sp, j, times_us[t])
                self.end_vals[t, j] = (window_value(sp, j, times_us[t] + bar_us - 1)[0] if bar_us
                                       else self.fill_vals[t, j])

    def prices(self, vals):
        """(S, H, fs, fh) as prices and fractions, unscaled; a constant field 0."""
        out = []
        for j, v in enumerate(vals):
            k = self.sp["kinds"][j]
            if k == "constant":
                out.append(0.0)
            elif k == "ticked":  # the data's price: the engines see its tick count, and convert it back (§3.2)
                out.append(v)
            else:
                out.append(v / 100.0 if j >= 2 else v)
        return out

    def adverse(self, raw, t, moc=False):
        """§3.2's adverse move of a fill at ``raw`` on row ``t`` (no impact)."""
        sp = self.sp
        s, h, fs, fh = self.prices(self.end_vals[t] if moc else self.fill_vals[t])
        k = sp["scale"]
        fsum = (sp["fs"] / 100.0 + sp["fh"] / 100.0) + k * (fs + fh)
        if sp["tick"] is None:
            return ((sp["slippage"] + sp["half_spread"]) + k * (s + h)) + abs(raw) * fsum
        tick = Fraction(sp["tick"]).limit_denominator(1000)
        hs = Fraction(sp["half_spread"]).limit_denominator(1000)
        off = float(sp["half_spread"]) if hs / tick % 1 else 0.0
        whole = sp["slip_ticks"] + (0 if off else int(hs / tick))
        x = (off + k * (s + h)) + abs(raw) * fsum
        return float((whole + cost_ticks(Fraction(x), tick)) * tick)


def reference_failures(sp, bars, d, times_us) -> tuple:
    """(failures, events) on one instrument."""
    out, ev = [], {}
    ref = Ref(sp, d, times_us)
    o, h, lo, c = (d[k] for k in ("open", "high", "low", "close"))

    def count(k, hit=True):
        ev[k] = ev.get(k, 0) + (int(hit) if isinstance(hit, (int, float, np.number)) else int(bool(hit)))

    # the cost columns: the value each field gave the bar's fills, and the held counts
    for j, f in enumerate(FIELDS):
        col = f"cost_{f}"
        if sp["kinds"][j] == "constant":
            if col in bars:
                out.append(f"{col} for a constant field")
            continue
        got = bars[col].to_numpy()
        want = np.array([ref.prices([v if i == j else 0.0 for i, v in enumerate(ref.fill_vals[t])])[j]
                         for t in range(ref.T)]) * (100.0 if j >= 2 else 1.0)
        if not same(got, want):
            bad = int(np.flatnonzero(~((got == want) | (np.isnan(got) & np.isnan(want))))[0])
            out.append(f"{col} at row {bad}: {got[bad]!r} != {want[bad]!r}")
            return out, ev
    if not same(bars["cost_held"].to_numpy(), ref.held):
        out.append("cost_held")
        return out, ev
    count("held", ref.held.sum())
    count("unseen", bars["cost_unseen"].to_numpy().sum())
    count("stale", bars["cost_stale"].to_numpy().sum())
    refused = np.flatnonzero((bars["cost_unseen"].to_numpy() != 0.0) | (bars["cost_stale"].to_numpy() != 0.0))
    stale_after = [sp["max_age"] is not None and age > sp["max_age"] for _, age in ref.after]
    for t in refused:  # a refusal where the state after that close says so, or a resting entry held back
        prev = np.flatnonzero(ref.stepped[:t])
        held_back = len(prev) and stale_after[prev[-1]] and ref.stepped[t]
        if ref.after[t][0] and not stale_after[t] and not held_back:
            out.append(f"an entry refused at row {t} with every series valid and fresh")
            return out, ev
        count("held_back", bool(held_back) and not stale_after[t])
    for t, slot, px, a, _ in fills_of(bars):
        side = fill_side(bars, t, slot)
        raw = px - side * a
        if sp["tick"] is not None:
            raw = round(raw / sp["tick"]) * sp["tick"]
        reason = bars[SLOTS[slot][0].replace("price", "reason")].to_numpy()[t] if slot != 1 else 0.0
        moc = reason == engine_py.CLOSE and slot != 1
        want = ref.adverse(raw, t, moc)
        if sp["block"] != "capacity":
            if not (a == want or abs(a - want) <= 1e-12 * max(1.0, abs(want))):
                out.append(f"row {t} slot {slot}: adverse {a!r} != {want!r} (raw {raw!r})")
                return out, ev
        elif a < want - 1e-9:
            out.append(f"row {t} slot {slot}: adverse {a!r} below its costs without impact")
            return out, ev
        tol = 1e-9 * max(1.0, abs(raw))
        if not (abs(raw - o[t]) <= tol or abs(raw - c[t]) <= tol or lo[t] - tol <= raw <= h[t] + tol):
            out.append(f"row {t} slot {slot}: raw {raw!r} outside the bar")
            return out, ev
        if slot == 1:
            prev = np.flatnonzero(ref.stepped[:t])
            if len(prev):  # a market entry decided at the close before, or a resting one filling on this bar
                seen, age = ref.after[prev[-1]]
                if not seen or (sp["max_age"] is not None and age > sp["max_age"]):
                    out.append(f"row {t}: an entry filled with the cost of row {prev[-1]}, not valid or not fresh")
                    return out, ev
        vals = ref.end_vals[t] if moc else ref.fill_vals[t]
        series_part = any(sp["kinds"][j] != "constant" and ref.prices(vals)[j] != 0.0 for j in range(4))
        count("series_part", series_part)
        count("timetable_window", any(ref.window[t, j] for j in range(4)))
        count("timetable_default", any(sp["kinds"][j] == "timetable" and not ref.window[t, j] for j in range(4)))
        count("moc_end", moc and sp["bar"] and any(sp["kinds"][j] == "timetable" for j in range(4)))
        count("slot3", slot == 2)
        count("rounded", sp["tick"] is not None and series_part)
        count("percent_series", any(sp["kinds"][j] != "constant" and vals[j] and j >= 2 for j in range(4)))
        count("ticked", sp["kinds"][0] == "ticked" and vals[0])
        if slot == 1 and sp["entry"] != "market":  # a resting entry: did the latched value move since placement?
            prev = np.flatnonzero(ref.stepped[:t])
            if len(prev) >= 2:
                count("moved", not np.array_equal(ref.fill_vals[prev[-1]], ref.fill_vals[t], equal_nan=True))
    return out, ev


def times_of(df):
    idx = df.index.get_level_values(0) if isinstance(df.index, pd.MultiIndex) else df.index
    return pd.DatetimeIndex(idx).as_unit("us").asi8.astype(float)


def instruments(res, df):
    """(bars, columns, times) per instrument."""
    if "inst" not in (df.index.names or []):
        return [(res.bars, {k: df[k].to_numpy() for k in df.columns}, times_of(df))]
    out = []
    for n in res.instruments:
        part = df.iloc[res._rows[n]]
        out.append((res[n].bars, {k: part[k].to_numpy() for k in part.columns}, times_of(part)))
    return out


def corpus_failures() -> tuple:
    fails, total = [], {}
    for corpus in (single_corpus(), panel_corpus()):
        for sp, s, df, res in corpus:
            for bars, d, us in instruments(res, df):
                f, ev = reference_failures(sp, bars, d, us)
                fails += [f"seed {sp['seed']}: {x}" for x in f]
                for k, v in ev.items():
                    total[k] = total.get(k, 0) + v
    return fails, total


def costs_failures(res) -> list:
    """``res.costs(exact=True)``: each trade's parts sum to its total, the float table is the exact one, and its
    trades are ``res.trades`` (then the open one)."""
    out = []
    c = res.costs(exact=True)
    closed = c[~c["open"]]
    if list(closed["entry_bar"]) != list(res.trades["entry_bar"]):
        out.append("its trades aren't res.trades")
    floats = res.costs()
    if not np.allclose(floats["total"].to_numpy(), np.array([float(v) for v in c["total"]]), rtol=1e-9, atol=1e-9):
        out.append("the float table isn't the exact one")
    for _, r in c.iterrows():
        if sum(r[p] for p in COST_PARTS) != r["total"]:
            out.append(f"trade at {r['entry_bar']}: its parts don't sum to its total")
    return out


def live_bars(s, df, engine):
    live = s.live(engine=engine)
    steps = [live.update(**r) for r in live_rows(s, df)]
    return steps, np.array([[st.values[k] for k in s.bar_columns] for st in steps])


# every fill's price, size, reason, cost and P&L, and the account after the bar's fills
FILL_COLUMNS = ("entry_price", "entry_qty", "exit_price", "exit_reason", "trade_pnl", "exit2_price", "exit2_reason",
                "exit2_pnl", "exit_qty", "exit2_qty", "impact", "entry_adverse", "exit_adverse", "exit2_adverse",
                "cost_slippage", "cost_half_spread", "cost_slippage_pct", "cost_half_spread_pct")


class Corpus(unittest.TestCase):
    def test_the_corpus_is_not_vacuous(self):
        """§8: each rule fires often."""
        _, ev = corpus_failures()
        for k, least in (("series_part", 4000), ("timetable_window", 600), ("timetable_default", 2000),
                         ("held", 300), ("unseen", 25), ("stale", 15), ("held_back", 5), ("moc_end", 60), ("slot3", 25),
                         ("rounded", 2000), ("percent_series", 3000), ("ticked", 100), ("moved", 200)):
            with self.subTest(event=k):
                self.assertGreaterEqual(ev.get(k, 0), least, ev)

    def test_the_reference(self):
        self.assertEqual(corpus_failures()[0], [])

    def test_the_costs_add_up(self):
        for sp, s, df, res in single_corpus():
            with self.subTest(seed=sp["seed"]):
                self.assertEqual(costs_failures(res), [])
        for sp, s, df, res in panel_corpus()[:4]:
            c = res.costs(exact=True)
            self.assertEqual(sorted(set(c["instrument"])), sorted(res.instruments))

    def test_rust_equals_python(self):
        if len(ENGINES) < 2:
            self.skipTest("the Rust engine isn't built")
        for sp, s, df, res in single_corpus() + panel_corpus():
            with self.subTest(seed=sp["seed"]):
                self.assertTrue(same(matrix(quiet(s.backtest, df, engine="rust")), matrix(res)))

    def test_ir_23(self):
        for sp, s, df, res in single_corpus()[:6]:
            text = s.saved_ir()
            self.assertTrue(text.startswith(f"weir-ir {COST_SERIES_IR_VERSION}\n"))
            self.assertEqual(s.ir.to_text().split("\n", 1)[0], f"weir-ir {COST_SERIES_IR_VERSION}")
            self.assertEqual("timetable" in sp["kinds"], "\ntimetable 0 " in text)


def row_cases():
    """Panel cases for the row schedule: series fields only, off a grid."""
    out = []
    for seed in range(900, 960):
        sp0 = draw(seed)
        if sp0["tick"] is not None or "timetable" in sp0["kinds"]:
            continue
        df = panel_data(sp0)
        n = df.index.get_level_values(1).nunique()
        sp = dict(sp0, sleeves=n, capital=10_000.0 * n)
        out.append((sp, build(sp), df))
        if len(out) == 3:
            break
    return out


class Guarantees(unittest.TestCase):
    def test_batch_equals_live(self):
        for sp, s, df, res in single_corpus()[:16]:
            for engine in ENGINES:
                _, live = quiet(live_bars, s, df, engine)
                with self.subTest(seed=sp["seed"], engine=engine):
                    self.assertTrue(same(live, matrix(res)))

    def test_live_panels_and_the_log(self):
        cases = [(sp["seed"], s, df) for sp, s, df, _ in panel_corpus()[:6]]
        for engine in ENGINES:
            self.assertEqual(quiet(check_live, cases, engine), [])

    def test_the_row_schedule(self):
        checked = 0
        for sp, s, df, res in panel_corpus() + [(sp, s, df, quiet(s.backtest, df, engine="python"))
                                                for sp, s, df in row_cases()]:
            if sp["tick"] is not None or "timetable" in sp["kinds"]:  # the helper steps float prices, no clock
                continue
            with self.subTest(seed=sp["seed"]):
                self.assertTrue(same(res.bars[list(s.output_names)].to_numpy().T, quiet(row_schedule, s, df)))
            checked += 1
        self.assertGreaterEqual(checked, 2)

    def test_snapshots_split_anywhere(self):
        rng = np.random.default_rng(3)
        for sp, s, df, res in single_corpus()[:16]:
            k = int(rng.integers(1, len(df)))
            for engine in ENGINES:
                live = s.live(engine=engine)
                quiet(live.warmup, df.iloc[:k])
                again = load_state(s, live.state_bytes(), engine=engine)
                with self.subTest(seed=sp["seed"], k=k, engine=engine):
                    self.assertTrue(same(matrix(quiet(again.warmup, df.iloc[k:])), matrix(res)[k:]))

    def test_snapshots_split_while_a_value_is_held(self):
        split = 0
        for sp, s, df, res in single_corpus():
            held = np.flatnonzero(res.bars["cost_held"].to_numpy() > 0)
            if not len(held):
                continue
            k = int(held[len(held) // 2]) + 1  # just after a close that held a value: the latch is aged
            for engine in ENGINES:
                live = s.live(engine=engine)
                quiet(live.warmup, df.iloc[:k])
                again = load_state(s, live.state_bytes(), engine=engine)
                with self.subTest(seed=sp["seed"], k=k, engine=engine):
                    self.assertTrue(same(matrix(quiet(again.warmup, df.iloc[k:])), matrix(res)[k:]))
            split += 1
        self.assertGreaterEqual(split, 8)

    def test_causality(self):
        rng = np.random.default_rng(4)
        for sp, s, df, res in single_corpus()[:24]:
            cut = int(rng.integers(0, len(df)))
            later = np.arange(len(df)) > cut
            noisy = perturb(df, later, np.random.default_rng(sp["seed"]), sp["tick"])
            for j in range(4):  # the cost series after the cut too
                if sp["kinds"][j] in ("series", "ticked"):
                    noisy.loc[later, f"c{j}"] = np.random.default_rng(j).permutation(noisy.loc[later, f"c{j}"])
            for engine in ENGINES:
                with self.subTest(seed=sp["seed"], engine=engine):
                    self.assertTrue(same(matrix(quiet(s.backtest, noisy, engine=engine))[: cut + 1],
                                         matrix(res)[: cut + 1]))

    def test_a_cost_series_at_row_t_changes_nothing_up_to_t(self):
        """§3.6: the value at row t is read at t's close, after t's fills: no fill on rows <= t moves."""
        checked = 0
        rng = np.random.default_rng(5)
        for sp, s, df, res in single_corpus():
            cols = [f"c{j}" for j in range(4) if sp["kinds"][j] in ("series", "ticked")]
            if not cols:
                continue
            for _ in range(3):
                t = int(rng.integers(1, len(df) - 1))
                changed = df.copy()
                for c in cols:
                    changed.iloc[t, changed.columns.get_loc(c)] = 2.0 * sp["tick"] if sp["tick"] and c == "c0" \
                        and sp["kinds"][0] == "ticked" else 0.077
                fills = [c for c in FILL_COLUMNS if c in res.bars]
                for engine in ENGINES:
                    got = quiet(s.backtest, changed, engine=engine).bars[fills].to_numpy()
                    with self.subTest(seed=sp["seed"], t=t, engine=engine):
                        self.assertTrue(same(got[: t + 1], res.bars[fills].to_numpy()[: t + 1]))
                        # what row t's close decides may change: the counts, the next bar's entry
            checked += 1
        self.assertGreaterEqual(checked, 15)

    def test_the_costs_of_a_continued_live_warmup(self):
        """``res.costs()`` from a warmup that continues another (and one after ``load_state``): its trades have
        the backtest's costs, row by row."""
        done = 0
        for sp, s, df, res in single_corpus()[:12]:
            full = res.costs(exact=True)
            k = len(df) // 2
            for engine in ENGINES:
                live = s.live(engine=engine)
                quiet(live.warmup, df.iloc[:k])
                again = load_state(s, live.state_bytes(), engine=engine)
                second = quiet(again.warmup, df.iloc[k:])
                part = second.costs(exact=True)
                for _, row in part[~part["open"]].iterrows():
                    want = full[(full["entry_bar"] == row["entry_bar"] + k) & (full["exit_bar"] == row["exit_bar"] + k)]
                    with self.subTest(seed=sp["seed"], engine=engine, entry=row["entry_bar"]):
                        self.assertEqual(len(want), 1)
                        for p in COST_PARTS:
                            self.assertEqual(want.iloc[0][p], row[p])
                    done += 1
        self.assertGreaterEqual(done, 20)

    def test_expected_fills_carry_the_adverse_move(self):
        sp, s, df, res = single_corpus()[0]
        steps, _ = quiet(live_bars, s, df, "python")
        fills = [f for st in steps for f in st.expected_fills]
        self.assertTrue(fills)
        self.assertTrue(all("adverse" in f for f in fills))


# --- hand cases ---------------------------------------------------------------------------------
NAN = math.nan


def hand(rows, costs, *, tick=None, policy="ignore", stop_=None, moc=None, entry_type=None, start="2024-01-02",
         freq="1h", cs=None, decorator=None, size=None, scale=1.0, expire=None):
    """A strategy over hand-written bars (o, h, l, c, sig) whose ``Orders(costs=)`` is ``costs(cs)`` (``cs``: a
    cost column, a Price), and its Python result, after checking Rust agrees bit for bit."""
    P = Price if tick is None else Price(tick=tick)

    def rules(open: P, high: P, low: P, close: P, sig: Ratio, mc: Ratio, lv: Price, cs: Price) -> Orders:
        kw = {}
        if stop_ is not None:
            kw["stop"] = stop_
        if moc is not None:
            kw["exit_on_close"] = lag(mc, 1) > 0.0
        if entry_type is not None:
            kw["entry_type"] = limit(lv)
        if expire is not None:
            kw["expire"] = expire
        return Orders(entry=sig, when_in_position=policy, costs=costs(cs) if costs is not None else None, **kw)

    s = Strategy(rules, "hand", size=size or units(10), capital=100_000.0, costs=decorator, _cost_scale=scale)
    a = np.array(rows, dtype=float)
    T = len(a)
    df = pd.DataFrame({"open": a[:, 0], "high": a[:, 1], "low": a[:, 2], "close": a[:, 3], "sig": a[:, 4],
                       "mc": moc if moc is not None else np.zeros(T),
                       "lv": a[:, 5] if a.shape[1] > 5 else np.full(T, NAN),
                       "cs": cs if cs is not None else np.zeros(T)},
                      index=pd.date_range(start, periods=T, freq=freq))
    res = quiet(s.backtest, df, engine="python")
    for engine in ENGINES[1:]:
        assert same(matrix(quiet(s.backtest, df, engine=engine)), matrix(res)), "Rust != Python"
    return s, res.bars.reset_index(drop=True), res


def hand_frame(rows, cs):
    """The bars of ``hand``."""
    a = np.array(rows, dtype=float)
    return pd.DataFrame({"open": a[:, 0], "high": a[:, 1], "low": a[:, 2], "close": a[:, 3], "sig": a[:, 4], "mc": 0.0,
                         "lv": a[:, 5], "cs": cs}, index=pd.date_range("2024-01-02", periods=len(a), freq="1h"))


def flat(px, sig=0.0):
    return (px, px, px, px, sig)


class Hand(unittest.TestCase):
    """§3.2-§3.4's rows, values written out."""

    def test_a_series_is_used_on_the_next_bar(self):
        # cs at bar 0 (0.02) prices the entry at bar 1's open; bar 1's own value (0.5) is read only at its close
        _, b, _ = hand([flat(10.0, 1.0), flat(10.0), flat(10.0)], lambda cs: Costs(slippage=cs), cs=[0.02, 0.5, 0.1])
        self.assertEqual(b["entry_price"][1], 10.0 + 0.02)
        self.assertEqual(b["entry_adverse"][1], 0.02)
        self.assertEqual(list(b["cost_slippage"].fillna(-1)), [-1, 0.02, 0.5])

    def test_the_rules_costs_charge_their_commission(self):
        _, b, _ = hand([flat(10.0, 1.0), flat(10.0), flat(10.0)],
                       lambda cs: Costs(slippage=cs, commission_per_order=5.0, commission_pct=1.0), cs=[0.02] * 3)
        self.assertEqual(b["cash"][1], 100_000.0 - (5.0 + 10.0 * 10.02 * 0.01))

    def test_invalid_values_are_held_and_warm_up_refuses_entries(self):
        cs = [NAN, NAN, 0.03, NAN, -1.0, np.inf, 0.05, 0.0]
        rows = [flat(10.0, 1.0)] * 2 + [flat(10.0)] * 6
        _, b, res = hand(rows, lambda cs: Costs(half_spread=cs), cs=cs)
        self.assertEqual(list(b["cost_unseen"]), [1, 1, 0, 0, 0, 0, 0, 0])  # two entries refused in warm-up
        self.assertEqual(list(b["cost_held"]), [0, 0, 0, 1, 1, 1, 0, 0])   # warm-up is not held
        self.assertEqual(list(b["cost_half_spread"].fillna(-1)), [-1, -1, -1, 0.03, 0.03, 0.03, 0.03, 0.05])
        self.assertTrue(b["entry_price"].isna().all())
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res.strategy._broker_warnings(res)
        text = " ".join(str(x.message) for x in w)
        self.assertIn("W0970", text)
        self.assertIn("on 3 bar(s), the first at 2024-01-02 03:00:00", text)
        self.assertIn("the longest run 3 bar(s)", text)
        self.assertIn("W0971: `hand` refused 2 entries", text)

    def test_max_age_blocks_an_entry_and_not_an_exit(self):
        cs = [0.01, 0.01, NAN, NAN, NAN, NAN, 0.02]
        rows = [flat(10.0, 1.0), flat(10.0), flat(10.0), flat(10.0), (10.0, 10.0, 10.0, 10.0, -1.0), flat(10.0),
                flat(10.0)]
        _, b, _ = hand(rows, lambda cs: Costs(slippage=cs, max_age=2), cs=cs, policy="reverse")
        self.assertEqual(b["entry_price"][1], 10.01)
        # the reversal decided at bar 4's close (the value 3 bars old) is refused: the long is kept
        self.assertEqual(list(b["cost_stale"]), [0, 0, 0, 0, 1, 0, 0])
        self.assertTrue(np.isnan(b["exit_price"][5]))
        self.assertEqual(b["position"][6], 10.0)

        def stopped(cs):
            return Costs(slippage=cs, max_age=1)
        rows = [flat(10.0, 1.0), flat(10.0), flat(10.0), (10.0, 10.0, 9.0, 9.5, 0.0)]
        _, b, _ = hand(rows, stopped, cs=[0.01, NAN, NAN, NAN], stop_=from_entry(-0.05))
        self.assertEqual(b["exit_price"][3], 10.01 * 0.95 - 0.01)  # the stop fills, at the held value

    def test_a_resting_entry_waits_while_its_cost_is_stale(self):
        """D4 and the owner's §12 Q3: no new trade while a cost is older than max_age, a resting entry included.
        Placed while fresh, it rests through the stale bars (counted, W0972) and fills once the cost is fresh."""
        rows = [(10.0, 10.0, 10.0, 10.0, 1.0, 9.0)] + [(10.0, 10.0, 9.5, 10.0, 0.0, 9.0)] * 2 \
            + [(10.0, 10.0, 8.0, 10.0, 0.0, 9.0)] * 4
        cs = [0.01, NAN, NAN, NAN, 0.02, 0.02, 0.02]
        _, b, _ = hand(rows, lambda cs: Costs(half_spread=cs, max_age=1), cs=cs, entry_type="limit")
        # ages after each close 0, 1, 2, 3, 0: bars 1 and 2 don't reach the limit, bars 3 and 4 would but the cost
        # is stale (held back, counted), bar 5 fills at the fresh value latched at close 4
        self.assertEqual(list(b["cost_stale"]), [0, 0, 0, 1, 1, 0, 0])
        self.assertEqual(list(b["entry_price"].notna()), [False] * 5 + [True, False])
        self.assertEqual(b["entry_price"][5], 9.0 + 0.02)

    def test_a_resting_entry_held_back_still_expires(self):
        rows = [(10.0, 10.0, 10.0, 10.0, 1.0, 9.0)] + [(10.0, 10.0, 9.5, 10.0, 0.0, 9.0)] * 2 \
            + [(10.0, 10.0, 8.0, 10.0, 0.0, 9.0)] * 4
        cs = [0.01, NAN, NAN, NAN, 0.02, 0.02, 0.02]
        _, b, _ = hand(rows, lambda cs: Costs(half_spread=cs, max_age=1), cs=cs, entry_type="limit", expire=3)
        # it may fill on bars 1 to 3: 1 and 2 don't reach it, 3 holds it back (stale), then it expires
        self.assertTrue(b["entry_price"].isna().all())
        self.assertEqual(b["cost_stale"][3], 1.0)

    def test_a_live_entry_isnt_listed_while_its_cost_is_stale(self):
        """The same row, live: listed at closes 0 and 1 (ages 0 and 1), not at 2 and 3 (2 and 3: bars 3 and 4 refuse it),
        again from close 4, where a fresh value comes, and filled on bar 5. A bar without prices changes nothing."""
        rows = [(10.0, 10.0, 10.0, 10.0, 1.0, 9.0)] + [(10.0, 10.0, 9.5, 10.0, 0.0, 9.0)] * 2 \
            + [(10.0, 10.0, 8.0, 10.0, 0.0, 9.0)] * 4
        cs = [0.01, NAN, NAN, NAN, 0.02, 0.02, 0.02]
        costs = lambda cs: Costs(half_spread=cs, max_age=1)  # noqa: E731
        order = {"type": "limit", "side": 1, "price": 9.0, "reason": "entry"}
        for engine in ENGINES:
            s, _, _ = hand(rows, costs, cs=cs, entry_type="limit")
            steps, _ = live_bars(s, hand_frame(rows, cs), engine)
            self.assertEqual([[i for i in st.intents if i["reason"] == "entry"] for st in steps],
                             [[order], [order], [], [], [order], [], []])
            self.assertEqual([bool(st.expected_fills) for st in steps], [False] * 5 + [True, False])
            s, _, _ = hand(rows, costs, cs=cs, entry_type="limit", expire=5)
            steps, _ = live_bars(s, hand_frame(rows, cs), engine)
            self.assertEqual([[i["expires_after"] for i in st.intents if i["reason"] == "entry"] for st in steps],
                             [[5], [4], [], [], [1], [], []])
            gap = rows[:3] + [(NAN,) * 4 + (0.0, 9.0)] + rows[3:]
            steps, _ = live_bars(s, hand_frame(gap, cs[:3] + [0.5] + cs[3:]), engine)
            self.assertEqual([len(st.intents) for st in steps], [1, 1, 0, 0, 0, 1, 0, 0])

    def test_random_live_entries_are_listed_only_while_their_costs_are_fresh(self):
        """Resting entries with two cost series, on both engines, one instrument and sleeves, from a warmup and after
        ``load_state``: an entry is listed exactly while the broker holds it and no value is older than ``max_age``
        (counted here from the column). None that a stale cost holds back is listed for the bar that does."""
        hidden = shown = 0
        for seed in range(12):
            rng = np.random.default_rng(seed)
            age, kind = int(rng.integers(1, 4)), ["limit", "stop"][seed % 2]

            def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio, a: Price, b: Ratio) -> Orders:
                level = close * (0.995 if kind == "limit" else 1.005)
                return Orders(entry=sig, entry_type=limit(level) if kind == "limit" else weir.stop(level),
                              stop=weir.from_entry(-0.01), expire=6 if seed % 3 == 0 else None,
                              costs=Costs(slippage=a, half_spread_pct=b, max_age=age))
            n = 120
            frames = {}
            for name in ("A", "B"):
                c = 100.0 + np.cumsum(rng.normal(0, 0.4, n))
                o = np.r_[c[0], c[:-1]]
                df = pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.2, "low": np.minimum(o, c) - 0.2, "close": c,
                                   "sig": (rng.random(n) < 0.2) * 1.0,
                                   "a": np.where(rng.random(n) < 0.6, NAN, 0.01),
                                   "b": np.where(rng.random(n) < 0.6, NAN, 0.02)},
                                  index=pd.date_range("2024-01-01", periods=n, freq="1h"))
                df.loc[rng.random(n) < 0.05, "close"] = NAN
                frames[name] = df
            stale = {}
            for name, df in frames.items():  # how old each column's last valid value is, over the bars with prices
                ages, seen, out = {"a": 0, "b": 0}, {"a": False, "b": False}, []
                for _, row in df.iterrows():
                    for k in ("a", "b"):
                        if row["close"] == row["close"]:
                            ages[k] = 0 if row[k] == row[k] else ages[k] + seen[k]
                            seen[k] = seen[k] or row[k] == row[k]
                    out.append(max(ages.values()) > age)
                stale[name] = out

            def look(name, i, st, after):
                nonlocal hidden, shown
                v = st.values
                listed = any(x["reason"] == "entry" for x in st.intents)
                self.assertEqual(listed, v["next_entry"] != 0.0 and not stale[name][i], (seed, name, i))
                hidden, shown = hidden + (v["next_entry"] != 0.0 and not listed), shown + listed
                if after is not None and v["next_entry"] != 0.0 and v["position"] == 0.0 and not np.isnan(after["equity"]):
                    if not listed:
                        self.assertEqual((after["cost_stale"], np.isnan(after["entry_price"])), (1.0, True))
            k = n // 3
            for engine in ENGINES:
                s = Strategy(rules, "one", size=units(1))
                bars = quiet(s.backtest, frames["A"], engine=engine).bars
                live = s.live(engine=engine)
                quiet(live.warmup, frames["A"].iloc[:k])
                for i in range(k, n):
                    if i == 2 * k:
                        live = load_state(s, live.state_bytes(), engine=engine)
                    st = quiet(live.update, **frames["A"].iloc[i].to_dict())
                    look("A", i, st, bars.iloc[i + 1] if i + 1 < n else None)
                p = Strategy(rules, "two", size=units(1), sleeves=2)
                live = p.live(universe=["A", "B"], engine=engine)
                for i, t in enumerate(frames["A"].index):
                    step = quiet(live.update, t, {m: f.iloc[i].to_dict() for m, f in frames.items()})
                    for m in frames:
                        look(m, i, step[m], None)
        self.assertGreater(hidden, 200)
        self.assertGreater(shown, 200)

    def test_a_futures_entry_isnt_listed_while_its_cost_is_stale(self):
        """Live futures give their steps through a stand-in for the stream: its state is read all the same."""
        from test_futures import nq
        from test_futures_roll import chain_table, random_chain
        import weir.futures as wf

        def feed(live, chain, n):
            out = []
            for i in range(n):
                at = range(chain.starts[i], chain.starts[i + 1])
                bars = {chain.contracts[int(chain.k[j])]: {c: float(chain.values[c][j]) for c in wf.RAW} for j in at}
                out.append(quiet(live.update, float(chain.times[i]), bars=bars))
            return out
        P = Price(tick=0.25)

        @weir.strategy(futures=nq(), size=weir.contracts(1), capital=1_000_000)
        def f(t: weir.Time, open: P, high: P, low: P, close: P) -> Orders:
            hour = weir.hour(t, "UTC")
            fresh = weir.where(hour == 3, 0.01, weir.where(hour == 9, 0.02, NAN))
            return Orders(entry=1.0, entry_type=limit(weir.as_float(close) - 30.0), exit=hour == 13,
                          costs=Costs(slippage_pct=fresh, max_age=3))
        chain = random_chain(3, names_n=2)
        got = []
        for engine in ENGINES:
            live = f.live(engine=engine, contracts=chain_table(chain))
            steps = feed(live, chain, 400)
            got.append([[i["reason"] for i in st.intents] for st in steps if st is not None])
            steps = [st for st in steps if st is not None]
            hidden = [st.values["next_entry"] != 0.0 and "entry" not in x for st, x in zip(steps, got[-1])]
            self.assertGreater(sum(hidden), 20)
            for i in range(len(steps) - 1):  # the bar after says whether a stale cost held a waiting entry back
                v, after = steps[i].values, steps[i + 1].values
                if v["next_entry"] != 0.0 and v["position"] == 0.0 and hidden[i] and not np.isnan(after["equity"]):
                    self.assertEqual(after["cost_stale"], 1.0)
                    self.assertTrue(np.isnan(after["entry_price"]))
        self.assertTrue(all(g == got[0] for g in got))

    def test_a_resting_limit_pays_the_value_latched_before_its_fill(self):
        rows = [(10.0, 10.0, 10.0, 10.0, 1.0, 9.0)] + [(10.0, 10.0, 9.5, 10.0, 0.0, 9.0)] * 9 \
            + [(10.0, 10.0, 8.5, 9.0, 0.0, 9.0)]
        cs = [0.01] * 9 + [0.04, 0.5]
        _, b, _ = hand(rows, lambda cs: Costs(half_spread=cs), cs=cs, entry_type="limit")
        self.assertEqual(b["entry_price"][10], 9.0 + 0.04)  # placed at 0.01, filled ten bars later at 0.04

    def test_a_bar_without_prices_moves_nothing(self):
        rows = [flat(10.0, 1.0), (NAN, NAN, NAN, NAN, 0.0), flat(11.0)]
        _, b, _ = hand(rows, lambda cs: Costs(slippage=cs), cs=[0.02, 0.9, 0.1])
        self.assertEqual(b["entry_price"][2], 11.02)  # bar 1's 0.9 was never latched
        self.assertEqual(b["cost_held"][1], 0.0)

    def test_a_market_on_close_uses_the_bar_befores_value(self):
        rows = [flat(10.0, 1.0), flat(10.0), (10.0, 10.0, 10.0, 12.0, 0.0)]
        _, b, _ = hand(rows, lambda cs: Costs(slippage=cs), cs=[0.01, 0.03, 0.9], moc=np.array([0.0, 1.0, 0.0]))
        self.assertEqual(b["exit_reason"][2], engine_py.CLOSE)
        self.assertEqual(b["exit_price"][2], 12.0 - 0.03)

    def test_a_timetable_with_bar_prices_a_market_on_close_at_the_bars_end(self):
        tt = by_time([("10:30", "11:00", 0.05)], 0.01, tz="UTC", bar="1h")
        plain = by_time([("10:30", "11:00", 0.05)], 0.01, tz="UTC")
        for t, want in ((tt, 0.05), (plain, 0.01)):
            # bars start at 09:00 and 10:00 UTC; the second's market-on-close is at 10:59:59.999999 with `bar=`
            _, b, _ = hand([flat(10.0, 1.0), (10.0, 10.0, 10.0, 12.0, 0.0)], None, decorator=Costs(slippage=t),
                           moc=np.array([1.0, 0.0]), start="2024-01-02 09:00")
            # the entry at 10:00's open: the bar's start, 10:00 (the default)
            self.assertEqual(b["entry_adverse"][1], 0.01)
            self.assertEqual(b["exit_price"][1], 12.0 - want)

    def test_a_timetable_after_a_dst_change(self):
        tt = by_time([("09:30", "09:45", 0.03), ("09:45", "10:30", 0.02)], 0.01, tz="America/New_York")
        # 13:30 UTC is 08:30 New York before the change (EST) and 09:30 after it (EDT, from 10 March 2024)
        for day, want in (("2024-03-08", 0.01), ("2024-03-11", 0.03)):
            _, b, _ = hand([flat(10.0, 1.0), flat(10.0)], None, decorator=Costs(slippage=tt),
                           start=f"{day} 12:30")
            self.assertEqual(b["entry_adverse"][1], want, day)

    def test_a_window_crossing_midnight_on_a_sunday(self):
        tt = by_time([("16:55", "18:05", 0.0004, "Sun-Fri"), ("23:00", "01:00", 0.0003, "Sun")], 0.00005,
                     calendar="FX")
        # Sunday 7 January 2024, 23:30 and Monday 00:30 New York (04:30, 05:30 UTC); Monday 23:30 is the default
        us = pd.to_datetime(["2024-01-08 04:30", "2024-01-08 05:30", "2024-01-09 04:30", "2024-01-07 22:00"]) \
            .as_unit("us").asi8.astype(float)
        self.assertEqual(list(tt.value(us)), [0.0003, 0.0003, 0.00005, 0.0004])

    def test_midnight_stamped_daily_bars_never_match(self):
        tt = by_time([("09:30", "10:00", 0.03)], 0.01, tz="America/New_York")
        _, b, res = hand([flat(10.0, 1.0)] + [flat(10.0)] * 4, None, decorator=Costs(slippage=tt), freq="1D")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res.strategy._broker_warnings(res)
        self.assertTrue(any("W0973" in str(x.message) for x in w))

    def test_a_ticked_series_and_a_fractional_tick_mean(self):
        # on a 0.25 grid a ticked series is whole ticks; a float series (a mean of ticked ranges) rounds up once
        @weir.strategy(size=units(1))
        def ticked(open: Price(tick=0.25), high: Price(tick=0.25), low: Price(tick=0.25), close: Price(tick=0.25),
                   sig: Ratio, spr: Price(tick=0.25)) -> Orders:
            return Orders(entry=sig, costs=Costs(slippage=spr, half_spread=weir.rolling_mean(high - low, 2) * 0.3))
        df = pd.DataFrame({"open": [10.0] * 4, "high": [10.5, 11.0, 10.0, 10.0], "low": [10.0] * 4,
                           "close": [10.0] * 4, "sig": [0.0, 1.0, 0.0, 0.0], "spr": [0.5, 0.25, 0.75, 0.0]},
                          index=pd.date_range("2024-01-01", periods=4, freq="1h"))
        for engine in ENGINES:
            b = quiet(ticked.backtest, df, engine=engine).bars.reset_index(drop=True)
            # bar 2's entry: slippage 0.25 (latched at bar 1), half spread 0.3 * 0.75 = 0.225: 0.475 -> 2 ticks
            self.assertEqual(b["entry_price"][2], 10.5, engine)
            self.assertEqual(b["cost_slippage"][2], 0.25)
            self.assertEqual(b["cost_half_spread"][2], 0.3 * 0.75)

    def test_percent_series_and_timetables(self):
        tt = by_time([("00:00", "12:00", 0.2)], 0.1, tz="UTC")  # percent
        _, b, _ = hand([flat(-50.0, 1.0), flat(-50.0), flat(-50.0)],
                       lambda cs: Costs(slippage_pct=(cs / cs) * 0.3, half_spread_pct=tt), cs=[1.0, 1.0, 1.0],
                       start="2024-01-02 10:00")
        # bar 1 (11:00 UTC): |−50| * (0.3% + 0.2%), a percent of the absolute price (D2)
        self.assertEqual(b["entry_adverse"][1], 50.0 * (0.0 + 1.0 * (0.003 + 0.002)))
        self.assertEqual(b["cost_slippage_pct"][1], 0.3)
        self.assertEqual(b["cost_half_spread_pct"][1], 0.2)


class Equalities(unittest.TestCase):
    """§8's equalities."""

    @staticmethod
    def run_both(make_a, make_b, tick=None):
        rng = np.random.default_rng(7)
        T = 200
        o, h, lo, c = _prices(rng, T, tick=tick)
        rows = [(o[i], h[i], lo[i], c[i], float(rng.choice([1.0, -1.0, 0.0, 0.0]))) for i in range(T)]
        cs = np.full(T, 0.02 if tick is None else 0.5)
        _, a, _ = hand(rows, make_a, cs=cs, tick=tick, policy="reverse", stop_=from_entry(-0.02))
        _, b, _ = hand(rows, make_b, cs=cs, tick=tick, policy="reverse", stop_=from_entry(-0.02))
        return a, b

    def test_a_constant_series_equals_the_constant(self):
        for tick, v in ((None, 0.02), (0.25, 0.5)):
            a, b = self.run_both(lambda cs: Costs(slippage=cs, slippage_pct=0.1), lambda cs: Costs(slippage=v,
                                 slippage_pct=0.1), tick)
            fills = ["entry_price", "exit_price", "trade_pnl", "equity", "entry_adverse", "exit_adverse"]
            self.assertTrue(same(a[fills].to_numpy()[1:], b[fills].to_numpy()[1:]), tick)

    def test_a_timetable_covering_everything_equals_its_value(self):
        everywhere = by_time([("00:00", "24:00", 0.02)], 0.0, tz="UTC")
        a, b = self.run_both(lambda cs: Costs(half_spread=everywhere), lambda cs: Costs(half_spread=0.02))
        fills = ["entry_price", "exit_price", "trade_pnl", "equity"]
        self.assertTrue(same(a[fills].to_numpy(), b[fills].to_numpy()))

    def test_every_new_field_at_zero_is_todays_broker(self):
        a, b = self.run_both(lambda cs: Costs(half_spread=cs * 0.0, slippage=0.01), lambda cs: Costs(slippage=0.01))
        fills = ["entry_price", "exit_price", "trade_pnl", "equity"]
        self.assertTrue(same(a[fills].to_numpy()[1:], b[fills].to_numpy()[1:]))

    def test_the_scale(self):
        rng = np.random.default_rng(8)
        T = 120
        o, h, lo, c = _prices(rng, T)
        rows = [(o[i], h[i], lo[i], c[i], float(rng.choice([1.0, -1.0, 0.0]))) for i in range(T)]
        cs = rng.random(T) * 0.03
        _, one, _ = hand(rows, lambda cs: Costs(slippage=cs, half_spread_pct=0.1), cs=cs, policy="reverse")
        _, plain, _ = hand(rows, lambda cs: Costs(slippage=cs, half_spread_pct=0.1), cs=cs, policy="reverse",
                           scale=1.0)
        _, two, _ = hand(rows, lambda cs: Costs(slippage=cs, half_spread_pct=0.1), cs=cs, policy="reverse",
                         scale=2.0)
        _, doubled, _ = hand(rows, lambda cs: Costs(slippage=cs * 2.0, half_spread_pct=0.1), cs=cs,
                             policy="reverse")
        self.assertTrue(same(matrix_of(one), matrix_of(plain)))
        fills = ["entry_price", "exit_price", "trade_pnl", "equity", "entry_adverse", "exit_adverse"]
        self.assertTrue(same(two[fills].to_numpy(), doubled[fills].to_numpy()))  # the constant percent once

    def test_costs_equality_and_hashing(self):
        tt = by_time([("09:30", "10:00", 0.03)], 0.01, tz="America/New_York")
        tt2 = by_time([("09:30", "10:00", 0.03)], 0.01, tz="America/New_York")
        self.assertEqual(tt, tt2)
        self.assertEqual(Costs(slippage=tt), Costs(slippage=tt2))
        self.assertEqual(hash(Costs(slippage=tt)), hash(Costs(slippage=tt2)))
        self.assertNotEqual(Costs(slippage=tt), Costs(slippage=0.01))
        self.assertEqual(Costs(slippage=0.01), Costs(slippage=0.01, max_age=None))
        seen = []

        @weir.strategy(size=units(1))
        def eq(open: Price, high: Price, low: Price, close: Price, a: Price, b: Price) -> Orders:
            c1, c2, c3 = Costs(half_spread=a * 0.5), Costs(half_spread=a * 0.5), Costs(half_spread=b * 0.5)
            seen.extend([c1 == c2, hash(c1) == hash(c2), c1 == c3, c1 == Costs(half_spread=a * 0.5, max_age=3)])
            return Orders(entry=0.0, costs=c1)
        self.assertEqual(seen[:4], [True, True, False, False])
        self.assertIn("half_spread: series (price)", eq.costs_used.describe())
        self.assertIn("slippage: timetable", Costs(slippage=tt).describe())


def matrix_of(b):
    return b.to_numpy(dtype=float)


# --- walk-forward (D11) -------------------------------------------------------------------------
def mondays():
    return by_time([("00:00", "01:00", 0.3, "Mon")], 0.05, tz="UTC")


def series_hold(side=1.0, n=1.0, kind="series", capital=10_000.0, warm=0, level=0.05):
    """``sweep_factories.hold_factory`` (off a grid) with its slippage as a series equal to its constant 0.05
    (``kind="series"``, or ``level``; NaN on its first ``warm`` bars), or as a timetable that charges 0.3 on Mondays' first
    hour (``"timetable"``)."""
    def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
        slip = (close - close) + level if kind == "series" else mondays()
        slip = lag(slip, warm) if warm else slip
        return Orders(entry=weir.where(close > 0.0, side, 0.0),
                      costs=Costs(slippage=slip, half_spread=0.02, **SF.HAND_COSTS))
    return Strategy(rules, "hold", size=units(n), capital=capital)


class _Picks:
    def __init__(self, plan, train, test):
        self.plan, self.train, self.test = plan, train, test

    def __call__(self, frame):
        return self.plan[min((len(frame) - self.train) // self.test, len(self.plan) - 1)]


def walk(make, settings, plan, engine=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        sw = weir.sweep(make, SF.hand_data(), settings=settings, workers=1, periods=365, freq="D", engine=engine)
        return sw, sw.walk_forward(train=5, test=5, select=_Picks(plan, 5, 5))


class WalkForward(unittest.TestCase):
    SETTINGS = [{"side": 1.0, "n": 2.0}, {"side": -1.0, "n": 1.0}, {"side": 1.0, "n": 3.0}, {"side": 0.0, "n": 1.0}]
    PLAN = [0, 1, 1, None, 0, 2, 3, 0, 1]

    def test_a_constant_series_is_todays_switch(self):
        for engine in ENGINES:
            _, a = walk(SF.hold_factory, self.SETTINGS, self.PLAN, engine)
            _, b = walk(series_hold, self.SETTINGS, self.PLAN, engine)
            pd.testing.assert_series_equal(a["returns"], b["returns"], check_exact=True)
            pd.testing.assert_series_equal(a["windows"]["switch_cost"], b["windows"]["switch_cost"],
                                           check_exact=True)

    def test_each_side_of_a_switch_pays_its_own_picks_costs(self):
        """A switch closes the old pick's position at the old pick's costs and opens the new one's at the new
        pick's: a new pick whose series is still warming up (NaN) can't make the switch cost NaN (D4)."""
        self.check_legs([{"side": 1.0, "n": 2.0, "warm": 0}, {"side": -1.0, "n": 1.0, "warm": 25}],
                        [0, 1, 1, 0, 1, 0])
        self.check_legs([{"side": 1.0, "n": 2.0, "level": 0.05}, {"side": -1.0, "n": 1.0, "level": 0.3},
                         {"side": 1.0, "n": 3.0, "level": 0.3}], [0, 1, 2, 0, 1, None, 2])

    def check_legs(self, settings, plan):
        data = SF.hand_data()
        close = data["close"].to_numpy()
        c = SF.HAND_COSTS
        for engine in ENGINES:
            sw, wf = walk(series_hold, settings, plan, engine)
            self.assertFalse(wf["returns"].isna().any())
            prev, charged = None, 0
            for k, row in wf["windows"].iterrows():
                pick = None if pd.isna(row["pick"]) else int(row["pick"])
                if k and pick != prev:
                    b = data.index.get_loc(row["test_start"]) - 1
                    pos = lambda i: sw.result(i).bars["position"].to_numpy()[b]  # noqa: E731
                    eq = lambda i: sw.result(i).equity.to_numpy()[b]  # noqa: E731
                    acct = eq(prev) if prev is not None else eq(pick)
                    x_old = pos(prev) if prev is not None else 0.0
                    x_new = pos(pick) * acct / eq(pick) if pick is not None else 0.0
                    same_side = x_old and x_new and (x_old > 0) == (x_new > 0)
                    close_q = max(abs(x_old) - abs(x_new), 0.0) if same_side else abs(x_old)
                    open_q = max(abs(x_new) - abs(x_old), 0.0) if same_side else abs(x_new)
                    want = Fraction(0)
                    for q, sgn, i in ((close_q, -np.sign(x_old), prev), (open_q, np.sign(x_new), pick)):
                        if q:
                            a = Fraction(0.02) + Fraction(settings[i].get("level", 0.05))
                            q = Fraction(q)
                            fill = Fraction(close[b]) + int(sgn) * a
                            want += q * fill * Fraction(c["commission_pct"] / 100.0) \
                                + q * Fraction(c["commission_per_unit"]) + q * a
                    if x_new != x_old:
                        want += (2 if x_old and x_new and not same_side else 1) * Fraction(c["commission_per_order"])
                    self.assertAlmostEqual(row["switch_cost"], float(want / Fraction(acct)),
                                           delta=1e-15 + 1e-11 * float(want / Fraction(acct)),
                                           msg=f"{engine} window {k}")
                    charged += 1
                prev = pick
            self.assertGreaterEqual(charged, 3)

    def test_each_instrument_of_a_panel_switch_pays_its_own_picks_costs(self):
        """On a panel, each instrument's legs are priced by the pick that trades them, whole: its adverse move,
        commission rate, per-unit and per-order fees. Instruments held by one pick only, by both on one side at
        different sizes, and reversed; switches to and from cash."""
        settings = [
            {"hold": {0: 1.0, 2: 1.0}, "n": 2.0, "level": 0.05, "costs": {"commission_pct": 0.1}},
            {"hold": {1: -1.0, 2: -1.0}, "n": 1.0, "level": 0.3,
             "costs": {"commission_pct": 0.5, "commission_per_unit": 0.03, "commission_per_order": 2.0}},
            {"hold": {2: 1.0}, "n": 3.0, "level": 0.2,
             "costs": {"commission_pct": 0.25, "commission_per_unit": 0.01, "commission_per_order": 1.0}},
        ]
        plan = [0, 1, 0, 2, 0, None, 1, 2]
        panel = SF.marks_panel({"X0": {}, "X1": {}, "X2": {}})
        panel["ix"] = panel.index.get_level_values(1).str[1:].astype(float)
        names = ["X0", "X1", "X2"]
        times = panel.index.get_level_values(0).unique()

        def make(hold, n, level, costs):
            def rules(open: Price, high: Price, low: Price, close: Price, ix: Ratio) -> Orders:
                side = 0.0
                for j, sd in hold.items():
                    side = weir.where(ix == float(j), sd, side)
                return Orders(entry=side, costs=Costs(slippage=(close - close) + level, half_spread=0.02, **costs))
            return Strategy(rules, "legs", size=units(n), capital=100_000.0, sleeves=3)

        for engine in ENGINES:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", WeirWarning)
                sw = weir.sweep(make, panel, settings=settings, workers=1, periods=365, freq="D", engine=engine)
                wf = sw.walk_forward(train=5, test=5, select=_Picks(plan, 5, 5))
            self.assertFalse(wf["returns"].isna().any())
            prev, charged, both = None, 0, 0
            for k, row in wf["windows"].iterrows():
                pick = None if pd.isna(row["pick"]) else int(row["pick"])
                if k and pick != prev:
                    b = times.get_loc(row["test_start"]) - 1
                    tb = times[b]

                    def pos(i):
                        bars = sw.result(i).bars
                        return np.array([bars.loc[(tb, nm), "position"] for nm in names])

                    eq = lambda i: float(sw.result(i).equity.loc[tb])  # noqa: E731
                    acct = eq(prev) if prev is not None else eq(pick)
                    x_old = pos(prev) if prev is not None else np.zeros(3)
                    x_new = pos(pick) * (acct / eq(pick)) if pick is not None else np.zeros(3)
                    want = Fraction(0)
                    for j, nm in enumerate(names):
                        o, nw = x_old[j], x_new[j]
                        same_side = o and nw and (o > 0) == (nw > 0)
                        close_q = max(abs(o) - abs(nw), 0.0) if same_side else abs(o)
                        open_q = max(abs(nw) - abs(o), 0.0) if same_side else abs(nw)
                        px = Fraction(float(panel.loc[(tb, nm), "close"]))
                        both += bool(close_q and open_q)
                        for q, sgn, i in ((close_q, -np.sign(o), prev), (open_q, np.sign(nw), pick)):
                            if not q:
                                continue
                            c = {"commission_pct": 0.0, "commission_per_unit": 0.0, "commission_per_order": 0.0,
                                 **settings[i]["costs"]}
                            a = Fraction(0.02) + Fraction(settings[i]["level"])
                            q = Fraction(float(q))
                            want += q * (px + int(sgn) * a) * Fraction(c["commission_pct"] / 100.0) \
                                + q * Fraction(c["commission_per_unit"]) + q * a + Fraction(c["commission_per_order"])
                    got = float(want / Fraction(acct))
                    self.assertAlmostEqual(row["switch_cost"], got, delta=1e-15 + 1e-11 * got,
                                           msg=f"{engine} window {k}")
                    charged += 1
                prev = pick
            self.assertGreaterEqual(charged, 6)
            self.assertGreater(both, 0)  # a reversal priced as two legs

    def test_a_timetable_prices_the_switch_at_the_next_bars_start(self):
        settings = [{**s, "kind": "timetable"} for s in self.SETTINGS]
        data = SF.hand_data()
        close = data["close"].to_numpy()
        for engine in ENGINES:
            sw, wf = walk(series_hold, settings, self.PLAN, engine)
            prev, mondays, charged = None, 0, 0
            for k, row in wf["windows"].iterrows():
                pick = None if pd.isna(row["pick"]) else int(row["pick"])
                if k and pick != prev:
                    b = data.index.get_loc(row["test_start"]) - 1
                    units_of = lambda i: 0.0 if i is None else settings[i]["side"] * settings[i]["n"]  # noqa: E731
                    acct = sw.result(prev if prev is not None else pick).equity.to_numpy()[b]
                    if prev is not None and pick is not None:
                        new = units_of(pick) * acct / sw.result(pick).equity.to_numpy()[b]
                    else:
                        new = units_of(pick)
                    # the cost the boundary close knows: the timetable at the next bar's start (midnight UTC)
                    monday = data.index[b + 1].weekday() == 0
                    a = Fraction(0.02) + Fraction(0.3 if monday else 0.05)
                    d = new - units_of(prev)
                    q, sgn = abs(Fraction(d)), (1 if d > 0 else -1)
                    orders = 2 if units_of(prev) and new and (units_of(prev) > 0) != (new > 0) else 1
                    fill = Fraction(close[b]) + sgn * a
                    c = SF.HAND_COSTS
                    want = (q * fill * Fraction(c["commission_pct"] / 100.0) + q * Fraction(c["commission_per_unit"])
                            + orders * Fraction(c["commission_per_order"]) + q * a) / Fraction(acct) if d else 0
                    self.assertAlmostEqual(row["switch_cost"], float(want), delta=1e-15 + 1e-11 * float(want),
                                           msg=f"{engine} window {k}")
                    mondays += monday
                    charged += 1
                prev = pick
            self.assertGreater(charged, 4)
            self.assertGreater(mondays, 0)


# --- checks --------------------------------------------------------------------------------------
def compile_error(make_costs, decorator=None, tick=None):
    """The rendered error of a strategy whose rules return ``Orders(costs=make_costs(spr, pct))`` (``spr`` a
    Price input, ``pct`` a Ratio), or with ``decorator`` as its ``costs=``; None if it compiles."""
    P = Price if tick is None else Price(tick=tick)
    try:
        def rules(open: P, high: P, low: P, close: P, spr: Price, pct: Ratio, tk: Price(tick=0.5)) -> Orders:
            return Orders(entry=weir.where(close > 0.0, 1.0, 0.0),
                          costs=make_costs(spr, pct, tk) if make_costs is not None else None)
        Strategy(rules, "c", costs=decorator)
    except WeirError as e:
        return str(e)
    return None


class Checks(unittest.TestCase):
    def assert_code(self, code, text, *needles):
        self.assertIsNotNone(text)
        self.assertIn(f"error[{code}]", text)
        for n in needles:
            self.assertIn(n, text)

    def test_w0245(self):
        self.assert_code("W0245", compile_error(lambda s, p, t: Costs(slippage=p)), "Price series")
        self.assert_code("W0245", compile_error(lambda s, p, t: Costs(slippage_pct=s)), "Ratio series")
        self.assert_code("W0245", compile_error(lambda s, p, t: Costs(slippage=t), tick=0.25), "Price series")
        self.assert_code("W0245", compile_error(lambda s, p, t: Costs(slippage=s, slippage_ticks=1), tick=0.25),
                         "`slippage_ticks` is given too")
        for bad in (0, -1, 1.5, True, 2 ** 33):
            self.assert_code("W0245", compile_error(lambda s, p, t, bad=bad: Costs(slippage=s, max_age=bad)),
                             "max_age")
        self.assert_code("W0245", compile_error(lambda s, p, t: Costs(slippage=0.01, max_age=3)),
                         "needs a cost series")
        self.assertIsNone(compile_error(lambda s, p, t: Costs(slippage=s, slippage_pct=p, max_age=3)))

    def test_w0246(self):
        for windows, kw, needle in (([("09:00", "10:00", 1.0), ("09:30", "11:00", 1.0)], {"tz": "UTC"}, "overlap"),
                                    ([("23:00", "02:00", 1.0), ("01:00", "03:00", 1.0)], {"tz": "UTC"}, "overlap"),
                                    ([("09:00", "10:00", 1.0)], {"tz": "Mars/Olympus"}, "unknown time zone"),
                                    ([("09:00", "10:00", -1.0)], {"tz": "UTC"}, "at least 0"),
                                    ([("09:00", "10:00", 1.0)], {}, "give one of"),
                                    ([], {"tz": "UTC"}, "at least one window"),
                                    ([("09:00", "09:00", 1.0)], {"tz": "UTC"}, "empty"),
                                    ([("9h", "10:00", 1.0)], {"tz": "UTC"}, "time of day")):
            with self.subTest(needle=needle):
                with self.assertRaises(WeirError) as e:
                    by_time(windows, 0.0, **kw)
                self.assertEqual(e.exception.codes, ["W0246"])
                self.assertIn(needle, str(e.exception))
        # overlapping only on different weekdays is fine; a percent field's timetable is below 100
        by_time([("09:00", "10:00", 1.0, "Mon"), ("09:30", "11:00", 1.0, "Tue")], 0.0, tz="UTC")
        big = by_time([("09:00", "10:00", 150.0)], 0.0, tz="UTC")
        self.assert_code("W0246", compile_error(None, decorator=Costs(half_spread_pct=big)), "below 100")
        self.assertIsNone(compile_error(None, decorator=Costs(half_spread=big)))

    def test_a_timetables_size_doesnt_grow_with_days_or_weekdays(self):
        """§14: offsets and one week of windows, whatever the range and the weekday filters."""
        fx = by_time([(f"{h:02d}:00", f"{h:02d}:59", 0.0001 * h, "Mon-Fri") for h in range(24)], 0.00005,
                     calendar="FX")
        one = by_time([("09:30", "10:00", 0.03, "Mon-Fri")], 0.01, tz="America/New_York")
        self.assertLess(len(fx.lines(0)), 400)
        self.assertLess(len(one.lines(0)), 300)
        many = [(f"{m // 60:02d}:{m % 60:02d}", f"{(m + 5) // 60:02d}:{(m + 5) % 60:02d}", 0.01) for m in
                range(0, 5 * 256, 5)]
        self.assertEqual(len(by_time(many, 0.0, tz="UTC").week), 7 * 256)  # a part per window and day
        with self.assertRaises(WeirError) as e:
            by_time(many + [("23:00", "23:30", 0.01)], 0.0, tz="UTC")
        self.assertIn("at most 256 windows", str(e.exception))

    def test_a_range_outside_1970_to_2100_is_refused(self):
        for start, end in (("1950-01-01", "2000-01-01"), ("2000-01-01", "2101-01-01")):
            with self.assertRaises(WeirError) as e:
                by_time([("01:30", "02:30", 1.0)], 0.0, calendar=weir.Calendar("America/New_York", start=start,
                                                                               end=end))
            self.assertEqual(e.exception.codes, ["W0246"])
            self.assertIn("within 1970-01-01 to 2100-12-31", str(e.exception))

    def test_repr_is_by_time(self):
        tt = by_time([("09:30", "10:00:30", 0.03, "Mon-Fri"), ("22:00", "24:00", 0.5)], -0.0, tz="UTC", bar="5min")
        self.assertEqual(eval(repr(tt), {"by_time": by_time}), tt)
        self.assertIn("'24:00'", repr(tt))
        self.assertIn("tz='UTC'", repr(tt))
        self.assertEqual(repr(tt.default), "0.0")

    def test_w0247_on_a_portfolio(self):
        tt = by_time([("09:00", "10:00", 1.0)], 0.0, tz="UTC")
        for costs in (Costs(slippage=tt), Costs(half_spread_pct=tt)):
            try:
                @portfolio(costs=costs)
                def pf(open: Price, close: Price) -> Weights:
                    return Weights(weir.where(close > 0.0, 0.5, 0.0))
                text = None
            except WeirError as e:
                text = str(e)
            self.assert_code("W0247", text, "@portfolio")

    def test_w0249(self):
        self.assert_code("W0249", compile_error(lambda s, p, t: Costs(slippage=s), decorator=Costs(slippage=0.01)),
                         "given twice")
        self.assert_code("W0249", compile_error(lambda s, p, t: {"slippage": s}), "must be a `Costs(...)`")

    def test_w0974(self):
        _, _, res = hand([flat(10.0, 1.0)] + [flat(10.0)] * 3, lambda cs: Costs(slippage_pct=(cs / cs) * 0.0005),
                         cs=[1.0] * 4)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res.strategy._broker_warnings(res)
        self.assertTrue(any("W0974" in str(x.message) for x in w))

    def test_w0972_is_counted(self):
        _, b, res = hand([flat(10.0)] * 3 + [flat(10.0, 1.0), flat(10.0)], lambda cs: Costs(slippage=cs, max_age=1),
                         cs=[0.01, NAN, NAN, NAN, NAN])
        self.assertEqual(list(b["cost_stale"]), [0, 0, 0, 1, 0])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res.strategy._broker_warnings(res)
        self.assertTrue(any("W0972: on 1 bar(s) of `hand`" in str(x.message) for x in w))

    def test_rows_outside_the_timetable(self):
        cal = weir.Calendar("UTC", start="2024-01-01", end="2024-01-31")
        tt = by_time([("09:00", "10:00", 0.1)], 0.0, calendar=cal)
        with self.assertRaises(ValueError) as e:  # a backtest, either engine: before anything runs
            hand([flat(10.0, 1.0)] * 3, None, decorator=Costs(slippage=tt), start="2024-01-31 23:00")
        self.assertIn("outside the timetable", str(e.exception))
        self.assertIn("row 1", str(e.exception))

        @weir.strategy(costs=Costs(slippage=tt))
        def r(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=0.0)
        live = r.live(engine=ENGINES[-1])
        live.update(open=1.0, high=1.0, low=1.0, close=1.0, t=pd.Timestamp("2024-01-31 23:00"))
        with self.assertRaises(ValueError) as e:
            live.update(open=1.0, high=1.0, low=1.0, close=1.0, t=pd.Timestamp("2024-02-01 00:00"))
        self.assertIn("outside", str(e.exception))

    def test_the_explanations(self):
        from weir.diagnostics import EXPLANATIONS
        for code in ("W0246", "W0249", "W0970", "W0971", "W0972", "W0973", "W0974"):
            self.assertIn(code, EXPLANATIONS)


class WithEvents(unittest.TestCase):
    def test_an_event_strategy_with_cost_series_and_a_timetable(self):
        """IR 23 wins over the event rule (IR 17): an event strategy whose costs are a series and a timetable saves
        as IR 23 with its event lines and its timetable; Rust runs the saved file and gives the Python engine's
        bars and trades, and a live run's snapshot restores on either engine and continues bit for bit."""
        from weir import Time
        from weir.events import Events
        from weir.snapshot import fingerprint

        def rules(t: Time, open: Price, high: Price, low: Price, close: Price,
                  ev: Events(v=Ratio, bar="1h")) -> Orders:
            return Orders(entry=ev.v > 0.0, exit=ev.v < 0.0,
                          costs=Costs(slippage=lag(high - low, 1) * 0.01,
                                      half_spread=by_time([("08:00", "12:00", 0.2)], 0.05, tz="UTC"),
                                      max_age=3))
        s = Strategy(rules, "ev23", size=units(1))
        text = s.saved_ir()
        self.assertTrue(text.startswith(f"weir-ir {COST_SERIES_IR_VERSION}\n"), text[:12])
        for line in ("\nevent 0 ev scope instrument", "\nevprog 0 ", "\ntimetable "):
            self.assertIn(line, text)
        self.assertEqual(s.program_text(), text)
        n, h = 80, 3_600_000_000.0
        t0 = 1_704_067_200_000_000.0  # 2024-01-01 00:00 UTC
        t = t0 + h * np.arange(n)
        ev = pd.DataFrame({"known_at": t0 + h * np.arange(0, n, 4) + 7.0,
                           "v": np.sin(np.arange(0, n, 4, dtype=float) * 0.7)})
        rng = np.random.default_rng(23)
        c = 100.0 + np.cumsum(rng.normal(0, 1, n))
        spread = np.where(np.arange(n) % 9 == 4, np.nan, 1.5)  # a gap now and then: the latch holds
        bars = pd.DataFrame({"t": t, "open": c, "high": c + spread, "low": c - 1.5, "close": c + 0.2})
        res = [quiet(s.backtest, bars, ev=ev, engine=e) for e in ENGINES]
        r0 = res[0]
        self.assertGreater(len(r0.trades), 0)
        self.assertGreater(r0.bars["cost_held"].sum(), 0)
        self.assertGreater((r0.bars["cost_half_spread"] == 0.2).sum(), 0)
        for r in res[1:]:
            self.assertTrue(same(r.bars.to_numpy(dtype=np.float64), r0.bars.to_numpy(dtype=np.float64)))
            self.assertTrue(r.trades.equals(r0.trades))
        if len(ENGINES) > 1:  # engine="rust" ran the saved file itself
            from weir import engine_rust
            self.assertEqual(s._program(engine_rust).fingerprint, fingerprint(text))
        want = matrix(r0)
        for k in (17, 41, 63):
            first = ev[ev["known_at"] <= t[k]]  # the events up to bar k - 1's end (`t` is a bar's start)
            for a in ENGINES:
                live = s.live(engine=a)
                quiet(live.warmup, bars.iloc[:k], ev=first)
                snap = live.state_bytes()
                for b in ENGINES:
                    again = load_state(s, snap, engine=b)
                    self.assertEqual(again.state_bytes(), snap, (k, a, b))
                    got = quiet(again.warmup, bars.iloc[k:], ev=ev[ev["known_at"] > t[k]])
                    with self.subTest(k=k, saved_on=a, restored_on=b):
                        self.assertTrue(same(matrix(got), want[k:]))


class WithTradeManagement(unittest.TestCase):
    def test_trails_and_fill_bar_brackets_with_cost_series_and_a_timetable(self):
        """Design 0036 phase 2's block (bit 9) and this one (bit 10) on one broker: a trailing stop, fill-bar
        brackets and a breakeven that moves the stop, with a slippage series, a half-spread timetable and capacity.
        It saves as IR 23 with both bits; Rust runs the saved file and gives the Python engine's bars and trades;
        live snapshots restore on either engine and continue bit for bit; and `res.costs()` adds up, fill-bar
        exits included (the cost bit puts each fill's adverse move and impact in the bars, so #162's refusal for
        capacity without a cost bit doesn't apply)."""
        from weir import Breakeven, Volume, trail
        from weir.snapshot import fingerprint

        def make(fill_bar, trailing):
            def rules(open: Price, high: Price, low: Price, close: Price, volume: Volume, sig: Ratio) -> Orders:
                stp = trail(from_entry(0.0015), activate=from_entry(0.0005)) if trailing else from_entry(-0.0015)
                return Orders(entry=sig, stop=stp, target=from_entry(0.003), exits_on_fill_bar=fill_bar,
                              breakeven=Breakeven(from_entry(0.001), offset=from_entry(0.0002)),
                              costs=Costs(slippage=lag(high - low, 1) * 0.05, commission_pct=0.02,
                                          half_spread=by_time([("13:00", "15:00", 0.08, "Mon-Fri")], 0.01, tz="UTC"),
                                          max_age=4))
            return Strategy(rules, "managed", size=units(10), capital=1e6, capacity=Capacity(0.2, impact=0.01))

        n, h = 300, 3_600_000_000.0
        t0 = 1_704_067_200_000_000.0  # 2024-01-01 00:00 UTC, a Monday
        rng = np.random.default_rng(36)
        c = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.003, n)))
        o = np.r_[c[0], c[:-1]] * (1.0 + rng.normal(0, 0.001, n))
        hi = np.maximum(o, c) * (1.0 + np.abs(rng.normal(0, 0.003, n)))
        lo = np.minimum(o, c) * (1.0 - np.abs(rng.normal(0, 0.003, n)))
        hi[rng.random(n) < 0.04] = np.nan  # gaps in the series' input: the latch holds, and ages
        sig = np.where(rng.random(n) < 0.25, rng.choice([-1.0, 1.0], n), 0.0)
        bars = pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c, "volume": rng.uniform(5e3, 5e4, n),
                             "sig": sig}, index=pd.to_datetime(t0 + h * np.arange(n), unit="us", utc=True))
        bars.loc[bars["high"].isna(), "high"] = np.maximum(bars["open"], bars["close"])  # prices stay complete
        bars["high"] = np.where(rng.random(n) < 0.04, np.nan, bars["high"])
        for fill_bar, trailing in ((True, True), (True, False), (False, True)):
            s = make(fill_bar, trailing)
            text = s.saved_ir()
            self.assertTrue(text.startswith(f"weir-ir {COST_SERIES_IR_VERSION}\n"), text[:12])
            self.assertIn("\ntimetable ", text)
            node = next(nd for nd in s.ir.nodes if nd.op == "broker")
            flags = engine_py.broker_flags(node.params)
            self.assertEqual(flags & (engine_py.FLAG_MANAGEMENT | engine_py.FLAG_COST_SERIES),
                             engine_py.FLAG_MANAGEMENT | engine_py.FLAG_COST_SERIES)
            res = [quiet(s.backtest, bars, engine=e) for e in ENGINES]
            r0 = res[0]
            tr = r0.trades
            self.assertGreater(len(tr), 5)
            self.assertGreater(r0.bars["cost_held"].sum(), 0)
            self.assertGreater((r0.bars["cost_half_spread"] == 0.08).sum(), 0)
            if fill_bar:
                self.assertGreater(int((tr["exit_bar"] == tr["entry_bar"]).sum()), 0, "no exit on a fill bar")
            if trailing:
                self.assertTrue(np.isfinite(r0.bars["best_price"].to_numpy()).any())
            for r in res[1:]:
                self.assertTrue(same(r.bars.to_numpy(dtype=np.float64), r0.bars.to_numpy(dtype=np.float64)))
                self.assertTrue(r.trades.equals(r0.trades))
            if len(ENGINES) > 1:
                from weir import engine_rust
                self.assertEqual(s._program(engine_rust).fingerprint, fingerprint(text))
            self.assertEqual(costs_failures(r0), [])
            want = matrix(r0)
            for k in (37, 151, 262):
                for a in ENGINES:
                    live = s.live(engine=a)
                    quiet(live.warmup, bars.iloc[:k])
                    snap = live.state_bytes()
                    for b in ENGINES:
                        again = load_state(s, snap, engine=b)
                        self.assertEqual(again.state_bytes(), snap, (k, a, b))
                        got = quiet(again.warmup, bars.iloc[k:])
                        with self.subTest(fill_bar=fill_bar, trailing=trailing, k=k, saved_on=a, restored_on=b):
                            self.assertTrue(same(matrix(got), want[k:]))
                            self.assertEqual(costs_failures(got), [])


class Compatibility(unittest.TestCase):
    def test_programs_without_cost_series_are_unchanged(self):
        """Every digest recorded on main before LUC-139 (``cost_series_compat.py``): IR versions, texts,
        fingerprints, outputs, trades, snapshots and walk-forward switch costs, percent costs included."""
        import calendar_fields_compat
        import cost_series_compat
        with open(os.path.join(HERE, "fixtures", "cost_series_compat.json")) as f:
            fixture = json.load(f)
        now = cost_series_compat.digests()
        self.assertEqual(sorted(set(fixture) - set(now)), [])
        for name, d in fixture.items():
            for key, value in d.items():
                if key.endswith("_rust") and weir.engine() != "rust":
                    continue
                with self.subTest(case=name, key=key):
                    if calendar_fields_compat.newly_saved(self, name, key, value, now[name]):
                        continue  # LUC-119: a strategy with calendar fields saves as IR 24
                    self.assertEqual(now[name].get(key), value)

    def test_the_shadow_runs_fingerprint(self):
        """The bull-flag shadow run's pinned rules fingerprint doesn't move (0039 §7)."""
        sys.path.insert(0, os.path.join(HERE, "..", "case-studies", "bull-flag"))
        import shadow
        self.assertEqual(shadow.fingerprint(), "8ba095ba62282b60")


class Goldens(unittest.TestCase):
    """``tests/golden/v23_cost_series*`` (IR 23) were written once from ``cost_series_golden_program`` by the
    Python engine: its programs and data still match them. (``cargo test`` checks that Rust reproduces them, split
    by snapshots too, and that Rust's planted bugs are caught by them.)"""

    def lines(self, name):
        with open(os.path.join(HERE, "golden", name), encoding="utf-8") as f:
            return [ln for ln in f if not ln.startswith("#")]

    def strip(self, text):
        return [ln for ln in text.splitlines() if not ln.startswith(("#", "writer "))]

    def test_one_instrument(self):
        import cost_series_golden_program as g
        from test_margin_rust import _unhex
        s, cols = g.columns()
        with open(os.path.join(HERE, "golden", "v23_cost_series.weir-ir"), encoding="utf-8") as f:
            self.assertEqual(self.strip(f.read()), self.strip(s.saved_ir()))
        out = np.asarray(quiet(s._program(None).batch, cols))
        golden = self.lines("v23_cost_series.golden")
        self.assertEqual(len(golden), g.ROWS)
        for i, line in enumerate(golden):
            ins, outs = line.split("->")
            self.assertTrue(same(np.array([_unhex(v) for v in ins.split()]), np.array([c[i] for c in cols])), i)
            self.assertTrue(same(np.array([_unhex(v) for v in outs.split()]), out[:, i]), i)
        b = quiet(s.backtest, g.frame(), engine="python").bars
        self.assertGreaterEqual(int((b["cost_held"] > 0).sum()), 40)
        self.assertGreaterEqual(int(b["cost_stale"].sum()), 3)
        self.assertGreaterEqual(int(b["exit2_adverse"].notna().sum()), 5)
        self.assertGreaterEqual(int((b["exit_reason"] == engine_py.CLOSE).sum()), 5)

    def test_panel(self):
        import cost_series_golden_program as g
        from test_margin_rust import _unhex
        s, grids, presence = g.panel_columns()
        with open(os.path.join(HERE, "golden", "v23_cost_series_panel.weir-ir"), encoding="utf-8") as f:
            self.assertEqual(self.strip(f.read()), self.strip(s.saved_ir()))
        cube = np.asarray(quiet(s._program(None).batch_panel, grids, presence))
        golden = self.lines("v23_cost_series_panel.panel-golden")
        self.assertEqual(golden[0].split(), ["lanes", str(g.LANES), "rows", str(presence.shape[0])])
        self.assertEqual(len(golden) - 1, int(presence.sum()))
        for line in golden[1:]:
            head, rest = line.split(":", 1)
            r, lane = (int(x) for x in head.split())
            outs = rest.split("->")[1]
            self.assertTrue(same(np.array([_unhex(v) for v in outs.split()]), cube[:, r, lane]), (r, lane))
        res = quiet(s.backtest, g.panel_frame(), engine="python")
        self.assertGreaterEqual(int((res.bars["exit_reason"] == engine_py.LIQUIDATION).sum()), 10)
        self.assertGreaterEqual(int(res.bars["cost_unseen"].sum()), 5)


# --- planted bugs ---------------------------------------------------------------------------------
def all_failures(n_single=14) -> dict:
    """What every check finds, on the Python engine: the reference on fresh runs, the hand cases, the equalities
    and walk-forward."""
    from weir import calendars
    # timetables are built afresh (a planted bug in the zone's offsets reaches them), in a registry of their own
    timetable.cache_clear()
    calendars._OFFSETS.clear()
    with mock.patch.object(calendars, "_TIMETABLES", []), mock.patch.object(calendars, "_TIMETABLE_IDS", {}):
        out = _failures(n_single)
    timetable.cache_clear()
    calendars._OFFSETS.clear()
    return {k: v for k, v in out.items() if v}


def _failures(n_single) -> dict:
    out = {"reference": [], "hand": [], "walk": []}
    for seed in range(n_single):
        sp = draw(seed)
        s, df = build(sp), single_data(sp)
        try:
            res = quiet(s.backtest, df, engine="python")
            out["reference"] += reference_failures(sp, res.bars, {k: df[k].to_numpy() for k in df.columns},
                                                   times_of(df))[0][:1]
        except Exception as e:  # a broken broker can break the readers: a catch too
            out["reference"].append(f"{type(e).__name__}: {e}")
    for cls, key in ((Hand, "hand"), (Equalities, "hand"), (WalkForward, "walk")):
        case = cls()
        case.failureException = AssertionError
        for name in [n for n in dir(cls) if n.startswith("test_")]:
            try:
                with mock.patch("test_cost_series.ENGINES", ["python"]):
                    getattr(case, name)()
            except Exception as e:
                out[key].append(f"{name}: {str(e)[:160]}")
    return out


B = engine_py.Broker
_orig = {n: getattr(B, n) for n in ("_field_values", "_latch", "_adverse", "step")}


class PlantedBugs(unittest.TestCase):
    def test_the_checks_pass_without_a_bug(self):
        self.assertEqual(all_failures(), {})

    def caught(self, patch, by):
        with patch:
            found = all_failures()
        self.assertTrue(found, "the bug went unnoticed")
        self.assertTrue(set(by) & set(found), f"caught only by {sorted(found)}")

    def test_the_series_read_at_the_fill_bar(self):
        def field_values(self, args, t_end=False):  # this bar's own value: known only at its close
            out = list(_orig["_field_values"](self, args, t_end))
            for j, k in enumerate(self.kinds):
                if k in (1.0, 2.0):
                    v = args[self.s_arg[j]]
                    v = engine_py.series_price(v, self.tick) if k == 2.0 else v
                    out[j] = v / 100.0 if j >= 2 else v
            return tuple(out)
        self.caught(mock.patch.object(B, "_field_values", field_values), {"reference", "hand"})

    def test_the_latch_moved_on_a_bar_without_prices(self):
        def step(self, args):
            out = _orig["step"](self, args)
            if self.series and any(_isnan(args[i]) for i in range(4)):
                self._latch(args, [0.0] * 64)
            return out
        _isnan = math.isnan
        self.caught(mock.patch.object(B, "step", step), {"reference", "hand"})

    def test_an_invalid_value_latched_as_zero(self):
        def latch(self, args, out):
            fixed = list(args)
            for j, k in enumerate(self.kinds):
                if k in (1.0, 2.0) and not (0.0 <= args[self.s_arg[j]] < math.inf):
                    fixed[self.s_arg[j]] = 0.0
            _orig["_latch"](self, fixed, out)
        self.caught(mock.patch.object(B, "_latch", latch), {"reference", "hand"})

    def test_warm_up_counted_as_held(self):
        def latch(self, args, out):
            _orig["_latch"](self, args, out)
            for j, k in enumerate(self.kinds):
                if k in (1.0, 2.0) and not self.seen[j]:
                    out[self.o_held] += 1.0
        self.caught(mock.patch.object(B, "_latch", latch), {"reference", "hand"})

    def test_a_resting_entry_filled_while_stale(self):
        self.caught(mock.patch.object(B, "_stale", lambda self: False), {"hand", "reference"})

    def test_a_tick_count_series_read_as_a_price(self):
        with mock.patch.object(engine_py, "series_price", lambda v, tick: v):
            found = all_failures(n_single=40)
        self.assertIn("hand", found)

    def test_the_scale_applied_to_a_constant(self):
        def adverse(self, raw, imp=0.0):
            if not self.series:
                return _orig["_adverse"](self, raw, imp)
            keep = self.fsum
            self.fsum = self.fsum * self.k_scale
            try:
                return _orig["_adverse"](self, raw, imp)
            finally:
                self.fsum = keep
        self.caught(mock.patch.object(B, "_adverse", adverse), {"hand"})

    def test_the_scale_missing_from_series(self):
        def adverse(self, raw, imp=0.0):
            keep = self.k_scale
            self.k_scale = 1.0
            try:
                return _orig["_adverse"](self, raw, imp)
            finally:
                self.k_scale = keep
        self.caught(mock.patch.object(B, "_adverse", adverse), {"hand", "reference"})

    def test_timetables_looked_up_in_utc(self):
        from weir import calendars
        real = calendars._zone_offsets

        def utc(tz):
            a, o = real(tz)
            return a[:1], np.zeros(1, dtype=np.int64)
        self.caught(mock.patch.object(calendars, "_zone_offsets", utc), {"reference", "hand"})

    def test_dst_off_by_an_hour(self):
        from weir import calendars
        real = calendars._zone_offsets

        def standard(tz):  # every instant at the zone's offset in January: no daylight saving
            a, o = real(tz)
            jan = o[np.searchsorted(a, 1_704_067_200_000_000, side="right") - 1]
            return a[:1], np.array([jan], dtype=np.int64)
        self.caught(mock.patch.object(calendars, "_zone_offsets", standard), {"reference", "hand"})

    def test_the_bars_end_for_an_ordinary_fill(self):
        def field_values(self, args, t_end=False):
            return _orig["_field_values"](self, args, True)
        self.caught(mock.patch.object(B, "_field_values", field_values), {"reference", "hand"})

    def test_the_switch_priced_with_todays_constant(self):
        real = sys.modules["weir.sweep"]._switch_adverse
        with mock.patch("weir.sweep._switch_adverse", lambda spec, px, cv=None: real(spec, px)):
            found = all_failures(n_single=0)
        self.assertIn("walk", found)


if __name__ == "__main__":
    unittest.main()
